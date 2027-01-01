// Copyright 2026 EdgeLLM contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// T-M2-04.budget: the owner's reservation ledger admits bytes and logical slots
// atomically. A 101-byte replacement above a 60 resident + 10 pending baseline
// is rejected; the exact 100-byte replacement succeeds while an occupied slot
// and a missing slot are checked independently; failed attempts leave the
// snapshot unchanged. Two competing 30-byte grants admit exactly one in either
// service order. Amendments replace only the caller's balance; overflow,
// table exhaustion and generation wrap fail closed.

#include <array>
#include <condition_variable>
#include <cstdint>
#include <latch>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <edgellm/types.hpp>

#include "state/budget_governor.hpp"
#include "state/ledger.hpp"
#include "test_support.hpp"

namespace {

using edgellm::AllocationClass;
using edgellm::AllocationFact;
using edgellm::AllocationId;
using edgellm::BudgetGovernor;
using edgellm::ChargeSet;
using edgellm::Ledger;
using edgellm::LedgerReservation;
using edgellm::LedgerSnapshot;
using edgellm::MemoryEstimate;
using edgellm::PressureDecision;
using edgellm::PressureLevel;
using edgellm::PressureLimits;
using edgellm::PressureSample;
using edgellm::PressureVictim;
using edgellm::StatusCode;

struct CompetingLimits {
  std::uint64_t byte_limit = 0;
  std::uint64_t slot_limit = 0;
  std::uint64_t max_grants = 0;
  std::uint64_t max_records = 0;
  std::uint64_t baseline_resident = 0;
  std::uint64_t baseline_pending = 0;
  std::uint64_t request_bytes = 0;
};

struct Profile {
  std::uint64_t byte_limit = 0;
  std::uint64_t slot_limit = 0;
  std::uint64_t max_grants = 0;
  std::uint64_t max_records = 0;
  std::uint64_t weights_bytes = 0;
  std::uint64_t old_root_bytes = 0;
  std::uint64_t occupied_slots = 0;
  std::uint64_t pending_bytes = 0;
  MemoryEstimate replacement;
  MemoryEstimate over_admit;
  MemoryEstimate missing_slot;
  std::uint64_t amend_start = 0;
  std::uint64_t amend_fit = 0;
  std::uint64_t amend_over = 0;
  std::uint64_t amend_shrink = 0;
  std::uint64_t amend_refill = 0;
  CompetingLimits competing;
};

[[nodiscard]] MemoryEstimate parse_estimate(const nlohmann::json &json) {
  MemoryEstimate estimate;
  estimate.extra_resident_bytes =
      json.at("extra_resident_bytes").get<std::uint64_t>();
  estimate.extra_peak_temp_bytes =
      json.at("extra_peak_temp_bytes").get<std::uint64_t>();
  estimate.required_free_slots =
      json.at("required_free_slots").get<std::uint64_t>();
  estimate.confidence_margin =
      json.at("confidence_margin").get<std::uint64_t>();
  return estimate;
}

[[nodiscard]] Profile load_profile() {
  const std::string text =
      edgellm::test::read_file("configs/test_profiles/memory.json");
  const nlohmann::json root = nlohmann::json::parse(text);
  const nlohmann::json &json = root.at("ledger");
  Profile profile;
  profile.byte_limit = json.at("byte_limit").get<std::uint64_t>();
  profile.slot_limit = json.at("slot_limit").get<std::uint64_t>();
  profile.max_grants = json.at("max_grants").get<std::uint64_t>();
  profile.max_records = json.at("max_records").get<std::uint64_t>();
  profile.weights_bytes =
      json.at("baseline_weights_bytes").get<std::uint64_t>();
  profile.old_root_bytes =
      json.at("baseline_old_root_bytes").get<std::uint64_t>();
  profile.occupied_slots =
      json.at("baseline_occupied_slots").get<std::uint64_t>();
  profile.pending_bytes =
      json.at("baseline_pending_bytes").get<std::uint64_t>();
  profile.replacement = parse_estimate(json.at("replacement"));
  profile.over_admit = parse_estimate(json.at("over_admit"));
  profile.missing_slot = parse_estimate(json.at("missing_slot"));
  const nlohmann::json &amend = json.at("amend");
  profile.amend_start = amend.at("start_bytes").get<std::uint64_t>();
  profile.amend_fit = amend.at("fit_bytes").get<std::uint64_t>();
  profile.amend_over = amend.at("over_bytes").get<std::uint64_t>();
  profile.amend_shrink = amend.at("shrink_bytes").get<std::uint64_t>();
  profile.amend_refill = amend.at("refill_bytes").get<std::uint64_t>();
  const nlohmann::json &competing = json.at("competing");
  profile.competing.byte_limit =
      competing.at("byte_limit").get<std::uint64_t>();
  profile.competing.slot_limit =
      competing.at("slot_limit").get<std::uint64_t>();
  profile.competing.max_grants =
      competing.at("max_grants").get<std::uint64_t>();
  profile.competing.max_records =
      competing.at("max_records").get<std::uint64_t>();
  profile.competing.baseline_resident =
      competing.at("baseline_resident_bytes").get<std::uint64_t>();
  profile.competing.baseline_pending =
      competing.at("baseline_pending_bytes").get<std::uint64_t>();
  profile.competing.request_bytes =
      competing.at("request_bytes").get<std::uint64_t>();
  return profile;
}

[[nodiscard]] edgellm::Result<std::unique_ptr<Ledger>>
make_ledger(std::uint64_t byte_limit, std::uint64_t slot_limit,
            std::uint64_t max_grants, std::uint64_t max_records) {
  Ledger::Limits limits;
  limits.byte_limit = byte_limit;
  limits.slot_limit = slot_limit;
  limits.max_grants = max_grants;
  limits.max_records = max_records;
  return Ledger::create(limits);
}

[[nodiscard]] AllocationId alloc_id(std::uint64_t index) {
  return AllocationId{1, 1, index, 1};
}

[[nodiscard]] edgellm::Result<ChargeSet>
publish_single(Ledger &ledger, MemoryEstimate estimate, AllocationFact fact) {
  auto reservation = ledger.try_reserve(estimate);
  if (!reservation) {
    return edgellm::fail<ChargeSet>(reservation.error());
  }
  const std::array<AllocationFact, 1> facts{fact};
  auto prepared = ledger.prepare(reservation.value(), facts);
  if (!prepared) {
    return edgellm::fail<ChargeSet>(prepared.error());
  }
  return edgellm::ok(prepared.value().publish());
}

void test_exact_cap(const Profile &profile) {
  auto created = make_ledger(profile.byte_limit, profile.slot_limit,
                             profile.max_grants, profile.max_records);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  // 40 bytes of weights and a 20-byte old root (real records), a pool of two
  // slots with one occupied, and another live grant for 10 temporary bytes.
  auto weights =
      publish_single(ledger, MemoryEstimate{profile.weights_bytes, 0, 0, 0},
                     AllocationFact{alloc_id(1), AllocationClass::weights,
                                    profile.weights_bytes});
  CHECK(weights.has_value());
  auto old_root = publish_single(
      ledger,
      MemoryEstimate{profile.old_root_bytes, 0, profile.occupied_slots, 0},
      AllocationFact{alloc_id(2), AllocationClass::kv, profile.old_root_bytes});
  CHECK(old_root.has_value());
  auto live =
      ledger.try_reserve(MemoryEstimate{0, profile.pending_bytes, 0, 0});
  CHECK(live.has_value());

  const LedgerSnapshot before = ledger.snapshot();
  CHECK(before.resident == 60 && before.pending == 10 && before.slots == 1);
  CHECK(before.retiring == 0 &&
        before.total == before.resident + before.pending);

  // 60 resident + 10 pending + 20 replacement + 6 staging + 4 margin = 100.
  // 101 bytes is rejected; 100 bytes with a second slot is rejected.
  CHECK(!ledger.try_reserve(profile.over_admit));
  CHECK(!ledger.try_reserve(profile.missing_slot));
  CHECK(ledger.snapshot() == before);
  CHECK(ledger.rejections() == 2);

  auto grant = ledger.try_reserve(profile.replacement);
  CHECK(grant.has_value());
  CHECK(grant && ledger.snapshot().total == 100);
  CHECK(ledger.snapshot().resident == 60 && ledger.snapshot().slots == 2);
  CHECK(ledger.snapshot().pending == 40);
  CHECK(ledger.snapshot().peak == 100);
  CHECK(ledger.rejections() == 2);

  grant.value().rollback();
  CHECK(ledger.snapshot().total == 70 && ledger.snapshot().slots == 1);
}

struct CompetingRequest {
  bool accepted = false;
  std::optional<LedgerReservation> reservation;
  std::optional<StatusCode> error;
};

void run_competing(const CompetingLimits &limits, bool reverse) {
  auto created = make_ledger(limits.byte_limit, limits.slot_limit,
                             limits.max_grants, limits.max_records);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  const std::uint64_t half = limits.baseline_resident / 2;
  auto weights = publish_single(
      ledger, MemoryEstimate{half, 0, 0, 0},
      AllocationFact{alloc_id(1), AllocationClass::weights, half});
  CHECK(weights.has_value());
  auto host = publish_single(
      ledger, MemoryEstimate{limits.baseline_resident - half, 0, 0, 0},
      AllocationFact{alloc_id(2), AllocationClass::host,
                     limits.baseline_resident - half});
  CHECK(host.has_value());
  auto baseline =
      ledger.try_reserve(MemoryEstimate{0, limits.baseline_pending, 0, 0});
  CHECK(baseline.has_value());

  std::array<CompetingRequest, 2> requests;
  std::mutex queue_mutex;
  std::condition_variable queue_ready;
  std::vector<std::size_t> pending;
  std::latch start(2);
  auto producer = [&](std::size_t index) {
    start.arrive_and_wait();
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      pending.push_back(index);
    }
    queue_ready.notify_all();
  };
  std::thread first(producer, 0);
  std::thread second(producer, 1);

  {
    std::unique_lock<std::mutex> lock(queue_mutex);
    queue_ready.wait(lock, [&] { return pending.size() == 2; });
  }
  // One owner serializes both requests in the requested service order.
  for (int turn = 0; turn < 2; ++turn) {
    std::size_t index = 0;
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      if (reverse) {
        index = pending.back();
        pending.pop_back();
      } else {
        index = pending.front();
        pending.erase(pending.begin());
      }
    }
    auto result =
        ledger.try_reserve(MemoryEstimate{limits.request_bytes, 0, 0, 0});
    if (result) {
      requests[index].accepted = true;
      requests[index].reservation.emplace(std::move(result.value()));
    } else {
      requests[index].accepted = false;
      requests[index].error = result.error().code();
    }
  }
  first.join();
  second.join();

  const int accepted =
      (requests[0].accepted ? 1 : 0) + (requests[1].accepted ? 1 : 0);
  CHECK(accepted == 1);
  CHECK(requests[0].accepted != requests[1].accepted);
  CHECK(ledger.snapshot().peak == 100);
  CHECK(ledger.snapshot().total == 100);
  for (const CompetingRequest &request : requests) {
    if (!request.accepted) {
      CHECK(request.error.has_value());
      if (request.error) {
        CHECK(*request.error == StatusCode::resource_exhausted);
      }
    }
  }

  // Release the admitted grant; the rejected request then fits exactly.
  for (CompetingRequest &request : requests) {
    request.reservation.reset();
  }
  CHECK(ledger.snapshot().total == 70);
  auto retry =
      ledger.try_reserve(MemoryEstimate{limits.request_bytes, 0, 0, 0});
  CHECK(retry.has_value());
  CHECK(ledger.snapshot().total == 100);
}

void test_competing_grants(const Profile &profile) {
  run_competing(profile.competing, false);
  run_competing(profile.competing, true);
}

void test_amend(const Profile &profile) {
  auto created = make_ledger(profile.byte_limit, profile.slot_limit,
                             profile.max_grants, profile.max_records);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  auto weights =
      publish_single(ledger, MemoryEstimate{profile.weights_bytes, 0, 0, 0},
                     AllocationFact{alloc_id(1), AllocationClass::weights,
                                    profile.weights_bytes});
  CHECK(weights.has_value());
  auto old_root = publish_single(
      ledger,
      MemoryEstimate{profile.old_root_bytes, 0, profile.occupied_slots, 0},
      AllocationFact{alloc_id(2), AllocationClass::kv, profile.old_root_bytes});
  CHECK(old_root.has_value());
  auto other =
      ledger.try_reserve(MemoryEstimate{0, profile.pending_bytes, 0, 0});
  CHECK(other.has_value());
  auto grant = ledger.try_reserve(MemoryEstimate{profile.amend_start, 0, 0, 0});
  CHECK(grant.has_value());
  if (!grant) {
    return;
  }
  LedgerReservation &reservation = grant.value();
  CHECK(ledger.snapshot().total == 99);

  // 29 -> 30 fits exactly at the cap; 30 -> 31 fails without changing either
  // balance.
  CHECK(reservation.amend(MemoryEstimate{profile.amend_fit, 0, 0, 0})
            .has_value());
  CHECK(ledger.snapshot().total == 100);
  const LedgerSnapshot at_cap = ledger.snapshot();
  auto over = reservation.amend(MemoryEstimate{profile.amend_over, 0, 0, 0});
  CHECK(!over.has_value());
  if (!over) {
    CHECK(over.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(ledger.snapshot() == at_cap);

  // Add overflow in the replacement estimate leaves the ledger unchanged.
  auto add_overflow = reservation.amend(
      MemoryEstimate{std::numeric_limits<std::uint64_t>::max(), 1, 0, 0});
  CHECK(!add_overflow.has_value());
  if (!add_overflow) {
    CHECK(add_overflow.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(ledger.snapshot() == at_cap);

  // Shrinking restores headroom for another grant.
  CHECK(reservation.amend(MemoryEstimate{profile.amend_shrink, 0, 0, 0})
            .has_value());
  CHECK(ledger.snapshot().total == 80);
  auto refill =
      ledger.try_reserve(MemoryEstimate{profile.amend_refill, 0, 0, 0});
  CHECK(refill.has_value());
  CHECK(ledger.snapshot().total == 100);
  refill.value().rollback();
  CHECK(ledger.snapshot().total == 80);

  // Slots amend independently of bytes.
  CHECK(reservation.amend(MemoryEstimate{profile.amend_shrink, 0, 1, 0})
            .has_value());
  CHECK(ledger.snapshot().slots == 2 && ledger.snapshot().total == 80);
  const LedgerSnapshot slot_full = ledger.snapshot();
  auto slot_over =
      reservation.amend(MemoryEstimate{profile.amend_shrink, 0, 2, 0});
  CHECK(!slot_over.has_value());
  if (!slot_over) {
    CHECK(slot_over.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(ledger.snapshot() == slot_full);
  CHECK(reservation.amend(MemoryEstimate{profile.amend_shrink, 0, 0, 0})
            .has_value());
  CHECK(ledger.snapshot().slots == 1);

  // Replacing the peak and margin components moves the whole balance.
  CHECK(reservation.amend(MemoryEstimate{5, 3, 0, 2}).has_value());
  CHECK(ledger.snapshot().total == 80);
  CHECK(ledger.snapshot().pending == 20);

  // A settled reservation refuses further amendments.
  reservation.rollback();
  auto inactive = reservation.amend(MemoryEstimate{1, 0, 0, 0});
  CHECK(!inactive.has_value());
  if (!inactive) {
    CHECK(inactive.error().code() == StatusCode::invalid_argument);
  }
}

void test_overflow() {
  Ledger::Limits limits;
  limits.byte_limit = std::numeric_limits<std::uint64_t>::max();
  limits.slot_limit = std::numeric_limits<std::uint64_t>::max();
  limits.max_grants = 4;
  limits.max_records = 4;
  auto created = Ledger::create(limits);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  const std::uint64_t near_max = std::numeric_limits<std::uint64_t>::max() - 5;
  auto reservation = ledger.try_reserve(MemoryEstimate{near_max, 0, 1, 0});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  const std::array<AllocationFact, 1> huge_facts{
      AllocationFact{alloc_id(1), AllocationClass::kv, near_max}};
  auto prepared = ledger.prepare(reservation.value(), huge_facts);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  auto huge_set = prepared.value().publish();
  CHECK(ledger.snapshot().resident == near_max);
  CHECK(ledger.snapshot().occupied_slots == 1);
  const LedgerSnapshot before = ledger.snapshot();

  auto sum_overflow = ledger.try_reserve(MemoryEstimate{10, 0, 0, 0});
  CHECK(!sum_overflow.has_value());
  if (!sum_overflow) {
    CHECK(sum_overflow.error().code() == StatusCode::resource_exhausted);
  }
  auto balance_overflow = ledger.try_reserve(
      MemoryEstimate{std::numeric_limits<std::uint64_t>::max(), 1, 0, 0});
  CHECK(!balance_overflow.has_value());
  if (!balance_overflow) {
    CHECK(balance_overflow.error().code() == StatusCode::resource_exhausted);
  }
  auto slot_overflow = ledger.try_reserve(
      MemoryEstimate{0, 0, std::numeric_limits<std::uint64_t>::max(), 0});
  CHECK(!slot_overflow.has_value());
  if (!slot_overflow) {
    CHECK(slot_overflow.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(ledger.snapshot() == before);
}

void test_zero_byte_slots_and_table_limits(const Profile &profile) {
  auto created = make_ledger(profile.byte_limit, profile.slot_limit,
                             profile.max_grants, profile.max_records);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  CHECK(ledger.snapshot().total == 0 && ledger.snapshot().slots == 0);

  // A zero-byte grant still holds and returns a logical slot.
  auto first = ledger.try_reserve(MemoryEstimate{0, 0, 1, 0});
  CHECK(first.has_value());
  CHECK(ledger.snapshot().total == 0 && ledger.snapshot().slots == 1);
  auto second = ledger.try_reserve(MemoryEstimate{0, 0, 1, 0});
  CHECK(second.has_value());
  CHECK(ledger.snapshot().slots == 2);
  auto third = ledger.try_reserve(MemoryEstimate{0, 0, 1, 0});
  CHECK(!third.has_value());
  if (!third) {
    CHECK(third.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(ledger.snapshot().slots == 2);
  first.value().rollback();
  CHECK(ledger.snapshot().slots == 1);
  first.value().rollback();
  CHECK(ledger.snapshot().slots == 1);

  // Table exhaustion: a single grant record admits one grant at a time.
  auto single = make_ledger(profile.byte_limit, profile.slot_limit, 1, 1);
  CHECK(single.has_value());
  if (!single) {
    return;
  }
  Ledger &one = *single.value();
  auto live = one.try_reserve(MemoryEstimate{10, 0, 0, 0});
  CHECK(live.has_value());
  const LedgerSnapshot full = one.snapshot();
  auto exhausted = one.try_reserve(MemoryEstimate{0, 0, 0, 0});
  CHECK(!exhausted.has_value());
  if (!exhausted) {
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(one.snapshot() == full);
  live.value().rollback();
  auto reused = one.try_reserve(MemoryEstimate{0, 0, 0, 0});
  CHECK(reused.has_value());
  CHECK(one.snapshot().total == 0);

  // Generation overflow: retire the record instead of wrapping to a stale id.
  Ledger::Limits limits;
  limits.byte_limit = 100;
  limits.slot_limit = 0;
  limits.max_grants = 1;
  limits.max_records = 1;
  limits.generation_limit = 2;
  auto created_gen = Ledger::create(limits);
  CHECK(created_gen.has_value());
  if (!created_gen) {
    return;
  }
  Ledger &generations = *created_gen.value();
  for (int cycle = 0; cycle < 2; ++cycle) {
    auto grant = generations.try_reserve(MemoryEstimate{1, 0, 0, 0});
    CHECK(grant.has_value());
    grant.value().rollback();
  }
  const LedgerSnapshot retired = generations.snapshot();
  CHECK(retired.total == 0);
  auto wrapped = generations.try_reserve(MemoryEstimate{1, 0, 0, 0});
  CHECK(!wrapped.has_value());
  if (!wrapped) {
    CHECK(wrapped.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(generations.snapshot() == retired);
}

void test_create_validates_limits() {
  auto zero_grants = Ledger::create(Ledger::Limits{100, 2, 0, 4});
  CHECK(!zero_grants.has_value());
  if (!zero_grants) {
    CHECK(zero_grants.error().code() == StatusCode::invalid_argument);
  }
  auto zero_records = Ledger::create(Ledger::Limits{100, 2, 4, 0});
  CHECK(!zero_records.has_value());
  if (!zero_records) {
    CHECK(zero_records.error().code() == StatusCode::invalid_argument);
  }
  auto zero_generation = Ledger::create(Ledger::Limits{100, 2, 4, 4, 0});
  CHECK(!zero_generation.has_value());
  if (!zero_generation) {
    CHECK(zero_generation.error().code() == StatusCode::invalid_argument);
  }

  // Table byte sizes are proven with checked multiplication before allocation.
  Ledger::Limits grant_overflow;
  grant_overflow.byte_limit = 100;
  grant_overflow.slot_limit = 2;
  grant_overflow.max_grants = std::numeric_limits<std::uint64_t>::max();
  grant_overflow.max_records = 4;
  auto grant_multiply = Ledger::create(grant_overflow);
  CHECK(!grant_multiply.has_value());
  if (!grant_multiply) {
    CHECK(grant_multiply.error().code() == StatusCode::resource_exhausted);
  }
  Ledger::Limits record_overflow;
  record_overflow.byte_limit = 100;
  record_overflow.slot_limit = 2;
  record_overflow.max_grants = 4;
  record_overflow.max_records = std::numeric_limits<std::uint64_t>::max();
  auto record_multiply = Ledger::create(record_overflow);
  CHECK(!record_multiply.has_value());
  if (!record_multiply) {
    CHECK(record_multiply.error().code() == StatusCode::resource_exhausted);
  }
  Ledger::Limits index_overflow;
  index_overflow.byte_limit = 100;
  index_overflow.slot_limit = 2;
  index_overflow.max_grants =
      static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1;
  index_overflow.max_records = 4;
  auto grant_index = Ledger::create(index_overflow);
  CHECK(!grant_index.has_value());
  if (!grant_index) {
    CHECK(grant_index.error().code() == StatusCode::resource_exhausted);
  }

  // Zero byte and slot limits are valid: only zero-cost work fits.
  auto zero = Ledger::create(Ledger::Limits{0, 0, 1, 1});
  CHECK(zero.has_value());
  if (zero) {
    Ledger &empty = *zero.value();
    auto grant = empty.try_reserve(MemoryEstimate{0, 0, 0, 0});
    CHECK(grant.has_value());
    CHECK(empty.snapshot().total == 0);
    auto cost = empty.try_reserve(MemoryEstimate{1, 0, 0, 0});
    CHECK(!cost.has_value());
  }
}

void test_move_and_rollback(const Profile &profile) {
  auto created = make_ledger(profile.byte_limit, profile.slot_limit,
                             profile.max_grants, profile.max_records);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  auto weights =
      publish_single(ledger, MemoryEstimate{profile.weights_bytes, 0, 0, 0},
                     AllocationFact{alloc_id(1), AllocationClass::weights,
                                    profile.weights_bytes});
  CHECK(weights.has_value());
  auto host =
      publish_single(ledger, MemoryEstimate{profile.old_root_bytes, 0, 0, 0},
                     AllocationFact{alloc_id(2), AllocationClass::host,
                                    profile.old_root_bytes});
  CHECK(host.has_value());
  CHECK(ledger.snapshot().total == 60);

  auto acquired = ledger.try_reserve(profile.replacement);
  CHECK(acquired.has_value());
  if (!acquired) {
    return;
  }
  LedgerReservation first = std::move(acquired.value());
  CHECK(first.active());
  CHECK(!acquired.value().active());
  acquired.value().rollback();
  CHECK(ledger.snapshot().total == 90);

  // Destruction of the final owner rolls the grant back exactly once, and the
  // moved-from reservation never touches the successor.
  {
    LedgerReservation second = std::move(first);
    CHECK(!first.active());
    first.rollback();
    CHECK(ledger.snapshot().total == 90);
  }
  CHECK(ledger.snapshot().total == 60);
  CHECK(ledger.snapshot().slots == 0);
  CHECK(ledger.snapshot().active_grants == 0);

  // Explicit rollback is idempotent.
  auto another = ledger.try_reserve(MemoryEstimate{10, 0, 0, 0});
  CHECK(another.has_value());
  if (!another) {
    return;
  }
  another.value().rollback();
  CHECK(ledger.snapshot().total == 60);
  another.value().rollback();
  CHECK(ledger.snapshot().total == 60);

  // Move assignment settles the old owner before adopting the new grant.
  auto left = ledger.try_reserve(MemoryEstimate{10, 0, 0, 0});
  auto right = ledger.try_reserve(MemoryEstimate{20, 0, 0, 0});
  CHECK(left.has_value() && right.has_value());
  if (!left || !right) {
    return;
  }
  right.value() = std::move(left.value());
  CHECK(!left.value().active());
  CHECK(right.value().active());
  CHECK(ledger.snapshot().total == 70);
  CHECK(ledger.snapshot().active_grants == 1);
}

void test_governor_hysteresis() {
  auto invalid = BudgetGovernor::from(PressureLimits{90, 90});
  CHECK(!invalid.has_value());
  if (!invalid) {
    CHECK(invalid.error().code() == StatusCode::invalid_argument);
  }
  auto inverted = BudgetGovernor::from(PressureLimits{70, 90});
  CHECK(!inverted.has_value());
  auto broken = BudgetGovernor::from(PressureLimits{0, 0});
  CHECK(!broken.has_value());

  auto created = BudgetGovernor::from(PressureLimits{90, 70});
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  BudgetGovernor &governor = created.value();
  const std::array<std::uint64_t, 6> series{89, 90, 89, 71, 70, 69};
  const std::array<bool, 6> expected{false, true, true, true, true, false};
  std::array<bool, 6> states{};
  for (std::size_t index = 0; index < series.size(); ++index) {
    PressureSample sample;
    sample.fresh = true;
    sample.footprint_available = true;
    sample.footprint_bytes = series[index];
    sample.pressure_available = true;
    sample.pressure = PressureLevel::normal;
    const PressureDecision decision = governor.observe(sample, {});
    states[index] = decision.paused;
    if (index == 0) {
      CHECK(!decision.triggered && !decision.resumed && !decision.paused);
    }
    if (index == 1) {
      CHECK(decision.triggered && !decision.resumed);
    }
    if (index == 5) {
      CHECK(decision.resumed && !decision.paused);
    }
  }
  CHECK(states == expected);
}

void test_governor_pressure_and_blocks() {
  auto created = BudgetGovernor::from(PressureLimits{90, 70});
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  BudgetGovernor &governor = created.value();
  const auto normal_below = [](std::uint64_t bytes) {
    PressureSample sample;
    sample.fresh = true;
    sample.footprint_available = true;
    sample.footprint_bytes = bytes;
    sample.pressure_available = true;
    sample.pressure = PressureLevel::normal;
    return sample;
  };

  // OS warning or critical pressure pauses even below the low watermark.
  PressureSample warning = normal_below(50);
  warning.pressure = PressureLevel::warning;
  PressureDecision decision = governor.observe(warning, {});
  CHECK(decision.paused && decision.triggered);
  decision = governor.observe(warning, {});
  CHECK(decision.paused);
  PressureSample critical = normal_below(50);
  critical.pressure = PressureLevel::critical;
  decision = governor.observe(critical, {});
  CHECK(decision.paused);

  // Missing recovery data never resumes: a stale sample, an unavailable
  // footprint, or an unavailable pressure reading with no recovery evidence.
  PressureSample stale = normal_below(50);
  stale.fresh = false;
  decision = governor.observe(stale, {});
  CHECK(decision.paused && !decision.resumed);
  PressureSample no_footprint = normal_below(50);
  no_footprint.footprint_available = false;
  no_footprint.footprint_bytes = 0;
  decision = governor.observe(no_footprint, {});
  CHECK(decision.paused && !decision.resumed);

  // A safety block (quarantine) keeps admission paused during recovery.
  PressureSample blocked = normal_below(50);
  blocked.safety_blocked = true;
  decision = governor.observe(blocked, {});
  CHECK(decision.paused && !decision.resumed);
  CHECK(decision.resume_blocked_by_safety);

  // With the block cleared, a fresh normal sample below low resumes.
  decision = governor.observe(normal_below(50), {});
  CHECK(!decision.paused && decision.resumed);
}

void test_governor_victim_selection() {
  auto created = BudgetGovernor::from(PressureLimits{90, 70});
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  BudgetGovernor &governor = created.value();
  PressureSample high;
  high.fresh = true;
  high.footprint_available = true;
  high.footprint_bytes = 95;

  const auto base_victim = [] {
    PressureVictim v;
    v.low_priority = true;
    v.fenced_runnable = true;
    v.has_retained_history = true;
    return v;
  };
  std::array<PressureVictim, 7> victims{};
  victims[0] = base_victim();
  victims[0].low_priority = false;
  victims[1] = base_victim();
  victims[1].priority = 2;
  victims[1].age = 10;
  victims[2] = base_victim();
  victims[2].priority = 1;
  victims[2].age = 100;
  victims[3] = base_victim();
  victims[3].quarantined = true;
  victims[3].priority = 9;
  victims[4] = base_victim();
  victims[4].fenced_runnable = false;
  victims[4].priority = 9;
  victims[5] = base_victim();
  victims[5].pending_close = true;
  victims[5].priority = 9;
  victims[6] = base_victim();
  victims[6].priority = 2;
  victims[6].age = 50;

  PressureDecision decision = governor.observe(high, victims);
  CHECK(decision.paused && decision.triggered);
  CHECK(decision.victim.has_value());
  if (decision.victim) {
    // Among eligible victims the largest priority value wins; the priority-2
    // tie breaks toward the older age 50 (index 6).
    CHECK(*decision.victim == 6);
  }
  CHECK(!decision.no_victim);

  // No eligible victim: ineligible sessions are never chosen.
  std::array<PressureVictim, 2> ineligible{victims[3], victims[4]};
  decision = governor.observe(high, ineligible);
  CHECK(decision.paused && !decision.victim.has_value());
  CHECK(decision.no_victim);
}

} // namespace

int main() {
  const Profile profile = load_profile();
  test_exact_cap(profile);
  test_competing_grants(profile);
  test_amend(profile);
  test_overflow();
  test_zero_byte_slots_and_table_limits(profile);
  test_create_validates_limits();
  test_move_and_rollback(profile);
  test_governor_hysteresis();
  test_governor_pressure_and_blocks();
  test_governor_victim_selection();
  return edgellm::test::failures == 0 ? 0 : 1;
}

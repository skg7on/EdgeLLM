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

// T-M2-04.identity: charges are keyed by backing allocation identity. Aliases,
// mapped slices and shared arenas count once; identical indices on different
// devices are distinct; contradictory sizes and stale generations fail closed.
// Materialized bytes move pending -> resident exactly once, unused balances
// settle at publication, pool slots transfer and hold until logical release,
// abort retires survivors, and reclaim requires zero refs, zero leases and a
// validated release proof.

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>

#include <edgellm/types.hpp>

#include "state/ledger.hpp"
#include "test_support.hpp"

namespace {

using edgellm::AllocationClass;
using edgellm::AllocationFact;
using edgellm::AllocationId;
using edgellm::AllocationState;
using edgellm::ChargeSet;
using edgellm::GraphCache;
using edgellm::Ledger;
using edgellm::LedgerSnapshot;
using edgellm::MemoryEstimate;
using edgellm::ReleaseClaims;
using edgellm::ReleaseProof;
using edgellm::StatusCode;

[[nodiscard]] AllocationId make_id(std::uint64_t domain = 1,
                                   std::uint64_t arena = 1,
                                   std::uint64_t index = 1,
                                   std::uint64_t generation = 1) {
  return AllocationId{domain, arena, index, generation};
}

[[nodiscard]] edgellm::Result<std::unique_ptr<Ledger>>
make_ledger(std::uint64_t byte_limit = 200, std::uint64_t slot_limit = 4,
            std::uint64_t max_grants = 16, std::uint64_t max_records = 16) {
  Ledger::Limits limits;
  limits.byte_limit = byte_limit;
  limits.slot_limit = slot_limit;
  limits.max_grants = max_grants;
  limits.max_records = max_records;
  return Ledger::create(limits);
}

[[nodiscard]] edgellm::Result<ReleaseProof> fenced(const AllocationId &id) {
  return ReleaseProof::from(id, ReleaseClaims{true, false, true, false});
}

[[nodiscard]] edgellm::Result<ChargeSet>
publish_facts(Ledger &ledger, MemoryEstimate estimate,
              std::span<const AllocationFact> facts) {
  auto reservation = ledger.try_reserve(estimate);
  if (!reservation) {
    return edgellm::fail<ChargeSet>(reservation.error());
  }
  auto prepared = ledger.prepare(reservation.value(), facts);
  if (!prepared) {
    return edgellm::fail<ChargeSet>(prepared.error());
  }
  return edgellm::ok(prepared.value().publish());
}

[[nodiscard]] edgellm::Result<ChargeSet>
publish_one(Ledger &ledger, MemoryEstimate estimate, AllocationFact fact) {
  const std::array<AllocationFact, 1> facts{fact};
  return publish_facts(ledger, estimate, facts);
}

void test_alias() {
  const AllocationFact view{make_id(1, 2, 3, 4), AllocationClass::kv, 20};

  auto one_ledger = make_ledger();
  CHECK(one_ledger.has_value());
  if (!one_ledger) {
    return;
  }
  // The approved grant covers two charges so a one-charge-per-view defect
  // reaches the resident comparison instead of failing the grant check.
  auto one =
      publish_one(*one_ledger.value(), MemoryEstimate{40, 0, 2, 0}, view);
  CHECK(one.has_value());
  const LedgerSnapshot one_view = (*one_ledger.value()).snapshot();
  CHECK(one_view.resident == 20);

  // Two views of the same backing storage: one charge, two references.
  auto two_ledger = make_ledger();
  CHECK(two_ledger.has_value());
  if (!two_ledger) {
    return;
  }
  const std::array<AllocationFact, 2> views{view, view};
  auto two =
      publish_facts(*two_ledger.value(), MemoryEstimate{40, 0, 2, 0}, views);
  CHECK(two.has_value());
  if (!two) {
    return;
  }
  const LedgerSnapshot two_views = (*two_ledger.value()).snapshot();
  CHECK(two_views.resident == one_view.resident);
  CHECK(two_views.resident == 20);
  CHECK(two.value().size() == 1);
  CHECK(two.value().entries().size() == 1 &&
        two.value().entries()[0].refs == 2);
  const auto state = (*two_ledger.value()).allocation(view.id);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->capacity_bytes == 20 && state->refs == 2);
    CHECK(state->slots == 1);
  }
}

void test_shared_arena_occupancy() {
  auto ledger = make_ledger();
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId arena{1, 7, 0, 1};

  // A preallocated arena is charged once as retained allocator capacity.
  auto arena_set = publish_one(
      l, MemoryEstimate{64, 0, 0, 0},
      AllocationFact{arena, AllocationClass::allocator_retained, 64});
  CHECK(arena_set.has_value());
  if (!arena_set) {
    return;
  }
  CHECK(l.snapshot().resident == 64);

  // A KV page backed by the same shared arena storage occupies a pool slot;
  // it moves the class of the same charge without adding bytes.
  auto pool_page = publish_one(l, MemoryEstimate{0, 0, 1, 0},
                               AllocationFact{arena, AllocationClass::kv, 64});
  CHECK(pool_page.has_value());
  if (!pool_page) {
    return;
  }
  CHECK(l.snapshot().resident == 64);
  CHECK(l.snapshot().pending == 0);
  CHECK(l.snapshot().occupied_slots == 1 && l.snapshot().held_slots == 0);
  auto state = l.allocation(arena);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->cls == AllocationClass::kv);
    CHECK(state->capacity_bytes == 64 && state->refs == 2);
    CHECK(state->slots == 1);
  }

  // A further shared view neither adds bytes nor occupies another slot.
  auto shared_view =
      publish_one(l, MemoryEstimate{0, 0, 0, 0},
                  AllocationFact{arena, AllocationClass::kv, 64});
  CHECK(shared_view.has_value());
  if (!shared_view) {
    return;
  }
  CHECK(l.snapshot().resident == 64 && l.snapshot().occupied_slots == 1);
  state = l.allocation(arena);
  CHECK(state.has_value() && state->refs == 3);

  // The pool slot is held until the final reference is logically released.
  l.retire(std::move(pool_page.value()));
  CHECK(l.snapshot().occupied_slots == 1);
  l.retire(std::move(arena_set.value()));
  CHECK(l.snapshot().occupied_slots == 1);
  l.retire(std::move(shared_view.value()));
  CHECK(l.snapshot().occupied_slots == 0);
  CHECK(l.snapshot().retiring == 64 && l.snapshot().resident == 64);

  auto proof = fenced(arena);
  CHECK(proof.has_value());
  if (proof) {
    CHECK(l.reclaim(proof.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0 && l.snapshot().retiring == 0);
}

void test_mapped_slices() {
  auto ledger = make_ledger();
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId slice{1, 3, 9, 1};
  const std::array<AllocationFact, 2> facts{
      AllocationFact{slice, AllocationClass::weights, 30},
      AllocationFact{slice, AllocationClass::weights, 30}};
  auto set = publish_facts(l, MemoryEstimate{30, 0, 0, 0}, facts);
  CHECK(set.has_value());
  if (!set) {
    return;
  }
  CHECK(l.snapshot().resident == 30);
  CHECK(set.value().size() == 1);
  l.retire(std::move(set.value()));
  CHECK(l.snapshot().retiring == 30);
  auto proof = fenced(slice);
  CHECK(proof.has_value());
  if (proof) {
    CHECK(l.reclaim(proof.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0);
}

void test_identical_indices_on_different_devices() {
  auto ledger = make_ledger();
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId device_a{1, 5, 2, 1};
  const AllocationId device_b{2, 5, 2, 1};
  const std::array<AllocationFact, 2> facts{
      AllocationFact{device_a, AllocationClass::weights, 10},
      AllocationFact{device_b, AllocationClass::weights, 10}};
  auto set = publish_facts(l, MemoryEstimate{20, 0, 0, 0}, facts);
  CHECK(set.has_value());
  if (!set) {
    return;
  }
  CHECK(set.value().size() == 2);
  CHECK(l.snapshot().resident == 20);
  CHECK(l.allocation(device_a).has_value());
  CHECK(l.allocation(device_b).has_value());

  l.retire(std::move(set.value()));
  CHECK(l.snapshot().retiring == 20);
  auto proof_a = fenced(device_a);
  CHECK(proof_a.has_value());
  if (proof_a) {
    CHECK(l.reclaim(proof_a.value()).has_value());
  }
  CHECK(l.snapshot().resident == 10 && l.snapshot().retiring == 10);
  CHECK(l.allocation(device_a).has_value() == false);
  CHECK(l.allocation(device_b).has_value());
  auto proof_b = fenced(device_b);
  CHECK(proof_b.has_value());
  if (proof_b) {
    CHECK(l.reclaim(proof_b.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0 && l.snapshot().retiring == 0);
}

void test_contradictory_sizes() {
  auto ledger = make_ledger();
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId id = make_id(1, 2, 3, 1);

  // Same identity reported twice at contradictory capacities: the whole report
  // is rejected with the reservation still active and no mutation at all.
  auto reservation = l.try_reserve(MemoryEstimate{20, 0, 0, 0});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  const std::array<AllocationFact, 2> conflicting{
      AllocationFact{id, AllocationClass::weights, 10},
      AllocationFact{id, AllocationClass::weights, 20}};
  const LedgerSnapshot before = l.snapshot();
  auto prepared = l.prepare(reservation.value(), conflicting);
  CHECK(!prepared.has_value());
  if (!prepared) {
    CHECK(prepared.error().code() == StatusCode::invalid_argument);
  }
  CHECK(l.snapshot() == before);
  CHECK(!l.allocation(id).has_value());
  CHECK(reservation.value().active());
  reservation.value().rollback();
  CHECK(l.snapshot().total == 0);

  // A live allocation re-reported at a different capacity is rejected too.
  auto live = publish_one(l, MemoryEstimate{10, 0, 0, 0},
                          AllocationFact{id, AllocationClass::weights, 10});
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  auto second = l.try_reserve(MemoryEstimate{20, 0, 0, 0});
  CHECK(second.has_value());
  if (!second) {
    return;
  }
  const std::array<AllocationFact, 1> changed{
      AllocationFact{id, AllocationClass::weights, 20}};
  const LedgerSnapshot live_before = l.snapshot();
  auto rejected = l.prepare(second.value(), changed);
  CHECK(!rejected.has_value());
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::invalid_argument);
  }
  CHECK(l.snapshot() == live_before);
  CHECK(second.value().active());
  second.value().rollback();
  CHECK(l.snapshot().resident == 10 && l.snapshot().pending == 0);
}

void test_generation_reuse_and_duplicate_release() {
  auto ledger = make_ledger();
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId first = make_id(1, 5, 2, 1);

  auto first_set =
      publish_one(l, MemoryEstimate{10, 0, 0, 0},
                  AllocationFact{first, AllocationClass::weights, 10});
  CHECK(first_set.has_value());
  if (!first_set) {
    return;
  }
  l.retire(std::move(first_set.value()));
  CHECK(l.snapshot().retiring == 10);
  auto first_proof = fenced(first);
  CHECK(first_proof.has_value());
  if (first_proof) {
    CHECK(l.reclaim(first_proof.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0 && l.snapshot().retiring == 0);

  // The same slot is reused under a new generation.
  const AllocationId second = make_id(1, 5, 2, 2);
  auto second_set =
      publish_one(l, MemoryEstimate{12, 0, 0, 0},
                  AllocationFact{second, AllocationClass::weights, 12});
  CHECK(second_set.has_value());
  if (!second_set) {
    return;
  }
  CHECK(l.snapshot().resident == 12);

  // A delayed duplicate release for the old generation cannot free, or even
  // change, its successor.
  const LedgerSnapshot reused = l.snapshot();
  auto duplicate = fenced(first);
  CHECK(duplicate.has_value());
  if (duplicate) {
    auto rejected = l.reclaim(duplicate.value());
    CHECK(!rejected.has_value());
    if (!rejected) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
  }
  CHECK(l.snapshot() == reused);

  // A stale fact for the old generation while the new one is live conflicts,
  // as does premature reuse of the slot before the new charge is reclaimed.
  auto stale_reservation = l.try_reserve(MemoryEstimate{10, 0, 0, 0});
  CHECK(stale_reservation.has_value());
  if (stale_reservation) {
    const std::array<AllocationFact, 1> stale{
        AllocationFact{first, AllocationClass::weights, 10}};
    auto rejected = l.prepare(stale_reservation.value(), stale);
    CHECK(!rejected.has_value());
    if (!rejected) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
    stale_reservation.value().rollback();
  }
  LedgerSnapshot s = l.snapshot();
  CHECK(s.resident == 12 && s.pending == 0 && s.retiring == 0 &&
        s.total == 12 && s.slots == 0);
  auto premature_reservation = l.try_reserve(MemoryEstimate{12, 0, 0, 0});
  CHECK(premature_reservation.has_value());
  if (premature_reservation) {
    const std::array<AllocationFact, 1> premature{
        AllocationFact{make_id(1, 5, 2, 3), AllocationClass::weights, 12}};
    auto rejected = l.prepare(premature_reservation.value(), premature);
    CHECK(!rejected.has_value());
    if (!rejected) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
    premature_reservation.value().rollback();
  }
  s = l.snapshot();
  CHECK(s.resident == 12 && s.pending == 0 && s.retiring == 0 &&
        s.total == 12 && s.slots == 0);

  l.retire(std::move(second_set.value()));
  auto second_proof = fenced(second);
  CHECK(second_proof.has_value());
  if (second_proof) {
    CHECK(l.reclaim(second_proof.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0);

  // After reclaim the slot may be reused again with the next generation.
  auto third_set = publish_one(
      l, MemoryEstimate{9, 0, 0, 0},
      AllocationFact{make_id(1, 5, 2, 3), AllocationClass::weights, 9});
  CHECK(third_set.has_value());
  if (third_set) {
    CHECK(l.snapshot().resident == 9);
  }
}

void test_dense_overlap() {
  auto ledger = make_ledger(100, 2, 8, 8);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();

  // Baseline: 40 bytes of weights and a 20-byte old KV root that occupies one
  // of the two pool slots.
  auto weights = publish_one(
      l, MemoryEstimate{40, 0, 0, 0},
      AllocationFact{make_id(1, 1, 1, 1), AllocationClass::weights, 40});
  CHECK(weights.has_value());
  const AllocationId old_root_id = make_id(1, 2, 1, 1);
  auto old_root =
      publish_one(l, MemoryEstimate{20, 0, 1, 0},
                  AllocationFact{old_root_id, AllocationClass::kv, 20});
  CHECK(old_root.has_value());
  if (!weights || !old_root) {
    return;
  }
  CHECK(l.snapshot().resident == 60 && l.snapshot().occupied_slots == 1);
  CHECK(l.snapshot().pending == 0);

  // An independent 10-byte grant stays live throughout.
  auto independent = l.try_reserve(MemoryEstimate{0, 10, 0, 0});
  CHECK(independent.has_value());
  if (!independent) {
    return;
  }

  // Before replacement: 60 / 10 / 0 / 70.
  LedgerSnapshot s = l.snapshot();
  CHECK(s.resident == 60 && s.pending == 10 && s.retiring == 0 &&
        s.total == 70);

  auto reservation = l.try_reserve(MemoryEstimate{20, 6, 1, 4});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  // Reserved: 60 / 40 / 0 / 100.
  s = l.snapshot();
  CHECK(s.resident == 60 && s.pending == 40 && s.retiring == 0 &&
        s.total == 100);

  const AllocationId new_root_id = make_id(1, 2, 2, 1);
  const std::array<AllocationFact, 1> new_root_facts{
      AllocationFact{new_root_id, AllocationClass::kv, 20}};
  auto prepared = l.prepare(reservation.value(), new_root_facts);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  // 20 materialized, staging and margin held: 80 / 20 / 0 / 100.
  s = l.snapshot();
  CHECK(s.resident == 80 && s.pending == 20 && s.retiring == 0 &&
        s.total == 100);
  CHECK(s.occupied_slots == 2 && s.held_slots == 0 && s.slots == 2);

  auto new_root = prepared.value().publish();
  // Publication settles staging and margin.
  s = l.snapshot();
  CHECK(s.resident == 80 && s.pending == 10 && s.retiring == 0 &&
        s.total == 90);

  l.retire(std::move(old_root.value()));
  // Published, old root awaiting close: 80 / 10 / 20 / 90.
  s = l.snapshot();
  CHECK(s.resident == 80 && s.pending == 10 && s.retiring == 20 &&
        s.total == 90);
  CHECK(s.occupied_slots == 1); // old root's pool slot released logically

  auto proof = fenced(old_root_id);
  CHECK(proof.has_value());
  if (proof) {
    CHECK(l.reclaim(proof.value()).has_value());
  }
  // Old storage physically released: 60 / 10 / 0 / 70.
  s = l.snapshot();
  CHECK(s.resident == 60 && s.pending == 10 && s.retiring == 0 &&
        s.total == 70);
  CHECK(s.occupied_slots == 1);
  CHECK(new_root.size() == 1);
}

void test_actual_below_approved() {
  auto ledger = make_ledger(100, 2);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId id = make_id(1, 3, 1, 1);

  auto reservation = l.try_reserve(MemoryEstimate{20, 0, 0, 0});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  const std::array<AllocationFact, 1> facts{
      AllocationFact{id, AllocationClass::weights, 18}};
  auto prepared = l.prepare(reservation.value(), facts);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  // Actual 18 materialized from an approved 20; 2 remains pending until the
  // publication is resolved.
  CHECK(l.snapshot().resident == 18 && l.snapshot().pending == 2);
  CHECK(l.snapshot().total == 20);
  auto set = prepared.value().publish();
  CHECK(l.snapshot().resident == 18 && l.snapshot().pending == 0);
  CHECK(l.snapshot().total == 18);
  CHECK(l.snapshot().peak == 20);

  // Actual 21 against approved 20 is rejected before publication.
  auto growth = l.try_reserve(MemoryEstimate{20, 0, 0, 0});
  CHECK(growth.has_value());
  if (!growth) {
    return;
  }
  const std::array<AllocationFact, 1> too_much{
      AllocationFact{make_id(1, 3, 2, 1), AllocationClass::weights, 21}};
  const LedgerSnapshot before = l.snapshot();
  auto rejected = l.prepare(growth.value(), too_much);
  CHECK(!rejected.has_value());
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(l.snapshot() == before);
  CHECK(growth.value().active());
  CHECK(!l.allocation(too_much[0].id).has_value());
  growth.value().rollback();
  CHECK(l.snapshot().pending == 0);

  // A reservation rolled back before preparation cannot be prepared.
  auto stale = l.try_reserve(MemoryEstimate{1, 0, 0, 0});
  CHECK(stale.has_value());
  if (stale) {
    stale.value().rollback();
    std::array<AllocationFact, 0> none{};
    auto prepared_stale = l.prepare(stale.value(), none);
    CHECK(!prepared_stale.has_value());
    if (!prepared_stale) {
      CHECK(prepared_stale.error().code() == StatusCode::invalid_argument);
    }
  }
}

void test_abort_after_partial_allocation() {
  auto ledger = make_ledger(100, 2);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId id = make_id(1, 4, 1, 1);

  {
    auto reservation = l.try_reserve(MemoryEstimate{20, 6, 1, 4});
    CHECK(reservation.has_value());
    if (!reservation) {
      return;
    }
    const std::array<AllocationFact, 1> facts{
        AllocationFact{id, AllocationClass::kv, 20}};
    auto prepared = l.prepare(reservation.value(), facts);
    CHECK(prepared.has_value());
    if (!prepared) {
      return;
    }
    const LedgerSnapshot s = l.snapshot();
    CHECK(s.resident == 20 && s.pending == 10 && s.retiring == 0 &&
          s.total == 30);
    CHECK(s.occupied_slots == 1 && s.held_slots == 0);
    // Scope exit destroys the unpublished preparation: abort retires the
    // surviving allocation and settles the residual staging and margin.
  }
  LedgerSnapshot s = l.snapshot();
  CHECK(s.resident == 20 && s.retiring == 20 && s.pending == 0 &&
        s.total == 20);
  CHECK(s.occupied_slots == 0);
  const auto state = l.allocation(id);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->retiring);
    CHECK(state->refs == 0 && state->leases == 0);
  }
  auto proof = fenced(id);
  CHECK(proof.has_value());
  if (proof) {
    CHECK(l.reclaim(proof.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0 && l.snapshot().retiring == 0 &&
        l.snapshot().total == 0);
}

void test_delayed_scratch_release_and_leases() {
  auto ledger = make_ledger(100, 2);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId scratch = make_id(1, 9, 1, 1);

  auto set =
      publish_one(l, MemoryEstimate{0, 6, 0, 0},
                  AllocationFact{scratch, AllocationClass::execution, 6});
  CHECK(set.has_value());
  if (!set) {
    return;
  }
  CHECK(l.snapshot().resident == 6 && l.snapshot().pending == 0);
  CHECK(l.add_lease(scratch).has_value());
  l.retire(std::move(set.value()));
  CHECK(l.snapshot().resident == 6 && l.snapshot().retiring == 6);

  // The completion fence alone is not enough while a lease is outstanding,
  // and the delayed physical release keeps the scratch charge resident.
  auto proof = fenced(scratch);
  CHECK(proof.has_value());
  if (!proof) {
    return;
  }
  auto blocked = l.reclaim(proof.value());
  CHECK(!blocked.has_value());
  if (!blocked) {
    CHECK(blocked.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(l.snapshot().resident == 6);
  auto state = l.allocation(scratch);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->leases == 1 && state->retiring);
  }

  CHECK(l.drop_lease(scratch).has_value());
  CHECK(l.snapshot().resident == 6);
  CHECK(l.reclaim(proof.value()).has_value());
  CHECK(l.snapshot().resident == 0 && l.snapshot().retiring == 0);
  CHECK(l.drop_lease(scratch).has_value() == false);
}

void test_multi_record_report_atomicity() {
  auto ledger = make_ledger(100, 4, 8, 2);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();

  // The allocation record table has room for two records; a three-record
  // report fails on the final record without publishing the first two.
  auto reservation = l.try_reserve(MemoryEstimate{30, 0, 0, 0});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  const std::array<AllocationFact, 3> three{
      AllocationFact{make_id(1, 1, 1, 1), AllocationClass::weights, 10},
      AllocationFact{make_id(1, 1, 2, 1), AllocationClass::weights, 10},
      AllocationFact{make_id(1, 1, 3, 1), AllocationClass::weights, 10}};
  const LedgerSnapshot before = l.snapshot();
  auto exhausted = l.prepare(reservation.value(), three);
  CHECK(!exhausted.has_value());
  if (!exhausted) {
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(l.snapshot() == before);
  CHECK(!l.allocation(three[0].id).has_value());
  CHECK(!l.allocation(three[1].id).has_value());
  CHECK(!l.allocation(three[2].id).has_value());
  CHECK(reservation.value().active());
  reservation.value().rollback();
  CHECK(l.snapshot().total == 0);

  // A contradiction in the final record of a report rejects the whole report.
  auto conflicting_reservation = l.try_reserve(MemoryEstimate{30, 0, 0, 0});
  CHECK(conflicting_reservation.has_value());
  if (conflicting_reservation) {
    const AllocationId first = make_id(1, 2, 1, 1);
    const std::array<AllocationFact, 3> conflicting{
        AllocationFact{first, AllocationClass::weights, 10},
        AllocationFact{make_id(1, 2, 2, 1), AllocationClass::weights, 10},
        AllocationFact{first, AllocationClass::weights, 11}};
    auto rejected = l.prepare(conflicting_reservation.value(), conflicting);
    CHECK(!rejected.has_value());
    if (!rejected) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
    CHECK(l.snapshot().total == 30);
    CHECK(l.snapshot().resident == 0 && l.snapshot().pending == 30);
    CHECK(!l.allocation(first).has_value());
    conflicting_reservation.value().rollback();
  }
  CHECK(l.snapshot().total == 0);

  // Publication records are bounded by the ledger limits and freed on publish.
  auto small = make_ledger(100, 0, 4, 2);
  CHECK(small.has_value());
  if (!small) {
    return;
  }
  Ledger &sm = *small.value();
  auto r1 = sm.try_reserve(MemoryEstimate{1, 0, 0, 0});
  CHECK(r1.has_value());
  const std::array<AllocationFact, 1> f1{
      AllocationFact{make_id(1, 1, 1, 1), AllocationClass::weights, 1}};
  auto p1 = sm.prepare(r1.value(), f1);
  CHECK(p1.has_value());
  auto r2 = sm.try_reserve(MemoryEstimate{1, 0, 0, 0});
  CHECK(r2.has_value());
  const std::array<AllocationFact, 1> f2{
      AllocationFact{make_id(1, 1, 2, 1), AllocationClass::weights, 1}};
  auto p2 = sm.prepare(r2.value(), f2);
  CHECK(p2.has_value());
  if (!p1 || !p2) {
    return;
  }
  auto r3 = sm.try_reserve(MemoryEstimate{0, 0, 0, 0});
  CHECK(r3.has_value());
  if (!r3) {
    return;
  }
  std::array<AllocationFact, 0> none{};
  const LedgerSnapshot full = sm.snapshot();
  auto p3 = sm.prepare(r3.value(), none);
  CHECK(!p3.has_value());
  if (!p3) {
    CHECK(p3.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(sm.snapshot() == full);
  CHECK(r3.value().active());

  auto published = p1.value().publish();
  CHECK(published.size() == 1);
  auto p3_retry = sm.prepare(r3.value(), none);
  CHECK(p3_retry.has_value());
  if (p3_retry) {
    CHECK(p3_retry.value().publish().empty());
  }
}

void test_class_change() {
  auto ledger = make_ledger(100, 2);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  const AllocationId id = make_id(1, 6, 1, 1);
  auto kv_set = publish_one(l, MemoryEstimate{20, 0, 1, 0},
                            AllocationFact{id, AllocationClass::kv, 20});
  CHECK(kv_set.has_value());
  if (!kv_set) {
    return;
  }
  CHECK(l.snapshot().resident == 20 && l.snapshot().occupied_slots == 1);
  auto state = l.allocation(id);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->cls == AllocationClass::kv);
  }

  // K -> A reclassifies the same charge: no bytes or slot are added.
  auto moved =
      publish_one(l, MemoryEstimate{0, 0, 0, 0},
                  AllocationFact{id, AllocationClass::allocator_retained, 20});
  CHECK(moved.has_value());
  if (!moved) {
    return;
  }
  CHECK(l.snapshot().resident == 20);
  CHECK(l.snapshot().occupied_slots == 1);
  state = l.allocation(id);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->cls == AllocationClass::allocator_retained);
    CHECK(state->capacity_bytes == 20 && state->refs == 2);
  }

  l.retire(std::move(kv_set.value()));
  CHECK(l.snapshot().occupied_slots == 1);
  l.retire(std::move(moved.value()));
  CHECK(l.snapshot().occupied_slots == 0 && l.snapshot().retiring == 20);
  auto proof = fenced(id);
  CHECK(proof.has_value());
  if (proof) {
    CHECK(l.reclaim(proof.value()).has_value());
  }
  CHECK(l.snapshot().resident == 0);
}

void test_slot_disposition() {
  auto ledger = make_ledger(100, 2);
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();

  // Two new KV allocations need two slots but only one is granted.
  auto reservation = l.try_reserve(MemoryEstimate{20, 0, 1, 0});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  const std::array<AllocationFact, 2> two_kv{
      AllocationFact{make_id(1, 8, 1, 1), AllocationClass::kv, 10},
      AllocationFact{make_id(1, 8, 2, 1), AllocationClass::kv, 10}};
  const LedgerSnapshot before = l.snapshot();
  auto rejected = l.prepare(reservation.value(), two_kv);
  CHECK(!rejected.has_value());
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(l.snapshot() == before);
  reservation.value().rollback();
  CHECK(l.snapshot().total == 0);

  // A granted slot with no KV charge is temporary and returns on settlement.
  auto temporary = l.try_reserve(MemoryEstimate{0, 0, 1, 0});
  CHECK(temporary.has_value());
  if (!temporary) {
    return;
  }
  CHECK(l.snapshot().held_slots == 1 && l.snapshot().slots == 1);
  std::array<AllocationFact, 0> none{};
  auto prepared = l.prepare(temporary.value(), none);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  CHECK(l.snapshot().held_slots == 1);
  auto empty = prepared.value().publish();
  CHECK(empty.empty());
  CHECK(l.snapshot().held_slots == 0 && l.snapshot().slots == 0);
  CHECK(l.snapshot().total == 0);
}

void test_release_proof_validation() {
  const AllocationId id = make_id(1, 1, 1, 1);
  CHECK(!ReleaseProof::from(id, ReleaseClaims{}).has_value());
  CHECK(!ReleaseProof::from(id, ReleaseClaims{true, false, false, false})
             .has_value());
  CHECK(!ReleaseProof::from(id, ReleaseClaims{false, false, true, false})
             .has_value());
  CHECK(!ReleaseProof::from(make_id(1, 1, 1, 0),
                            ReleaseClaims{true, false, true, false})
             .has_value());
  auto fenced_claims =
      ReleaseProof::from(id, ReleaseClaims{true, false, true, false});
  CHECK(fenced_claims.has_value());
  auto destroyed_claims =
      ReleaseProof::from(id, ReleaseClaims{false, true, false, true});
  CHECK(destroyed_claims.has_value());

  auto ledger = make_ledger();
  CHECK(ledger.has_value());
  if (!ledger) {
    return;
  }
  Ledger &l = *ledger.value();
  auto set = publish_one(l, MemoryEstimate{10, 0, 0, 0},
                         AllocationFact{id, AllocationClass::weights, 10});
  CHECK(set.has_value());
  if (!set || !fenced_claims || !destroyed_claims) {
    return;
  }
  // A live allocation is never reclaimed from a terminal or an absent report.
  const LedgerSnapshot live = l.snapshot();
  auto early = l.reclaim(fenced_claims.value());
  CHECK(!early.has_value());
  if (!early) {
    CHECK(early.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(l.snapshot() == live);

  // An unknown identity is rejected.
  auto unknown = ReleaseProof::from(make_id(9, 9, 9, 9),
                                    ReleaseClaims{true, false, true, false});
  CHECK(unknown.has_value());
  if (unknown) {
    auto missing = l.reclaim(unknown.value());
    CHECK(!missing.has_value());
    if (!missing) {
      CHECK(missing.error().code() == StatusCode::invalid_argument);
    }
  }

  l.retire(std::move(set.value()));
  CHECK(l.reclaim(destroyed_claims.value()).has_value());
  CHECK(l.snapshot().resident == 0);
}

void test_graph_cache_validation_and_disabled() {
  auto disabled = GraphCache::create(GraphCache::Limits{0, 0});
  CHECK(disabled.has_value());
  if (disabled) {
    GraphCache &cache = disabled.value();
    CHECK(!cache.enabled());
    CHECK(cache.max_bytes() == 0 && cache.max_entries() == 0);
    const AllocationId id = make_id();
    CHECK(!cache.insert(id, 1).has_value());
    CHECK(!cache.evict_oldest().has_value());
  }
  auto invalid_bytes = GraphCache::create(GraphCache::Limits{100, 0});
  CHECK(!invalid_bytes.has_value());
  if (!invalid_bytes) {
    CHECK(invalid_bytes.error().code() == StatusCode::invalid_argument);
  }
  auto invalid_entries = GraphCache::create(GraphCache::Limits{0, 10});
  CHECK(!invalid_entries.has_value());
  auto overflow = GraphCache::create(
      GraphCache::Limits{100, std::numeric_limits<std::uint64_t>::max()});
  CHECK(!overflow.has_value());
  if (!overflow) {
    CHECK(overflow.error().code() == StatusCode::resource_exhausted);
  }
}

void test_graph_cache_limits_and_reuse() {
  auto created = GraphCache::create(GraphCache::Limits{100, 2});
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  GraphCache &cache = created.value();
  const AllocationId a = make_id(1, 1, 1, 1);
  const AllocationId b = make_id(1, 1, 2, 1);
  const AllocationId c = make_id(1, 1, 3, 1);
  const AllocationId d = make_id(1, 1, 4, 1);

  CHECK(cache.insert(a, 40).has_value());
  CHECK(cache.insert(b, 40).has_value());
  CHECK(cache.bytes() == 80 && cache.entry_count() == 2);

  // Byte and entry limits are enforced independently.
  auto over_bytes = cache.insert(c, 30);
  CHECK(!over_bytes.has_value());
  if (!over_bytes) {
    CHECK(over_bytes.error().code() == StatusCode::resource_exhausted);
  }
  auto over_entries = cache.insert(c, 10);
  CHECK(!over_entries.has_value());
  if (!over_entries) {
    CHECK(over_entries.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(cache.bytes() == 80 && cache.entry_count() == 2);
  CHECK(!cache.insert(a, 10).has_value());

  // A leased entry is retained and skipped by eviction; the oldest unleased
  // entry is evicted and its capacity is reusable.
  CHECK(cache.lease(a).has_value());
  auto victim = cache.evict_oldest();
  CHECK(victim.has_value());
  if (victim) {
    CHECK(victim.value() == b);
  }
  CHECK(cache.bytes() == 40 && cache.entry_count() == 1);
  CHECK(cache.insert(c, 50).has_value());
  CHECK(cache.bytes() == 90 && cache.entry_count() == 2);

  // Every remaining entry is leased: no eligible victim.
  CHECK(cache.lease(c).has_value());
  auto stuck = cache.evict_oldest();
  CHECK(!stuck.has_value());
  if (!stuck) {
    CHECK(stuck.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(cache.bytes() == 90 && cache.entry_count() == 2);

  CHECK(cache.unlease(a).has_value());
  victim = cache.evict_oldest();
  CHECK(victim.has_value());
  if (victim) {
    CHECK(victim.value() == a);
  }
  CHECK(cache.bytes() == 50 && cache.entry_count() == 1);

  // The reused slot and byte budget accept a new entry up to the exact limits.
  CHECK(cache.insert(d, 50).has_value());
  CHECK(cache.bytes() == 100 && cache.entry_count() == 2);
  CHECK(!cache.unlease(a).has_value());
}

void test_same_batch_slot_conflict() {
  // Two facts in one report naming the same physical slot under different
  // generations must be rejected atomically: no second live charge.
  auto created = make_ledger(200, 4, 16, 16);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  auto reservation = ledger.try_reserve(MemoryEstimate{40, 0, 2, 0});
  CHECK(reservation.has_value());
  if (!reservation) {
    return;
  }
  const std::array<AllocationFact, 2> facts{
      AllocationFact{make_id(1, 1, 7, 1), AllocationClass::kv, 20},
      AllocationFact{make_id(1, 1, 7, 2), AllocationClass::kv, 20}};
  auto prepared = ledger.prepare(reservation.value(), facts);
  CHECK(!prepared.has_value());
  if (!prepared) {
    CHECK(prepared.error().code() == StatusCode::invalid_argument);
  }
  reservation.value().rollback();
  CHECK(ledger.snapshot().resident == 0);
  CHECK(ledger.snapshot().pending == 0);
  CHECK(ledger.snapshot().retiring == 0);
  CHECK(ledger.snapshot().slots == 0);
}

void test_teardown_sweeps_retiring() {
  // A charge retired without a physical-release proof stays retiring and
  // charged until verified teardown sweeps it under the context proof.
  auto created = make_ledger(200, 4, 16, 16);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  const std::array<AllocationFact, 1> facts{
      AllocationFact{make_id(1, 1, 3, 1), AllocationClass::kv, 20}};
  auto charge = publish_facts(ledger, MemoryEstimate{20, 0, 1, 0}, facts);
  CHECK(charge.has_value());
  if (!charge) {
    return;
  }
  ledger.retire(std::move(charge).value());
  CHECK(ledger.snapshot().resident == 20);
  CHECK(ledger.snapshot().retiring == 20);
  CHECK(ledger.snapshot().slots == 0);
  CHECK(ledger.reclaim_retiring_on_teardown() == 1);
  CHECK(ledger.snapshot().resident == 0);
  CHECK(ledger.snapshot().retiring == 0);
  CHECK(ledger.reclaim_retiring_on_teardown() == 0);
}

void test_prepared_alias_pins_record() {
  // Preparing an alias of A pins A's backing record until publication or
  // abort: retiring and reclaiming A in that interval cannot free its record
  // index for a successor allocation B to reuse.
  auto created = make_ledger(200, 4, 16, 16);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  const AllocationId a = make_id(1, 9, 1, 1);
  auto a_set = publish_one(ledger, MemoryEstimate{20, 0, 1, 0},
                           AllocationFact{a, AllocationClass::kv, 20});
  CHECK(a_set.has_value());
  if (!a_set) {
    return;
  }
  auto alias_reservation = ledger.try_reserve(MemoryEstimate{0, 0, 0, 0});
  CHECK(alias_reservation.has_value());
  if (!alias_reservation) {
    return;
  }
  const std::array<AllocationFact, 1> alias_facts{
      AllocationFact{a, AllocationClass::kv, 20}};
  auto prepared = ledger.prepare(alias_reservation.value(), alias_facts);
  CHECK(prepared.has_value());
  if (!prepared) {
    alias_reservation.value().rollback();
    return;
  }
  // A's pending alias reference keeps it live: the original retire does not
  // make it retiring and a release proof cannot reclaim it.
  ledger.retire(std::move(a_set.value()));
  CHECK(ledger.snapshot().resident == 20);
  CHECK(ledger.snapshot().retiring == 0);
  auto proof = fenced(a);
  CHECK(proof.has_value());
  if (proof) {
    auto early = ledger.reclaim(proof.value());
    CHECK(!early.has_value());
    if (!early) {
      CHECK(early.error().code() == StatusCode::resource_exhausted);
    }
  }
  auto pinned = ledger.allocation(a);
  CHECK(pinned.has_value());
  if (pinned) {
    CHECK(!pinned->retiring);
    CHECK(pinned->refs == 1 && pinned->cls == AllocationClass::kv);
  }

  // A successor allocation B gets its own record and keeps its own class and
  // reference count even while the alias of A is still unpublished.
  const AllocationId b = make_id(1, 9, 2, 1);
  auto b_set = publish_one(ledger, MemoryEstimate{12, 0, 0, 0},
                           AllocationFact{b, AllocationClass::weights, 12});
  CHECK(b_set.has_value());
  if (!b_set) {
    return;
  }
  CHECK(ledger.snapshot().resident == 32);
  auto b_state = ledger.allocation(b);
  CHECK(b_state.has_value());
  if (b_state) {
    CHECK(b_state->cls == AllocationClass::weights);
    CHECK(b_state->refs == 1 && b_state->slots == 0);
  }

  // Publishing the alias converts the pinned reference into the alias set's
  // own reference; A keeps its class and only retires once the alias is
  // retired too.
  auto alias_set = prepared.value().publish();
  auto a_state = ledger.allocation(a);
  CHECK(a_state.has_value());
  if (a_state) {
    CHECK(!a_state->retiring);
    CHECK(a_state->refs == 1 && a_state->cls == AllocationClass::kv);
    CHECK(a_state->slots == 1);
  }
  CHECK(b_state.has_value());
  auto b_after = ledger.allocation(b);
  CHECK(b_after.has_value());
  if (b_after) {
    CHECK(b_after->cls == AllocationClass::weights);
    CHECK(b_after->refs == 1 && b_after->slots == 0);
  }
  ledger.retire(std::move(alias_set));
  CHECK(ledger.snapshot().retiring == 20);
  if (proof) {
    CHECK(ledger.reclaim(proof.value()).has_value());
  }
  CHECK(ledger.snapshot().resident == 12);
  CHECK(ledger.snapshot().retiring == 0);

  // Aborting a prepared alias drops the pinned reference so A can retire and
  // reclaim normally afterwards.
  const AllocationId c = make_id(1, 9, 3, 1);
  auto c_set = publish_one(ledger, MemoryEstimate{8, 0, 0, 0},
                           AllocationFact{c, AllocationClass::weights, 8});
  CHECK(c_set.has_value());
  if (!c_set) {
    return;
  }
  auto abort_reservation = ledger.try_reserve(MemoryEstimate{0, 0, 0, 0});
  CHECK(abort_reservation.has_value());
  if (!abort_reservation) {
    return;
  }
  const std::array<AllocationFact, 1> c_alias{
      AllocationFact{c, AllocationClass::weights, 8}};
  {
    auto aborted = ledger.prepare(abort_reservation.value(), c_alias);
    CHECK(aborted.has_value());
  }
  auto c_state = ledger.allocation(c);
  CHECK(c_state.has_value());
  if (c_state) {
    CHECK(!c_state->retiring && c_state->refs == 1);
  }
  ledger.retire(std::move(c_set.value()));
  CHECK(ledger.snapshot().retiring == 8);
  auto c_proof = fenced(c);
  CHECK(c_proof.has_value());
  if (c_proof) {
    CHECK(ledger.reclaim(c_proof.value()).has_value());
  }
  CHECK(ledger.snapshot().resident == 12);
  CHECK(ledger.snapshot().retiring == 0);

  // If the original owner retires while a prepared alias is pending and the
  // preparation is then aborted, the backing record becomes retiring once the
  // pinned reference is dropped.
  const AllocationId d = make_id(1, 9, 4, 1);
  auto d_set = publish_one(ledger, MemoryEstimate{8, 0, 0, 0},
                           AllocationFact{d, AllocationClass::weights, 8});
  CHECK(d_set.has_value());
  if (!d_set) {
    return;
  }
  auto last_reservation = ledger.try_reserve(MemoryEstimate{0, 0, 0, 0});
  CHECK(last_reservation.has_value());
  if (!last_reservation) {
    return;
  }
  const std::array<AllocationFact, 1> d_alias{
      AllocationFact{d, AllocationClass::weights, 8}};
  {
    auto aborted = ledger.prepare(last_reservation.value(), d_alias);
    CHECK(aborted.has_value());
    if (!aborted) {
      return;
    }
    ledger.retire(std::move(d_set.value()));
    CHECK(ledger.snapshot().retiring == 0);
  }
  CHECK(ledger.snapshot().retiring == 8);
  auto d_proof = fenced(d);
  CHECK(d_proof.has_value());
  if (d_proof) {
    CHECK(ledger.reclaim(d_proof.value()).has_value());
  }
  CHECK(ledger.snapshot().resident == 12);
  CHECK(ledger.snapshot().retiring == 0);
}

void test_overlapping_prepared_aliases_count_one_slot() {
  // Two KV aliases of one retained arena prepared before either publishes plan
  // a slot transfer each, but only one transfer actually occurs: the backing
  // record holds one pool slot. Publishing both must count one occupied slot,
  // and retiring and reclaiming every reference must return it to zero.
  auto created = make_ledger(200, 4, 16, 16);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  const AllocationId arena = make_id(1, 12, 1, 1);
  auto retained = publish_one(
      ledger, MemoryEstimate{20, 0, 0, 0},
      AllocationFact{arena, AllocationClass::allocator_retained, 20});
  CHECK(retained.has_value());
  if (!retained) {
    return;
  }
  CHECK(ledger.snapshot().occupied_slots == 0 &&
        ledger.snapshot().resident == 20);
  auto first_reservation = ledger.try_reserve(MemoryEstimate{0, 0, 1, 0});
  auto second_reservation = ledger.try_reserve(MemoryEstimate{0, 0, 1, 0});
  CHECK(first_reservation.has_value() && second_reservation.has_value());
  if (!first_reservation || !second_reservation) {
    return;
  }
  const std::array<AllocationFact, 1> alias{
      AllocationFact{arena, AllocationClass::kv, 20}};
  auto first = ledger.prepare(first_reservation.value(), alias);
  auto second = ledger.prepare(second_reservation.value(), alias);
  CHECK(first.has_value() && second.has_value());
  if (!first || !second) {
    return;
  }
  CHECK(ledger.snapshot().held_slots == 2 &&
        ledger.snapshot().occupied_slots == 0);
  ChargeSet first_set = first.value().publish();
  ChargeSet second_set = second.value().publish();
  CHECK(ledger.snapshot().occupied_slots == 1);
  CHECK(ledger.snapshot().held_slots == 0);
  CHECK(ledger.snapshot().slots == 1);
  auto state = ledger.allocation(arena);
  CHECK(state.has_value());
  if (state) {
    CHECK(state->cls == AllocationClass::kv && state->slots == 1 &&
          state->refs == 3);
  }
  // Retire both aliases and the retained owner; the backing record becomes
  // retiring only after the final reference and releases its one slot.
  ledger.retire(std::move(first_set));
  ledger.retire(std::move(second_set));
  ledger.retire(std::move(retained.value()));
  CHECK(ledger.snapshot().occupied_slots == 0);
  CHECK(ledger.snapshot().retiring == 20);
  auto proof = fenced(arena);
  CHECK(proof.has_value());
  if (proof) {
    CHECK(ledger.reclaim(proof.value()).has_value());
  }
  CHECK(ledger.snapshot().resident == 0);
  CHECK(ledger.snapshot().retiring == 0);
  CHECK(ledger.snapshot().occupied_slots == 0);
  CHECK(ledger.snapshot().slots == 0);
}

void test_split_charge_sets_are_independent() {
  // One report's charge set can be split by identity so an independently
  // released allocation retires and reclaims without waiting for its sibling.
  auto created = make_ledger(100, 2, 8, 8);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  const AllocationId root = make_id(1, 5, 1, 1);
  const AllocationId scratch = make_id(1, 5, 2, 1);
  const std::array<AllocationFact, 2> facts{
      AllocationFact{root, AllocationClass::kv, 20},
      AllocationFact{scratch, AllocationClass::execution, 6}};
  auto combined = publish_facts(ledger, MemoryEstimate{20, 6, 1, 0}, facts);
  CHECK(combined.has_value());
  if (!combined) {
    return;
  }
  const std::array<AllocationId, 1> matching{scratch};
  ChargeSet scratch_set;
  CHECK(ledger.split_charge(combined.value(), scratch_set, matching));
  CHECK(combined.value().size() == 1 && scratch_set.size() == 1);
  CHECK(combined.value().entries()[0].id == root);
  CHECK(scratch_set.entries()[0].id == scratch);

  // The scratch charge retires and reclaims with its own proof while the root
  // charge stays live and resident.
  ledger.retire(std::move(scratch_set));
  CHECK(ledger.snapshot().retiring == 6);
  auto scratch_proof = fenced(scratch);
  CHECK(scratch_proof.has_value());
  if (scratch_proof) {
    CHECK(ledger.reclaim(scratch_proof.value()).has_value());
  }
  CHECK(ledger.snapshot().resident == 20);
  CHECK(ledger.snapshot().retiring == 0);
  auto root_state = ledger.allocation(root);
  CHECK(root_state.has_value());
  if (root_state) {
    CHECK(!root_state->retiring && root_state->refs == 1);
  }
  ledger.retire(std::move(combined.value()));
  CHECK(ledger.snapshot().retiring == 20);
  auto root_proof = fenced(root);
  CHECK(root_proof.has_value());
  if (root_proof) {
    CHECK(ledger.reclaim(root_proof.value()).has_value());
  }
  CHECK(ledger.snapshot().resident == 0 && ledger.snapshot().retiring == 0);
}

} // namespace

int main() {
  test_alias();
  test_shared_arena_occupancy();
  test_mapped_slices();
  test_identical_indices_on_different_devices();
  test_contradictory_sizes();
  test_generation_reuse_and_duplicate_release();
  test_dense_overlap();
  test_actual_below_approved();
  test_abort_after_partial_allocation();
  test_delayed_scratch_release_and_leases();
  test_multi_record_report_atomicity();
  test_class_change();
  test_slot_disposition();
  test_release_proof_validation();
  test_graph_cache_validation_and_disabled();
  test_graph_cache_limits_and_reuse();
  test_same_batch_slot_conflict();
  test_teardown_sweeps_retiring();
  test_prepared_alias_pins_record();
  test_overlapping_prepared_aliases_count_one_slot();
  test_split_charge_sets_are_independent();
  return edgellm::test::failures == 0 ? 0 : 1;
}

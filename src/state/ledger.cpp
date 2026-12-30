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

#include "state/ledger.hpp"

#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

#include "model/checked_arith.hpp"

namespace edgellm {
namespace {

// The whole incremental balance of one grant, checked for addition overflow.
[[nodiscard]] Result<std::uint64_t> balance_of(const MemoryEstimate &estimate) {
  auto resident_and_temp = detail::checked_add(estimate.extra_resident_bytes,
                                               estimate.extra_peak_temp_bytes,
                                               "ledger: reservation bytes");
  if (!resident_and_temp) {
    return resident_and_temp;
  }
  return detail::checked_add(resident_and_temp.value(),
                             estimate.confidence_margin,
                             "ledger: reservation margin");
}

// Overflow-safe admission predicate. Both sums are checked independently and
// every term is added with checked arithmetic; an overflowing request is
// rejected rather than saturated into an accidental acceptance.
[[nodiscard]] Result<void>
admit(const Ledger::Limits &limits, std::uint64_t resident,
      std::uint64_t pending_without_self, std::uint64_t occupied_slots,
      std::uint64_t held_without_self, const MemoryEstimate &estimate,
      std::uint64_t balance) {
  auto total = detail::checked_add(resident, pending_without_self,
                                   "ledger: charged bytes");
  if (total) {
    total = detail::checked_add(total.value(), balance, "ledger: reservation");
  }
  if (!total) {
    return fail<void>(total.error());
  }
  if (total.value() > limits.byte_limit) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "ledger: reservation exceeds byte limit"));
  }
  auto slots = detail::checked_add(occupied_slots, held_without_self,
                                   "ledger: occupied slots");
  if (slots) {
    slots = detail::checked_add(slots.value(), estimate.required_free_slots,
                                "ledger: requested slots");
  }
  if (!slots) {
    return fail<void>(slots.error());
  }
  if (slots.value() > limits.slot_limit) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "ledger: reservation exceeds slot limit"));
  }
  return ok();
}

} // namespace

Result<std::unique_ptr<Ledger>> Ledger::create(Limits limits) {
  if (limits.max_grants == 0 || limits.max_records == 0) {
    return fail<std::unique_ptr<Ledger>>(
        Error(StatusCode::invalid_argument,
              "ledger: grant and record limits must be positive"));
  }
  if (limits.generation_limit == 0) {
    return fail<std::unique_ptr<Ledger>>(
        Error(StatusCode::invalid_argument,
              "ledger: generation limit must be positive"));
  }
  if (limits.max_grants > std::numeric_limits<std::uint32_t>::max()) {
    return fail<std::unique_ptr<Ledger>>(Error(
        StatusCode::resource_exhausted, "ledger: grant table index overflow"));
  }
  // Prove every table byte size before allocating either table so a limit
  // that cannot be represented is rejected without a partial allocation.
  const auto grant_bytes = detail::checked_mul(
      limits.max_grants, sizeof(GrantSlot), "ledger: grant table");
  if (!grant_bytes) {
    return fail<std::unique_ptr<Ledger>>(grant_bytes.error());
  }
  const auto record_bytes = detail::checked_mul(
      limits.max_records, sizeof(RecordSlot), "ledger: record table");
  if (!record_bytes) {
    return fail<std::unique_ptr<Ledger>>(record_bytes.error());
  }
  if (grant_bytes.value() > std::numeric_limits<std::size_t>::max() ||
      record_bytes.value() > std::numeric_limits<std::size_t>::max()) {
    return fail<std::unique_ptr<Ledger>>(
        Error(StatusCode::resource_exhausted,
              "ledger: table exceeds addressable size"));
  }
  try {
    auto ledger = std::unique_ptr<Ledger>(new Ledger(limits));
    ledger->grants_.resize(static_cast<std::size_t>(limits.max_grants));
    ledger->records_.resize(static_cast<std::size_t>(limits.max_records));
    return ok(std::move(ledger));
  } catch (const std::bad_alloc &) {
    return fail<std::unique_ptr<Ledger>>(Error(
        StatusCode::resource_exhausted, "ledger: table allocation failed"));
  } catch (const std::length_error &) {
    return fail<std::unique_ptr<Ledger>>(
        Error(StatusCode::resource_exhausted, "ledger: table length invalid"));
  }
}

void Ledger::observe_peak() noexcept {
  const std::uint64_t current = total();
  if (current > peak_) {
    peak_ = current;
  }
}

Result<Reservation> Ledger::try_reserve(MemoryEstimate estimate) {
  const auto balance = balance_of(estimate);
  if (!balance) {
    ++rejections_;
    return fail<Reservation>(balance.error());
  }
  if (auto checked = admit(limits_, resident_, pending_, occupied_slots_,
                           held_slots_, estimate, balance.value());
      !checked) {
    ++rejections_;
    return fail<Reservation>(checked.error());
  }
  for (std::size_t index = 0; index < grants_.size(); ++index) {
    GrantSlot &slot = grants_[index];
    if (slot.live || slot.retired) {
      continue;
    }
    // Retire rather than wrap: a generation that cannot be issued must never
    // alias a stale reservation of the same record.
    if (slot.generation >= limits_.generation_limit) {
      slot.retired = true;
      continue;
    }
    slot.generation += 1;
    slot.live = true;
    slot.estimate = estimate;
    pending_ += balance.value();
    held_slots_ += estimate.required_free_slots;
    ++active_grants_;
    observe_peak();
    return ok(Reservation(this, static_cast<std::uint32_t>(index),
                          slot.generation, estimate));
  }
  ++rejections_;
  return fail<Reservation>(
      Error(StatusCode::resource_exhausted, "ledger: no free grant record"));
}

Result<void> Ledger::amend_grant(std::uint32_t index, std::uint64_t generation,
                                 MemoryEstimate estimate) {
  if (index >= grants_.size()) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "ledger: grant record range"));
  }
  GrantSlot &slot = grants_[index];
  if (!slot.live) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "ledger: grant is not live"));
  }
  if (slot.generation != generation) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "ledger: stale grant generation"));
  }
  const auto old_balance = balance_of(slot.estimate);
  if (!old_balance || pending_ < old_balance.value() ||
      held_slots_ < slot.estimate.required_free_slots) {
    return fail<void>(Error(StatusCode::internal_invariant,
                            "ledger: grant accounting drift"));
  }
  const auto new_balance = balance_of(estimate);
  if (!new_balance) {
    ++rejections_;
    return fail<void>(new_balance.error());
  }
  const std::uint64_t base_pending = pending_ - old_balance.value();
  const std::uint64_t base_held =
      held_slots_ - slot.estimate.required_free_slots;
  if (auto checked = admit(limits_, resident_, base_pending, occupied_slots_,
                           base_held, estimate, new_balance.value());
      !checked) {
    ++rejections_;
    return fail<void>(checked.error());
  }
  pending_ = base_pending + new_balance.value();
  held_slots_ = base_held + estimate.required_free_slots;
  slot.estimate = estimate;
  observe_peak();
  return ok();
}

void Ledger::settle_grant(std::uint32_t index,
                          std::uint64_t generation) noexcept {
  if (index >= grants_.size()) {
    return;
  }
  GrantSlot &slot = grants_[index];
  // A stale generation must never free a successor that reused this record.
  if (!slot.live || slot.generation != generation) {
    return;
  }
  const auto balance = balance_of(slot.estimate);
  if (!balance || pending_ < balance.value() ||
      held_slots_ < slot.estimate.required_free_slots || active_grants_ == 0) {
    return;
  }
  pending_ -= balance.value();
  held_slots_ -= slot.estimate.required_free_slots;
  slot.live = false;
  slot.estimate = MemoryEstimate{};
  --active_grants_;
}

Result<void> Ledger::seed_resident(std::uint64_t resident_bytes,
                                   std::uint64_t occupied_slots) {
  const auto new_resident = detail::checked_add(resident_, resident_bytes,
                                                "ledger: seed resident bytes");
  if (!new_resident) {
    return fail<void>(new_resident.error());
  }
  const auto new_occupied = detail::checked_add(occupied_slots_, occupied_slots,
                                                "ledger: seed occupied slots");
  if (!new_occupied) {
    return fail<void>(new_occupied.error());
  }
  const auto new_total = detail::checked_add(new_resident.value(), pending_,
                                             "ledger: seed charged bytes");
  if (!new_total) {
    return fail<void>(new_total.error());
  }
  if (new_total.value() > limits_.byte_limit ||
      new_occupied.value() > limits_.slot_limit) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "ledger: seed exceeds configured limits"));
  }
  resident_ = new_resident.value();
  occupied_slots_ = new_occupied.value();
  observe_peak();
  return ok();
}

LedgerSnapshot Ledger::snapshot() const noexcept {
  LedgerSnapshot view;
  view.resident = resident_;
  view.pending = pending_;
  view.retiring = retiring_;
  view.total = resident_ + pending_;
  view.peak = peak_;
  view.slots = occupied_slots_ + held_slots_;
  view.occupied_slots = occupied_slots_;
  view.held_slots = held_slots_;
  view.byte_limit = limits_.byte_limit;
  view.slot_limit = limits_.slot_limit;
  view.active_grants = active_grants_;
  return view;
}

Reservation::Reservation(Ledger *ledger, std::uint32_t slot,
                         std::uint64_t generation,
                         MemoryEstimate estimate) noexcept
    : ledger_(ledger), slot_(slot), generation_(generation),
      estimate_(estimate), active_(true) {}

Reservation::Reservation(Reservation &&other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)), slot_(other.slot_),
      generation_(other.generation_), estimate_(other.estimate_),
      active_(std::exchange(other.active_, false)) {}

Reservation &Reservation::operator=(Reservation &&other) noexcept {
  if (this != &other) {
    // The old grant is still owned here and has never transferred, so it is
    // settled exactly once before the new one is adopted.
    rollback();
    ledger_ = std::exchange(other.ledger_, nullptr);
    slot_ = other.slot_;
    generation_ = other.generation_;
    estimate_ = other.estimate_;
    active_ = std::exchange(other.active_, false);
  }
  return *this;
}

Reservation::~Reservation() noexcept { rollback(); }

Result<void> Reservation::amend(MemoryEstimate estimate) {
  if (!active_ || ledger_ == nullptr) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "reservation: grant is not active"));
  }
  auto amended = ledger_->amend_grant(slot_, generation_, estimate);
  if (amended) {
    estimate_ = estimate;
  }
  return amended;
}

void Reservation::rollback() noexcept {
  if (!active_) {
    return;
  }
  active_ = false;
  Ledger *ledger = std::exchange(ledger_, nullptr);
  if (ledger != nullptr) {
    ledger->settle_grant(slot_, generation_);
  }
}

} // namespace edgellm

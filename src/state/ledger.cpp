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

#include <algorithm>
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

[[nodiscard]] bool valid_class(AllocationClass cls) noexcept {
  return static_cast<std::uint8_t>(cls) <=
         static_cast<std::uint8_t>(AllocationClass::allocator_retained);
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
  // Prove every table byte size before allocating anything so a limit that
  // cannot be represented is rejected without a partial allocation.
  const auto grant_bytes = detail::checked_mul(
      limits.max_grants, sizeof(GrantSlot), "ledger: grant table");
  if (!grant_bytes) {
    return fail<std::unique_ptr<Ledger>>(grant_bytes.error());
  }
  const auto allocation_bytes =
      detail::checked_mul(limits.max_records, sizeof(AllocationRecord),
                          "ledger: allocation record table");
  if (!allocation_bytes) {
    return fail<std::unique_ptr<Ledger>>(allocation_bytes.error());
  }
  const auto publication_bytes =
      detail::checked_mul(limits.max_records, sizeof(PublicationRecord),
                          "ledger: publication record table");
  if (!publication_bytes) {
    return fail<std::unique_ptr<Ledger>>(publication_bytes.error());
  }
  const auto retirement_bytes =
      detail::checked_mul(limits.max_records, sizeof(RetirementRecord),
                          "ledger: retirement record table");
  if (!retirement_bytes) {
    return fail<std::unique_ptr<Ledger>>(retirement_bytes.error());
  }
  if (grant_bytes.value() > std::numeric_limits<std::size_t>::max() ||
      allocation_bytes.value() > std::numeric_limits<std::size_t>::max() ||
      publication_bytes.value() > std::numeric_limits<std::size_t>::max() ||
      retirement_bytes.value() > std::numeric_limits<std::size_t>::max()) {
    return fail<std::unique_ptr<Ledger>>(
        Error(StatusCode::resource_exhausted,
              "ledger: table exceeds addressable size"));
  }
  try {
    auto ledger = std::unique_ptr<Ledger>(new Ledger(limits));
    ledger->grants_.resize(static_cast<std::size_t>(limits.max_grants));
    ledger->allocations_.resize(static_cast<std::size_t>(limits.max_records));
    ledger->publications_.resize(static_cast<std::size_t>(limits.max_records));
    ledger->retirements_.resize(static_cast<std::size_t>(limits.max_records));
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

Result<LedgerReservation> Ledger::try_reserve(MemoryEstimate estimate) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto balance = balance_of(estimate);
  if (!balance) {
    ++rejections_;
    return fail<LedgerReservation>(balance.error());
  }
  if (auto checked = admit(limits_, resident_, pending_, occupied_slots_,
                           held_slots_, estimate, balance.value());
      !checked) {
    ++rejections_;
    return fail<LedgerReservation>(checked.error());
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
    return ok(LedgerReservation(this, static_cast<std::uint32_t>(index),
                                slot.generation, estimate));
  }
  ++rejections_;
  return fail<LedgerReservation>(
      Error(StatusCode::resource_exhausted, "ledger: no free grant record"));
}

Result<void> Ledger::amend_grant(std::uint32_t index, std::uint64_t generation,
                                 MemoryEstimate estimate) {
  std::lock_guard<std::mutex> lock(mutex_);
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
  std::lock_guard<std::mutex> lock(mutex_);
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

std::size_t Ledger::find_record(const AllocationId &id) const noexcept {
  for (std::size_t index = 0; index < allocations_.size(); ++index) {
    const AllocationRecord &record = allocations_[index];
    if (record.state != AllocationRecord::State::free && record.id == id) {
      return index;
    }
  }
  return kNoRecord;
}

bool Ledger::slot_conflict(const AllocationId &id) const noexcept {
  for (const AllocationRecord &record : allocations_) {
    if (record.state == AllocationRecord::State::free) {
      continue;
    }
    if (record.id.domain == id.domain && record.id.arena == id.arena &&
        record.id.index == id.index && record.id.generation != id.generation) {
      return true;
    }
  }
  return false;
}

void Ledger::transition_to_retiring(std::size_t index) noexcept {
  AllocationRecord &record = allocations_[index];
  if (record.state == AllocationRecord::State::retiring ||
      record.state == AllocationRecord::State::free) {
    return;
  }
  record.state = AllocationRecord::State::retiring;
  record.refs = 0;
  retiring_ += record.capacity_bytes;
  // Logical release returns every pool slot attached to this charge.
  if (record.slots > 0) {
    occupied_slots_ =
        occupied_slots_ >= record.slots ? occupied_slots_ - record.slots : 0;
    record.slots = 0;
  }
  record.retirement = kNoRecord;
  for (std::size_t i = 0; i < retirements_.size(); ++i) {
    if (!retirements_[i].used) {
      retirements_[i].used = true;
      retirements_[i].record = index;
      record.retirement = i;
      break;
    }
  }
}

void Ledger::retire_entries(
    std::span<const ChargeSet::Entry> entries) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  for (const ChargeSet::Entry &entry : entries) {
    const std::size_t index = find_record(entry.id);
    if (index == kNoRecord) {
      continue;
    }
    AllocationRecord &record = allocations_[index];
    if (record.state == AllocationRecord::State::free ||
        record.state == AllocationRecord::State::prepared) {
      continue;
    }
    record.refs = record.refs > entry.refs ? record.refs - entry.refs : 0;
    if (record.refs == 0 && record.state == AllocationRecord::State::live) {
      transition_to_retiring(index);
    }
  }
}

bool Ledger::split_charge(ChargeSet &charges, ChargeSet &taken,
                          std::span<const AllocationId> matching) noexcept {
  if (charges.ledger_ != this || !taken.entries_.empty() ||
      taken.ledger_ != nullptr) {
    return false;
  }
  if (matching.empty() || charges.entries_.empty()) {
    taken.ledger_ = this;
    return true;
  }
  try {
    taken.entries_.reserve(charges.entries_.size());
  } catch (...) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t kept = 0;
  for (const ChargeSet::Entry &entry : charges.entries_) {
    const bool match = std::find_if(matching.begin(), matching.end(),
                                    [&](const AllocationId &id) {
                                      return id == entry.id;
                                    }) != matching.end();
    if (match) {
      taken.entries_.push_back(entry);
    } else {
      charges.entries_[kept++] = entry;
    }
  }
  charges.entries_.resize(kept);
  taken.ledger_ = charges.ledger_;
  return true;
}

void Ledger::retire(ChargeSet &&charges) noexcept {
  if (!charges.entries_.empty()) {
    retire_entries(charges.entries_);
    charges.entries_.clear();
  }
  charges.ledger_ = nullptr;
}

Result<PreparedCharges> Ledger::prepare(LedgerReservation &reservation,
                                        std::span<const AllocationFact> facts) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!reservation.active_ || reservation.ledger_ != this) {
    return fail<PreparedCharges>(
        Error(StatusCode::invalid_argument,
              "ledger: reservation is not active for this ledger"));
  }
  const std::size_t grant_index = reservation.slot_;
  if (grant_index >= grants_.size() || !grants_[grant_index].live ||
      grants_[grant_index].generation != reservation.generation_) {
    return fail<PreparedCharges>(Error(StatusCode::invalid_argument,
                                       "ledger: reservation grant is stale"));
  }
  const MemoryEstimate estimate = reservation.estimate_;
  const auto balance = balance_of(estimate);
  if (!balance || pending_ < balance.value() ||
      held_slots_ < estimate.required_free_slots) {
    return fail<PreparedCharges>(Error(StatusCode::internal_invariant,
                                       "ledger: grant accounting drift"));
  }
  const auto approved_bytes = detail::checked_add(
      estimate.extra_resident_bytes, estimate.extra_peak_temp_bytes,
      "ledger: approved materialization");
  if (!approved_bytes) {
    return fail<PreparedCharges>(approved_bytes.error());
  }

  try {
    // Free allocation record positions are planned without being written so a
    // rejected report leaves no partial publication behind.
    std::vector<std::size_t> free_records;
    free_records.reserve(allocations_.size());
    for (std::size_t i = 0; i < allocations_.size(); ++i) {
      if (allocations_[i].state == AllocationRecord::State::free) {
        free_records.push_back(i);
      }
    }
    std::size_t next_free = 0;

    std::vector<PreparationEntry> entries;
    std::vector<ChargeSet::Entry> set_entries;
    const std::size_t reserve_hint =
        std::min(facts.size(), allocations_.size());
    entries.reserve(reserve_hint);
    set_entries.reserve(reserve_hint);

    std::uint64_t materialized = 0;
    std::uint64_t new_kv = 0;
    std::uint64_t created_kv = 0;

    for (const AllocationFact &fact : facts) {
      if (fact.id.generation == 0) {
        return fail<PreparedCharges>(
            Error(StatusCode::invalid_argument,
                  "ledger: allocation generation must be positive"));
      }
      if (!valid_class(fact.cls)) {
        return fail<PreparedCharges>(Error(StatusCode::invalid_argument,
                                           "ledger: unknown allocation class"));
      }
      bool planned = false;
      for (PreparationEntry &entry : entries) {
        if (!(entry.id == fact.id)) {
          continue;
        }
        if (entry.cls != fact.cls) {
          return fail<PreparedCharges>(
              Error(StatusCode::invalid_argument,
                    "ledger: contradictory allocation class"));
        }
        if (entry.capacity_bytes != fact.capacity_bytes) {
          return fail<PreparedCharges>(
              Error(StatusCode::invalid_argument,
                    "ledger: contradictory allocation capacity"));
        }
        if (entry.refs == std::numeric_limits<std::uint64_t>::max()) {
          return fail<PreparedCharges>(
              Error(StatusCode::resource_exhausted,
                    "ledger: reference count overflow"));
        }
        ++entry.refs;
        planned = true;
        break;
      }
      if (planned) {
        continue;
      }
      // Two facts in one report must not describe the same physical backing
      // slot under different generations: the second would publish a second
      // live charge for one allocation.
      for (const PreparationEntry &entry : entries) {
        if (entry.id.domain == fact.id.domain &&
            entry.id.arena == fact.id.arena &&
            entry.id.index == fact.id.index &&
            entry.id.generation != fact.id.generation) {
          return fail<PreparedCharges>(
              Error(StatusCode::invalid_argument,
                    "ledger: allocation generation conflict"));
        }
      }

      const std::size_t existing = find_record(fact.id);
      if (existing != kNoRecord) {
        const AllocationRecord &record = allocations_[existing];
        if (record.state != AllocationRecord::State::live) {
          return fail<PreparedCharges>(Error(StatusCode::invalid_argument,
                                             "ledger: allocation is not live"));
        }
        if (record.capacity_bytes != fact.capacity_bytes) {
          return fail<PreparedCharges>(
              Error(StatusCode::invalid_argument,
                    "ledger: contradictory allocation capacity"));
        }
        const bool transfer_slot =
            fact.cls == AllocationClass::kv && record.slots == 0;
        if (transfer_slot) {
          const auto next_kv =
              detail::checked_add(new_kv, 1, "ledger: slot transfers");
          if (!next_kv) {
            return fail<PreparedCharges>(next_kv.error());
          }
          new_kv = next_kv.value();
        }
        entries.push_back(PreparationEntry{fact.id, existing, 1,
                                           fact.capacity_bytes, fact.cls, false,
                                           transfer_slot});
        continue;
      }

      // A new backing allocation. A live record for the same slot under a
      // different generation is either stale (older) or premature reuse
      // (newer); both are rejected rather than tracked as a second charge.
      if (slot_conflict(fact.id)) {
        return fail<PreparedCharges>(
            Error(StatusCode::invalid_argument,
                  "ledger: allocation generation conflict"));
      }
      if (next_free >= free_records.size()) {
        return fail<PreparedCharges>(
            Error(StatusCode::resource_exhausted,
                  "ledger: allocation record table exhausted"));
      }
      const auto next_materialized = detail::checked_add(
          materialized, fact.capacity_bytes, "ledger: materialized bytes");
      if (!next_materialized) {
        return fail<PreparedCharges>(next_materialized.error());
      }
      materialized = next_materialized.value();
      if (fact.cls == AllocationClass::kv) {
        const auto next_kv =
            detail::checked_add(new_kv, 1, "ledger: new kv allocations");
        if (!next_kv) {
          return fail<PreparedCharges>(next_kv.error());
        }
        new_kv = next_kv.value();
        const auto next_created = detail::checked_add(
            created_kv, 1, "ledger: created kv allocations");
        if (!next_created) {
          return fail<PreparedCharges>(next_created.error());
        }
        created_kv = next_created.value();
      }
      const std::size_t record = free_records[next_free++];
      entries.push_back(PreparationEntry{
          fact.id, record, 1, fact.capacity_bytes, fact.cls, true, false});
    }

    if (materialized > approved_bytes.value()) {
      return fail<PreparedCharges>(
          Error(StatusCode::resource_exhausted,
                "ledger: materialized bytes exceed approved grant"));
    }
    // Existing live records are pinned by this report's references from
    // preparation until publication or abort: their ref count includes the
    // pending references, so a concurrent retire cannot transition them to
    // retiring and reclaim cannot free and reuse their record index.
    for (const PreparationEntry &entry : entries) {
      if (entry.created || entry.record >= allocations_.size()) {
        continue;
      }
      const AllocationRecord &record = allocations_[entry.record];
      if (record.state != AllocationRecord::State::live ||
          !(record.id == entry.id)) {
        return fail<PreparedCharges>(Error(StatusCode::invalid_argument,
                                           "ledger: allocation is not live"));
      }
      if (record.refs >
          std::numeric_limits<std::uint64_t>::max() - entry.refs) {
        return fail<PreparedCharges>(Error(StatusCode::resource_exhausted,
                                           "ledger: reference count overflow"));
      }
    }
    if (new_kv > estimate.required_free_slots) {
      return fail<PreparedCharges>(
          Error(StatusCode::resource_exhausted,
                "ledger: slot disposition exceeds granted slots"));
    }
    std::size_t publication = kNoRecord;
    for (std::size_t i = 0; i < publications_.size(); ++i) {
      if (!publications_[i].used) {
        publication = i;
        break;
      }
    }
    if (publication == kNoRecord) {
      return fail<PreparedCharges>(
          Error(StatusCode::resource_exhausted,
                "ledger: publication record table exhausted"));
    }
    set_entries.reserve(entries.size());
    for (const PreparationEntry &entry : entries) {
      set_entries.push_back(ChargeSet::Entry{entry.id, entry.refs});
    }

    // All validation passed. Apply the materialization atomically; nothing
    // below is fallible.
    for (const PreparationEntry &entry : entries) {
      AllocationRecord &record = allocations_[entry.record];
      if (entry.created) {
        record = AllocationRecord{};
        record.id = entry.id;
        record.cls = entry.cls;
        record.capacity_bytes = entry.capacity_bytes;
        record.slots = entry.cls == AllocationClass::kv ? 1 : 0;
        record.retirement = kNoRecord;
        record.state = AllocationRecord::State::prepared;
      } else {
        // Pin the existing backing record until publication or abort. The
        // references become live at publication and are released on abort.
        record.refs += entry.refs;
      }
    }
    resident_ += materialized;
    pending_ -= materialized;
    if (created_kv > 0) {
      held_slots_ -= created_kv;
      occupied_slots_ += created_kv;
    }
    grants_[grant_index].live = false;
    grants_[grant_index].estimate = MemoryEstimate{};
    --active_grants_;
    publications_[publication].used = true;
    publications_[publication].residual_pending =
        balance.value() - materialized;
    publications_[publication].residual_slots =
        estimate.required_free_slots - created_kv;
    reservation.active_ = false;
    reservation.ledger_ = nullptr;
    return ok(PreparedCharges(this, publication, std::move(entries),
                              std::move(set_entries)));
  } catch (const std::bad_alloc &) {
    return fail<PreparedCharges>(
        Error(StatusCode::resource_exhausted,
              "ledger: preparation allocation failed"));
  } catch (const std::length_error &) {
    return fail<PreparedCharges>(Error(StatusCode::resource_exhausted,
                                       "ledger: preparation length invalid"));
  }
}

void Ledger::complete_publication(
    std::size_t publication,
    std::span<const PreparationEntry> entries) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (publication >= publications_.size() || !publications_[publication].used) {
    return;
  }
  for (const PreparationEntry &entry : entries) {
    if (entry.record >= allocations_.size()) {
      continue;
    }
    AllocationRecord &record = allocations_[entry.record];
    if (entry.created) {
      record.state = AllocationRecord::State::live;
      record.refs = entry.refs;
      record.cls = entry.cls;
    } else if (record.state == AllocationRecord::State::live &&
               record.id == entry.id) {
      // The references were pinned at preparation. Several overlapping
      // preparations may name one backing record before any publishes, so the
      // pool-slot transfer is applied here only when the record does not hold
      // a slot yet: only the transfer that actually occurs is counted.
      record.cls = entry.cls;
      if (entry.cls == AllocationClass::kv && record.slots == 0) {
        record.slots = 1;
        ++occupied_slots_;
      }
    }
  }
  PublicationRecord &pending = publications_[publication];
  pending_ = pending_ >= pending.residual_pending
                 ? pending_ - pending.residual_pending
                 : 0;
  held_slots_ = held_slots_ >= pending.residual_slots
                    ? held_slots_ - pending.residual_slots
                    : 0;
  pending = PublicationRecord{};
}

void Ledger::abort_publication(
    std::size_t publication,
    std::span<const PreparationEntry> entries) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (publication >= publications_.size() || !publications_[publication].used) {
    return;
  }
  for (const PreparationEntry &entry : entries) {
    if (entry.record >= allocations_.size()) {
      continue;
    }
    AllocationRecord &record = allocations_[entry.record];
    if (entry.created) {
      if (record.state == AllocationRecord::State::prepared) {
        transition_to_retiring(entry.record);
      }
      continue;
    }
    // Drop the references pinned at preparation. The record stays live under
    // whatever references its owners still hold; if the last owner retired
    // while the preparation was pending it now becomes retiring.
    if (record.state == AllocationRecord::State::live &&
        record.id == entry.id) {
      record.refs = record.refs > entry.refs ? record.refs - entry.refs : 0;
      if (record.refs == 0) {
        transition_to_retiring(entry.record);
      }
    }
  }
  PublicationRecord &pending = publications_[publication];
  pending_ = pending_ >= pending.residual_pending
                 ? pending_ - pending.residual_pending
                 : 0;
  held_slots_ = held_slots_ >= pending.residual_slots
                    ? held_slots_ - pending.residual_slots
                    : 0;
  pending = PublicationRecord{};
}

Result<void> Ledger::reclaim(ReleaseProof proof) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::size_t index = find_record(proof.id());
  if (index == kNoRecord) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "ledger: unknown allocation identity"));
  }
  AllocationRecord &record = allocations_[index];
  if (record.state != AllocationRecord::State::retiring) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "ledger: allocation is not logically released"));
  }
  if (record.refs != 0 || record.leases != 0) {
    return fail<void>(
        Error(StatusCode::resource_exhausted,
              "ledger: allocation is still referenced or leased"));
  }
  if (resident_ < record.capacity_bytes || retiring_ < record.capacity_bytes) {
    return fail<void>(Error(StatusCode::internal_invariant,
                            "ledger: allocation charge drift"));
  }
  resident_ -= record.capacity_bytes;
  retiring_ -= record.capacity_bytes;
  if (record.retirement < retirements_.size()) {
    retirements_[record.retirement] = RetirementRecord{};
  }
  record = AllocationRecord{};
  return ok();
}

std::uint64_t Ledger::reclaim_retiring_on_teardown() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  std::uint64_t reclaimed = 0;
  for (AllocationRecord &record : allocations_) {
    if (record.state != AllocationRecord::State::retiring || record.refs != 0 ||
        record.leases != 0) {
      continue;
    }
    if (resident_ < record.capacity_bytes ||
        retiring_ < record.capacity_bytes) {
      continue;
    }
    resident_ -= record.capacity_bytes;
    retiring_ -= record.capacity_bytes;
    if (record.retirement < retirements_.size()) {
      retirements_[record.retirement] = RetirementRecord{};
    }
    record = AllocationRecord{};
    ++reclaimed;
  }
  return reclaimed;
}

Result<void> Ledger::add_lease(const AllocationId &id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::size_t index = find_record(id);
  if (index == kNoRecord) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "ledger: unknown allocation identity"));
  }
  AllocationRecord &record = allocations_[index];
  if (record.state == AllocationRecord::State::prepared) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "ledger: allocation not published"));
  }
  if (record.leases == std::numeric_limits<std::uint64_t>::max()) {
    return fail<void>(
        Error(StatusCode::resource_exhausted, "ledger: lease count overflow"));
  }
  ++record.leases;
  return ok();
}

Result<void> Ledger::drop_lease(const AllocationId &id) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::size_t index = find_record(id);
  if (index == kNoRecord) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "ledger: unknown allocation identity"));
  }
  AllocationRecord &record = allocations_[index];
  if (record.leases == 0) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "ledger: allocation has no lease"));
  }
  --record.leases;
  return ok();
}

std::optional<AllocationState>
Ledger::allocation(const AllocationId &id) const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::size_t index = find_record(id);
  if (index == kNoRecord) {
    return std::nullopt;
  }
  const AllocationRecord &record = allocations_[index];
  AllocationState state;
  state.id = record.id;
  state.cls = record.cls;
  state.capacity_bytes = record.capacity_bytes;
  state.refs = record.refs;
  state.leases = record.leases;
  state.slots = record.slots;
  state.prepared = record.state == AllocationRecord::State::prepared;
  state.retiring = record.state == AllocationRecord::State::retiring;
  return state;
}

LedgerSnapshot Ledger::snapshot() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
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
  for (const AllocationRecord &record : allocations_) {
    if (record.state == AllocationRecord::State::free) {
      continue;
    }
    const auto index = static_cast<std::size_t>(record.cls);
    if (index < view.class_resident_bytes.size()) {
      view.class_resident_bytes[index] += record.capacity_bytes;
    }
  }
  for (const GrantSlot &slot : grants_) {
    if (!slot.live) {
      continue;
    }
    view.pending_resident_bytes += slot.estimate.extra_resident_bytes;
    view.pending_scratch_bytes += slot.estimate.extra_peak_temp_bytes;
    view.pending_margin_bytes += slot.estimate.confidence_margin;
  }
  return view;
}

LedgerReservation::LedgerReservation(Ledger *ledger, std::uint32_t slot,
                                     std::uint64_t generation,
                                     MemoryEstimate estimate) noexcept
    : ledger_(ledger), slot_(slot), generation_(generation),
      estimate_(estimate), active_(true) {}

LedgerReservation::LedgerReservation(LedgerReservation &&other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)), slot_(other.slot_),
      generation_(other.generation_), estimate_(other.estimate_),
      active_(std::exchange(other.active_, false)) {}

LedgerReservation &
LedgerReservation::operator=(LedgerReservation &&other) noexcept {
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

LedgerReservation::~LedgerReservation() noexcept { rollback(); }

Result<void> LedgerReservation::amend(MemoryEstimate estimate) {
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

void LedgerReservation::rollback() noexcept {
  if (!active_) {
    return;
  }
  active_ = false;
  Ledger *ledger = std::exchange(ledger_, nullptr);
  if (ledger != nullptr) {
    ledger->settle_grant(slot_, generation_);
  }
}

PreparedCharges::PreparedCharges(
    Ledger *ledger, std::size_t publication,
    std::vector<PreparationEntry> entries,
    std::vector<ChargeSet::Entry> set_entries) noexcept
    : ledger_(ledger), publication_(publication), entries_(std::move(entries)),
      set_entries_(std::move(set_entries)) {}

PreparedCharges::PreparedCharges(PreparedCharges &&other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)),
      publication_(other.publication_), entries_(std::move(other.entries_)),
      set_entries_(std::move(other.set_entries_)) {
  other.entries_.clear();
  other.set_entries_.clear();
}

PreparedCharges &PreparedCharges::operator=(PreparedCharges &&other) noexcept {
  if (this != &other) {
    abort();
    ledger_ = std::exchange(other.ledger_, nullptr);
    publication_ = other.publication_;
    entries_ = std::move(other.entries_);
    set_entries_ = std::move(other.set_entries_);
    other.entries_.clear();
    other.set_entries_.clear();
  }
  return *this;
}

PreparedCharges::~PreparedCharges() noexcept { abort(); }

void PreparedCharges::abort() noexcept {
  Ledger *ledger = std::exchange(ledger_, nullptr);
  if (ledger == nullptr) {
    return;
  }
  ledger->abort_publication(publication_, entries_);
  entries_.clear();
  set_entries_.clear();
}

ChargeSet PreparedCharges::publish() noexcept {
  ChargeSet published;
  Ledger *ledger = std::exchange(ledger_, nullptr);
  if (ledger == nullptr) {
    return published;
  }
  ledger->complete_publication(publication_, entries_);
  published.ledger_ = ledger;
  published.entries_ = std::move(set_entries_);
  entries_.clear();
  set_entries_.clear();
  return published;
}

ChargeSet::ChargeSet(ChargeSet &&other) noexcept
    : ledger_(std::exchange(other.ledger_, nullptr)),
      entries_(std::move(other.entries_)) {
  other.entries_.clear();
}

ChargeSet &ChargeSet::operator=(ChargeSet &&other) noexcept {
  if (this != &other) {
    if (ledger_ != nullptr && !entries_.empty()) {
      Ledger *ledger = std::exchange(ledger_, nullptr);
      ledger->retire_entries(entries_);
    }
    entries_.clear();
    ledger_ = std::exchange(other.ledger_, nullptr);
    entries_ = std::move(other.entries_);
    other.entries_.clear();
  }
  return *this;
}

ChargeSet::~ChargeSet() noexcept {
  if (ledger_ != nullptr && !entries_.empty()) {
    ledger_->retire_entries(entries_);
  }
  entries_.clear();
}

} // namespace edgellm

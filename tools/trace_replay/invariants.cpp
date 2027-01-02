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

// Independent lifecycle invariant checker.
//
// Every obligation is derived from observed operations only:
//  - a request lifetime starts at admission and owes exactly one terminal;
//  - a reservation grant holds pending bytes and logical slots until settled
//    once (or rolled back on a proven no-work rejection);
//  - an accepted submit acquires a lease on its device allocation; only a
//    matching fence may release that lease;
//  - a terminal publication, a pending poll, a timeout or a plain drain proves
//    nothing and releases nothing;
//  - a charge becomes retiring only when explicitly discarded, and a reclaim
//    needs zero leases, a discarded charge, a matching proof identity, one
//    completion proof (matching fence or proven no-work) and one physical
//    proof (matching release or verified context destruction);
//  - a refused close retains the charge and prevents reuse until the backend
//    acknowledges the physical close;
//  - at full drain no request, grant, lease, charge or handle survives.
// The first violation is sticky.

#include "trace_replay/invariants.hpp"

#include <algorithm>
#include <limits>
#include <string_view>
#include <vector>

namespace edgellm::replay {
namespace {

[[nodiscard]] constexpr bool would_overflow(std::uint64_t left,
                                            std::uint64_t right) noexcept {
  return right > std::numeric_limits<std::uint64_t>::max() - left;
}

[[nodiscard]] constexpr std::uint64_t subtract(std::uint64_t left,
                                               std::uint64_t right) noexcept {
  return left >= right ? left - right : 0;
}

} // namespace

std::string_view code_name(Code code) noexcept {
  switch (code) {
  case Code::non_monotonic_sequence:
    return "non_monotonic_sequence";
  case Code::unknown_request:
    return "unknown_request";
  case Code::unknown_command:
    return "unknown_command";
  case Code::unknown_allocation:
    return "unknown_allocation";
  case Code::unknown_grant:
    return "unknown_grant";
  case Code::invalid_transition:
    return "invalid_transition";
  case Code::arithmetic_overflow:
    return "arithmetic_overflow";
  case Code::cap_exceeded:
    return "cap_exceeded";
  case Code::slot_exhausted:
    return "slot_exhausted";
  case Code::duplicate_grant_settlement:
    return "duplicate_grant_settlement";
  case Code::unsettled_grant:
    return "unsettled_grant";
  case Code::reclaim_while_leased:
    return "reclaim_while_leased";
  case Code::release_while_leased:
    return "release_while_leased";
  case Code::reclaim_without_proof:
    return "reclaim_without_proof";
  case Code::reclaim_live_charge:
    return "reclaim_live_charge";
  case Code::wrong_proof_identity:
    return "wrong_proof_identity";
  case Code::duplicate_free:
    return "duplicate_free";
  case Code::charge_dropped_on_refused_close:
    return "charge_dropped_on_refused_close";
  case Code::lease_underflow:
    return "lease_underflow";
  case Code::fence_missing:
    return "fence_missing";
  case Code::duplicate_emitted_position:
    return "duplicate_emitted_position";
  case Code::emission_after_terminal:
    return "emission_after_terminal";
  case Code::cursor_gap:
    return "cursor_gap";
  case Code::cursor_regression:
    return "cursor_regression";
  case Code::duplicate_terminal:
    return "duplicate_terminal";
  case Code::missing_terminal:
    return "missing_terminal";
  case Code::surviving_handle:
    return "surviving_handle";
  case Code::slot_reuse_while_live:
    return "slot_reuse_while_live";
  case Code::stale_generation:
    return "stale_generation";
  case Code::outstanding_lease:
    return "outstanding_lease";
  }
  return "unknown";
}

std::optional<Violation> Checker::fail(Code code, const Transition &transition,
                                       std::uint64_t allocation) {
  Violation violation;
  violation.code = code;
  violation.seq = transition.seq;
  violation.request = transition.request;
  violation.command = transition.command;
  violation.allocation = allocation != 0 ? allocation : transition.allocation;
  failure_ = violation;
  return failure_;
}

Checker::RequestState *Checker::find_request(std::uint64_t ordinal) {
  const auto found = requests_.find(ordinal);
  return found == requests_.end() ? nullptr : &found->second;
}

std::optional<Violation>
Checker::require_request_identity(const Transition &transition,
                                  RequestState *&out) {
  out = find_request(transition.request);
  if (out == nullptr) {
    return fail(Code::unknown_request, transition);
  }
  if (transition.slot != out->slot ||
      transition.generation != out->generation) {
    return fail(Code::wrong_proof_identity, transition);
  }
  return std::nullopt;
}

Checker::CommandState *Checker::find_command(std::uint64_t request,
                                             std::uint64_t command) {
  const auto found = commands_.find({request, command});
  return found == commands_.end() ? nullptr : &found->second;
}

Checker::AllocationState *Checker::find_allocation(std::uint64_t id) {
  const auto found = allocations_.find(id);
  return found == allocations_.end() ? nullptr : &found->second;
}

Checker::GrantState *Checker::find_open_grant(RequestState &request,
                                              std::uint64_t epoch) {
  for (const std::uint64_t id : request.grants) {
    GrantState &grant = grants_[id];
    if (grant.settled || grant.rolled_back) {
      continue;
    }
    if (epoch != 0 && grant.epoch != epoch) {
      continue;
    }
    return &grant;
  }
  return nullptr;
}

std::optional<Code>
Checker::validate_cursor(const RequestState &request,
                         const CursorState &after) const noexcept {
  const CursorState &before = request.cursor;
  // Rebuilding lost device state rewinds committed_kv and replays retained
  // history; the output frontier (history length and emitted count) never
  // regresses, and committed KV never exceeds known history.
  if (after.prompt_len != before.prompt_len ||
      after.history_len < before.history_len ||
      after.emitted < before.emitted) {
    return Code::cursor_regression;
  }
  if (after.history_len < after.prompt_len ||
      after.committed_kv > after.history_len ||
      after.emitted > after.history_len) {
    return Code::cursor_gap;
  }
  return std::nullopt;
}

void Checker::free_allocation(AllocationState &allocation) noexcept {
  if (allocation.resident) {
    if (allocation.retiring) {
      retiring_ = subtract(retiring_, allocation.capacity);
    } else {
      resident_ = subtract(resident_, allocation.capacity);
    }
  }
  allocation.resident = false;
  allocation.retiring = false;
  allocation.freed = true;
  physical_live_ = subtract(physical_live_, allocation.capacity);
}

std::optional<Violation> Checker::observe(const Transition &transition) {
  if (failure_) {
    return failure_;
  }
  if (transition.seq != expected_seq_) {
    return fail(Code::non_monotonic_sequence, transition);
  }
  ++expected_seq_;
  ++rows_;
  const Transition &t = transition;

  switch (t.kind) {
  case TransitionKind::admit: {
    if (t.request == 0 || requests_.count(t.request) != 0 ||
        t.generation == 0) {
      return fail(Code::invalid_transition, t);
    }
    const auto owner = slot_owner_.find(t.slot);
    if (owner != slot_owner_.end()) {
      const RequestState &previous = requests_[owner->second];
      if (!previous.terminal) {
        return fail(Code::slot_reuse_while_live, t);
      }
      for (const std::uint64_t id : previous.grants) {
        const GrantState &grant = grants_[id];
        if (!grant.settled && !grant.rolled_back) {
          return fail(Code::slot_reuse_while_live, t);
        }
      }
      for (const auto &[id, allocation] : allocations_) {
        if (allocation.request == previous.ordinal && !allocation.freed) {
          return fail(Code::slot_reuse_while_live, t, id);
        }
      }
      if (t.generation <= previous.generation) {
        return fail(Code::stale_generation, t);
      }
    }
    const CursorState initial = t.cursor_after;
    if (initial.history_len < initial.prompt_len ||
        initial.committed_kv > initial.history_len || initial.emitted != 0) {
      return fail(Code::invalid_transition, t);
    }
    RequestState state;
    state.ordinal = t.request;
    state.slot = t.slot;
    state.generation = t.generation;
    state.cursor = initial;
    requests_.emplace(t.request, std::move(state));
    slot_owner_[t.slot] = t.request;
    slot_generation_[t.slot] = t.generation;
    break;
  }
  case TransitionKind::reserve: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (request->terminal) {
      return fail(Code::invalid_transition, t);
    }
    if (would_overflow(resident_, pending_)) {
      return fail(Code::arithmetic_overflow, t);
    }
    const std::uint64_t total = resident_ + pending_;
    if (would_overflow(total, t.bytes) || would_overflow(slots_, t.slots)) {
      return fail(Code::arithmetic_overflow, t);
    }
    if (total + t.bytes > limits_.cap_bytes) {
      return fail(Code::cap_exceeded, t);
    }
    if (slots_ + t.slots > limits_.slot_limit) {
      return fail(Code::slot_exhausted, t);
    }
    pending_ += t.bytes;
    slots_ += t.slots;
    GrantState grant;
    grant.id = next_grant_++;
    grant.request = t.request;
    grant.epoch = t.epoch;
    grant.bytes = t.bytes;
    grant.slots = t.slots;
    grant.pending = t.bytes;
    request->grants.push_back(grant.id);
    grants_.emplace(grant.id, grant);
    break;
  }
  case TransitionKind::submit_accepted: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (request->terminal || t.epoch == 0 || t.command == 0 ||
        t.allocation == 0 || t.device == 0) {
      return fail(Code::invalid_transition, t);
    }
    known_devices_.insert(t.device);
    if (commands_.count({t.request, t.command}) != 0) {
      return fail(Code::invalid_transition, t);
    }
    GrantState *grant = nullptr;
    for (const std::uint64_t id : request->grants) {
      GrantState &candidate = grants_[id];
      if (!candidate.settled && !candidate.rolled_back &&
          candidate.allocation == 0 && candidate.pending > 0) {
        grant = &candidate;
        break;
      }
    }
    if (grant == nullptr) {
      return fail(Code::unknown_grant, t);
    }
    const auto existing = allocations_.find(t.allocation);
    if (existing != allocations_.end()) {
      if (!existing->second.freed) {
        return fail(Code::slot_reuse_while_live, t, t.allocation);
      }
      if (t.allocation_generation == 0 ||
          t.allocation_generation <= existing->second.generation) {
        return fail(Code::stale_generation, t, t.allocation);
      }
      allocations_.erase(existing);
    }
    const std::uint64_t capacity = grant->pending;
    pending_ -= capacity;
    resident_ += capacity;
    grant->pending = 0;
    grant->allocation = t.allocation;
    AllocationState allocation;
    allocation.id = t.allocation;
    allocation.generation =
        t.allocation_generation != 0 ? t.allocation_generation : 1;
    allocation.device = t.device;
    allocation.request = t.request;
    allocation.capacity = capacity;
    allocation.leases = 1;
    allocation.resident = true;
    allocations_.emplace(t.allocation, allocation);
    physical_live_ += capacity;
    if (physical_live_ > physical_peak_) {
      physical_peak_ = physical_live_;
    }
    leases_ += 1;
    CommandState command;
    command.request = t.request;
    command.epoch = t.epoch;
    command.serial = t.command;
    command.allocation = t.allocation;
    command.allocation_generation = t.allocation_generation;
    command.device = t.device;
    command.claimed = true;
    command.bound = true;
    command.accepted = true;
    commands_.emplace(std::make_pair(t.request, t.command), command);
    request->commands += 1;
    break;
  }
  case TransitionKind::cancel:
  case TransitionKind::deadline:
  case TransitionKind::preempt: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (request->terminal) {
      return fail(Code::invalid_transition, t);
    }
    break;
  }
  case TransitionKind::progress: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (t.cursor_after.emitted != request->cursor.emitted) {
      return fail(Code::invalid_transition, t);
    }
    if (const auto code = validate_cursor(*request, t.cursor_after)) {
      return fail(*code, t);
    }
    request->cursor = t.cursor_after;
    break;
  }
  case TransitionKind::emit: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (request->terminal) {
      return fail(Code::emission_after_terminal, t);
    }
    if (request->positions.count(t.position) != 0) {
      return fail(Code::duplicate_emitted_position, t);
    }
    const std::uint64_t expected =
        request->cursor.prompt_len + request->emitted;
    if (t.position != expected) {
      return fail(Code::cursor_gap, t);
    }
    if (const auto code = validate_cursor(*request, t.cursor_after)) {
      return fail(*code, t);
    }
    if (t.cursor_after.emitted != request->cursor.emitted + 1) {
      return fail(Code::cursor_gap, t);
    }
    request->cursor = t.cursor_after;
    request->emitted += 1;
    request->positions.insert(t.position);
    emissions_ += 1;
    break;
  }
  case TransitionKind::publish_terminal: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (request->terminal) {
      return fail(Code::duplicate_terminal, t);
    }
    request->terminal = true;
    request->terminal_epoch = t.epoch;
    terminals_ += 1;
    break;
  }
  case TransitionKind::deliver: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    (void)request;
    break;
  }
  case TransitionKind::fence: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if (t.command == 0) {
      return fail(Code::wrong_proof_identity, t);
    }
    CommandState *command = find_command(t.request, t.command);
    if (command == nullptr || command->epoch != t.epoch) {
      return fail(Code::wrong_proof_identity, t);
    }
    if ((t.proof & proof_fenced) == 0) {
      return fail(Code::wrong_proof_identity, t);
    }
    if (command->fenced || command->resolved) {
      return fail(Code::invalid_transition, t);
    }
    if (!command->claimed || !command->accepted || !command->bound) {
      return fail(Code::wrong_proof_identity, t);
    }
    AllocationState *allocation = find_allocation(command->allocation);
    if (allocation == nullptr) {
      return fail(Code::unknown_allocation, t, command->allocation);
    }
    if (allocation->freed) {
      return fail(Code::duplicate_free, t, command->allocation);
    }
    // Validate the complete proof identity: the allocation bound to this
    // command, its generation and device, and the proof's own identity fields.
    if (t.allocation != command->allocation ||
        t.allocation_generation != command->allocation_generation ||
        t.device != command->device || command->device != allocation->device ||
        t.proof_allocation != allocation->id ||
        t.proof_generation != allocation->generation ||
        t.proof_device != allocation->device) {
      return fail(Code::wrong_proof_identity, t, command->allocation);
    }
    if (allocation->leases == 0) {
      return fail(Code::lease_underflow, t, command->allocation);
    }
    allocation->leases -= 1;
    leases_ -= 1;
    command->fenced = true;
    break;
  }
  case TransitionKind::submit_proof: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    (void)request;
    CommandState *command = find_command(t.request, t.command);
    if (command == nullptr || command->epoch != t.epoch || command->resolved ||
        command->fenced) {
      return fail(Code::wrong_proof_identity, t);
    }
    if (!command->claimed) {
      return fail(Code::wrong_proof_identity, t);
    }
    if (command->accepted) {
      return fail(Code::invalid_transition, t);
    }
    if (t.status != StatusCode::ok) {
      return fail(Code::invalid_transition, t);
    }
    command->accepted = true;
    break;
  }
  case TransitionKind::complete: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    (void)request;
    CommandState *command = find_command(t.request, t.command);
    if (command == nullptr) {
      return fail(Code::unknown_command, t);
    }
    if (command->epoch != t.epoch) {
      return fail(Code::wrong_proof_identity, t);
    }
    if (!command->fenced) {
      return fail(Code::fence_missing, t);
    }
    if (command->completed) {
      return fail(Code::invalid_transition, t);
    }
    command->completed = true;
    break;
  }
  case TransitionKind::discard: {
    AllocationState *allocation = find_allocation(t.allocation);
    if (allocation == nullptr) {
      return fail(Code::unknown_allocation, t, t.allocation);
    }
    if (t.request != 0) {
      RequestState *request = nullptr;
      if (auto violation = require_request_identity(t, request)) {
        return violation;
      }
      if (allocation->request != 0 && allocation->request != t.request) {
        return fail(Code::wrong_proof_identity, t, t.allocation);
      }
    }
    if (allocation->freed) {
      return fail(Code::duplicate_free, t, t.allocation);
    }
    if (allocation->close_refused) {
      return fail(Code::charge_dropped_on_refused_close, t, t.allocation);
    }
    if (allocation->retiring || !allocation->resident) {
      return fail(Code::invalid_transition, t, t.allocation);
    }
    resident_ = subtract(resident_, allocation->capacity);
    retiring_ += allocation->capacity;
    allocation->retiring = true;
    break;
  }
  case TransitionKind::refused_close: {
    AllocationState *allocation = find_allocation(t.allocation);
    if (allocation == nullptr) {
      return fail(Code::unknown_allocation, t, t.allocation);
    }
    if (allocation->freed) {
      return fail(Code::duplicate_free, t, t.allocation);
    }
    if (t.device != 0 && allocation->device != t.device) {
      return fail(Code::wrong_proof_identity, t, t.allocation);
    }
    allocation->close_refused = true;
    break;
  }
  case TransitionKind::physical_close: {
    AllocationState *allocation = find_allocation(t.allocation);
    if (allocation == nullptr) {
      return fail(Code::unknown_allocation, t, t.allocation);
    }
    if (t.device != 0 && allocation->device != t.device) {
      return fail(Code::wrong_proof_identity, t, t.allocation);
    }
    if (t.request != 0) {
      RequestState *request = nullptr;
      if (auto violation = require_request_identity(t, request)) {
        return violation;
      }
      if (allocation->request != 0 && allocation->request != t.request) {
        return fail(Code::wrong_proof_identity, t, t.allocation);
      }
    }
    if (allocation->freed) {
      if (allocation->teardown_freed) {
        // A late child close acknowledgement after verified context
        // destruction is redundant, not a duplicate free.
        break;
      }
      return fail(Code::duplicate_free, t, t.allocation);
    }
    if (allocation->leases > 0) {
      return fail(Code::release_while_leased, t, t.allocation);
    }
    if (t.status != StatusCode::ok) {
      allocation->close_refused = true;
      break;
    }
    allocation->close_refused = false;
    free_allocation(*allocation);
    break;
  }
  case TransitionKind::reclaim: {
    AllocationState *allocation = find_allocation(t.allocation);
    if (allocation == nullptr) {
      return fail(Code::unknown_allocation, t, t.allocation);
    }
    if (t.request != 0) {
      RequestState *request = nullptr;
      if (auto violation = require_request_identity(t, request)) {
        return violation;
      }
      if (allocation->request != 0 && allocation->request != t.request) {
        return fail(Code::wrong_proof_identity, t, t.allocation);
      }
    }
    if (t.device != 0 && allocation->device != t.device) {
      return fail(Code::wrong_proof_identity, t, t.allocation);
    }
    if (allocation->freed) {
      return fail(Code::duplicate_free, t, t.allocation);
    }
    if (allocation->leases > 0) {
      return fail(Code::reclaim_while_leased, t, t.allocation);
    }
    if (allocation->close_refused) {
      return fail(Code::charge_dropped_on_refused_close, t, t.allocation);
    }
    if (t.proof_allocation != allocation->id ||
        t.proof_generation != allocation->generation ||
        t.proof_device != allocation->device) {
      return fail(Code::wrong_proof_identity, t, t.allocation);
    }
    const std::uint32_t completion =
        t.proof & (proof_fenced | proof_proven_no_work);
    const std::uint32_t physical =
        t.proof & (proof_physical_release | proof_context_destroyed);
    if (completion == 0 || physical == 0) {
      return fail(Code::reclaim_without_proof, t, t.allocation);
    }
    if (!allocation->retiring) {
      return fail(Code::reclaim_live_charge, t, t.allocation);
    }
    free_allocation(*allocation);
    break;
  }
  case TransitionKind::rollback_no_work: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    if ((t.proof & proof_proven_no_work) == 0) {
      return fail(Code::reclaim_without_proof, t);
    }
    if (t.command != 0) {
      CommandState *command = find_command(t.request, t.command);
      if (command == nullptr || command->epoch != t.epoch ||
          !command->claimed) {
        return fail(Code::wrong_proof_identity, t);
      }
      // A proven no-work rollback is only valid before any transfer. An
      // accepted command proves a write transferred, so it cannot release its
      // lease through rollback.
      if (command->accepted || command->bound || command->fenced ||
          command->resolved) {
        return fail(Code::invalid_transition, t);
      }
      if (leases_ == 0) {
        return fail(Code::lease_underflow, t);
      }
      command->resolved = true;
      leases_ -= 1;
      break;
    }
    GrantState *grant = find_open_grant(*request, t.epoch);
    if (grant == nullptr) {
      bool matched = false;
      for (const std::uint64_t id : request->grants) {
        const GrantState &candidate = grants_[id];
        if (t.epoch == 0 || candidate.epoch == t.epoch) {
          matched = true;
        }
      }
      return fail(
          matched ? Code::duplicate_grant_settlement : Code::unknown_grant, t);
    }
    if (grant->allocation != 0) {
      return fail(Code::invalid_transition, t, grant->allocation);
    }
    pending_ -= grant->pending;
    grant->pending = 0;
    slots_ -= grant->slots;
    grant->settled = true;
    grant->rolled_back = true;
    break;
  }
  case TransitionKind::teardown_destroyed: {
    if ((t.proof & proof_context_destroyed) == 0) {
      return fail(Code::reclaim_without_proof, t);
    }
    if (t.proof_device == 0) {
      return fail(Code::wrong_proof_identity, t);
    }
    if (known_devices_.count(t.proof_device) == 0) {
      return fail(Code::wrong_proof_identity, t);
    }
    for (auto &[key, command] : commands_) {
      (void)key;
      if (command.fenced || command.resolved) {
        continue;
      }
      std::uint64_t device = command.device;
      if (command.bound) {
        AllocationState *allocation = find_allocation(command.allocation);
        if (allocation == nullptr) {
          return fail(Code::unknown_allocation, t, command.allocation);
        }
        if (allocation->freed) {
          return fail(Code::duplicate_free, t, command.allocation);
        }
        device = allocation->device;
      }
      if (device == 0) {
        // Unbound with no observed device identity: do not release it under
        // another device's proof.
        continue;
      }
      if (device != t.proof_device) {
        return fail(Code::wrong_proof_identity, t);
      }
      command.resolved = true;
      if (command.bound) {
        AllocationState *allocation = find_allocation(command.allocation);
        if (allocation != nullptr && allocation->leases > 0) {
          allocation->leases -= 1;
        }
      }
      if (leases_ > 0) {
        leases_ -= 1;
      }
    }
    for (auto &[id, allocation] : allocations_) {
      (void)id;
      if (allocation.freed || allocation.device != t.proof_device) {
        continue;
      }
      if (allocation.leases > 0) {
        return fail(Code::reclaim_while_leased, t, id);
      }
      free_allocation(allocation);
      allocation.teardown_freed = true;
    }
    break;
  }
  case TransitionKind::release_lease: {
    AllocationState *allocation = find_allocation(t.allocation);
    if (allocation == nullptr) {
      return fail(Code::unknown_allocation, t, t.allocation);
    }
    if (allocation->freed) {
      return fail(Code::duplicate_free, t, t.allocation);
    }
    if (allocation->leases == 0) {
      return fail(Code::lease_underflow, t, t.allocation);
    }
    allocation->leases -= 1;
    leases_ -= 1;
    break;
  }
  case TransitionKind::settle_grant: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    GrantState *grant = find_open_grant(*request, t.epoch);
    if (grant == nullptr) {
      bool matched = false;
      for (const std::uint64_t id : request->grants) {
        const GrantState &candidate = grants_[id];
        if (t.epoch == 0 || candidate.epoch == t.epoch) {
          matched = true;
        }
      }
      return fail(
          matched ? Code::duplicate_grant_settlement : Code::unknown_grant, t);
    }
    if (grant->allocation != 0) {
      AllocationState *allocation = find_allocation(grant->allocation);
      if (allocation != nullptr && allocation->close_refused) {
        return fail(Code::charge_dropped_on_refused_close, t,
                    grant->allocation);
      }
    }
    pending_ -= grant->pending;
    grant->pending = 0;
    slots_ = subtract(slots_, grant->slots);
    grant->settled = true;
    break;
  }
  case TransitionKind::allocate: {
    if (t.allocation == 0 || t.device == 0) {
      return fail(Code::invalid_transition, t);
    }
    const auto existing = allocations_.find(t.allocation);
    if (existing != allocations_.end() && !existing->second.freed) {
      return fail(Code::invalid_transition, t, t.allocation);
    }
    if (would_overflow(physical_live_, t.capacity_bytes)) {
      return fail(Code::arithmetic_overflow, t, t.allocation);
    }
    CommandState *tagged_command = nullptr;
    if (t.request != 0) {
      RequestState *request = nullptr;
      if (auto violation = require_request_identity(t, request)) {
        return violation;
      }
      (void)request;
      if (t.command != 0 || t.epoch != 0) {
        tagged_command = find_command(t.request, t.command);
        if (tagged_command == nullptr || tagged_command->epoch != t.epoch) {
          return fail(Code::wrong_proof_identity, t);
        }
        if (tagged_command->fenced || tagged_command->resolved) {
          return fail(Code::invalid_transition, t);
        }
        if (tagged_command->device != 0 && tagged_command->device != t.device) {
          return fail(Code::wrong_proof_identity, t);
        }
        if (tagged_command->device == 0) {
          tagged_command->device = t.device;
        }
        if (t.allocation_class == 1 && tagged_command->accepted &&
            tagged_command->bound &&
            tagged_command->allocation != t.allocation) {
          return fail(Code::invalid_transition, t);
        }
      }
    }
    known_devices_.insert(t.device);
    AllocationState allocation;
    allocation.id = t.allocation;
    allocation.generation = t.allocation_generation;
    allocation.device = t.device;
    allocation.request = t.request;
    allocation.capacity = t.capacity_bytes;
    allocation.leases = 0;
    allocation.resident = false;
    allocation.retiring = false;
    allocation.freed = false;
    allocations_[t.allocation] = allocation;
    physical_live_ += t.capacity_bytes;
    if (physical_live_ > physical_peak_) {
      physical_peak_ = physical_live_;
    }
    // Only an accepted (transferred) command binds a transferred KV lease to
    // its allocation. A pre-acceptance allocation for a merely claimed command
    // is temporary storage released without a fence (for example, OOM cleanup).
    if (t.allocation_class == 1 && tagged_command != nullptr &&
        tagged_command->accepted && !tagged_command->bound &&
        !tagged_command->fenced) {
      tagged_command->allocation = t.allocation;
      tagged_command->allocation_generation = t.allocation_generation;
      tagged_command->device = t.device;
      tagged_command->bound = true;
      allocations_[t.allocation].leases += 1;
    }
    break;
  }
  case TransitionKind::lease_acquire: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    (void)request;
    if (t.command == 0 || t.epoch == 0) {
      return fail(Code::invalid_transition, t);
    }
    if (commands_.count({t.request, t.command}) != 0) {
      return fail(Code::invalid_transition, t);
    }
    CommandState command;
    command.request = t.request;
    command.epoch = t.epoch;
    command.serial = t.command;
    command.claimed = true;
    commands_.emplace(std::make_pair(t.request, t.command), command);
    leases_ += 1;
    break;
  }
  case TransitionKind::snapshot: {
    if (would_overflow(t.resident_balance, t.pending_balance)) {
      return fail(Code::arithmetic_overflow, t);
    }
    const std::uint64_t total = t.resident_balance + t.pending_balance;
    if (total > t.cap_bytes) {
      return fail(Code::cap_exceeded, t);
    }
    // The ledger high-water mark is bounded by the cap and must cover the
    // current admission total; within one ledger lifetime the peak never
    // decreases.
    if (t.ledger_peak > t.cap_bytes) {
      return fail(Code::cap_exceeded, t);
    }
    if (t.ledger_peak < total ||
        (has_snapshot_ && t.ledger_peak < prev_ledger_peak_)) {
      return fail(Code::invalid_transition, t);
    }
    if (t.retiring_balance > t.resident_balance) {
      return fail(Code::invalid_transition, t);
    }
    if (t.slot_balance > t.slot_limit_bytes) {
      return fail(Code::slot_exhausted, t);
    }
    std::uint64_t class_sum = 0;
    for (const std::uint64_t bytes : t.class_resident) {
      if (would_overflow(class_sum, bytes)) {
        return fail(Code::arithmetic_overflow, t);
      }
      class_sum += bytes;
    }
    if (class_sum != t.resident_balance) {
      return fail(Code::invalid_transition, t);
    }
    if (has_snapshot_) {
      const auto as_signed = [](std::uint64_t value) {
        return static_cast<std::int64_t>(value);
      };
      if (t.resident_delta !=
              as_signed(t.resident_balance) - as_signed(prev_resident_) ||
          t.pending_delta !=
              as_signed(t.pending_balance) - as_signed(prev_pending_) ||
          t.retiring_delta !=
              as_signed(t.retiring_balance) - as_signed(prev_retiring_) ||
          t.slot_delta != as_signed(t.slot_balance) - as_signed(prev_slots_) ||
          t.lease_delta !=
              as_signed(t.lease_balance) - as_signed(prev_leases_)) {
        return fail(Code::invalid_transition, t);
      }
    }
    has_snapshot_ = true;
    prev_resident_ = t.resident_balance;
    prev_pending_ = t.pending_balance;
    prev_retiring_ = t.retiring_balance;
    prev_slots_ = t.slot_balance;
    prev_leases_ = t.lease_balance;
    prev_ledger_peak_ = t.ledger_peak;
    // Reconcile the snapshot with independently tracked obligations: the
    // command leases observed at claim/fence/rollback, the peak derived from
    // observed allocations, and the physical bytes. At a quiescent point with
    // no command lease outstanding every backend allocation change has been
    // absorbed by the owner and the observed allocation coverage equals the
    // physical snapshot. With a lease outstanding the backend may already hold
    // allocations whose change report has not reached the owner yet; the
    // independent snapshot still bounds them.
    if (t.lease_balance != leases_) {
      return fail(Code::invalid_transition, t);
    }
    if (t.physical_limit != 0 && t.physical_peak > t.physical_limit) {
      return fail(Code::cap_exceeded, t);
    }
    if (t.physical_peak < t.physical_live || t.physical_peak < physical_peak_) {
      return fail(Code::invalid_transition, t);
    }
    if (t.lease_balance == 0) {
      if (t.physical_live != physical_live_ ||
          t.physical_peak != physical_peak_) {
        return fail(Code::invalid_transition, t);
      }
    } else if (t.physical_live < physical_live_) {
      return fail(Code::invalid_transition, t);
    }
    last_handles_ = t.handles;
    have_handles_ = true;
    last_active_grants_ = t.active_grants;
    last_pending_balance_ = t.pending_balance;
    last_retiring_balance_ = t.retiring_balance;
    last_slot_balance_ = t.slot_balance;
    last_lease_balance_ = t.lease_balance;
    last_physical_live_ = t.physical_live;
    break;
  }
  case TransitionKind::detach: {
    RequestState *request = nullptr;
    if (auto violation = require_request_identity(t, request)) {
      return violation;
    }
    (void)request;
    break;
  }
  case TransitionKind::stop:
  case TransitionKind::arrival_rejected:
  case TransitionKind::pressure:
  case TransitionKind::device_ready:
    break;
  }
  return std::nullopt;
}

std::optional<Violation> Checker::finish() const {
  if (failure_) {
    return failure_;
  }
  std::vector<std::uint64_t> request_keys;
  request_keys.reserve(requests_.size());
  for (const auto &[ordinal, request] : requests_) {
    (void)request;
    request_keys.push_back(ordinal);
  }
  std::sort(request_keys.begin(), request_keys.end());
  for (const std::uint64_t ordinal : request_keys) {
    const RequestState &request = requests_.at(ordinal);
    if (!request.terminal) {
      Violation violation;
      violation.code = Code::missing_terminal;
      violation.request = ordinal;
      return violation;
    }
  }
  std::vector<std::uint64_t> allocation_keys;
  allocation_keys.reserve(allocations_.size());
  for (const auto &[id, allocation] : allocations_) {
    (void)allocation;
    allocation_keys.push_back(id);
  }
  std::sort(allocation_keys.begin(), allocation_keys.end());
  for (const std::uint64_t id : allocation_keys) {
    const AllocationState &allocation = allocations_.at(id);
    if (!allocation.freed) {
      Violation violation;
      violation.code = Code::surviving_handle;
      violation.request = allocation.request;
      violation.allocation = id;
      return violation;
    }
  }
  std::vector<std::uint64_t> grant_keys;
  grant_keys.reserve(grants_.size());
  for (const auto &[id, grant] : grants_) {
    (void)grant;
    grant_keys.push_back(id);
  }
  std::sort(grant_keys.begin(), grant_keys.end());
  for (const std::uint64_t id : grant_keys) {
    const GrantState &grant = grants_.at(id);
    if (!grant.settled && !grant.rolled_back) {
      Violation violation;
      violation.code = Code::unsettled_grant;
      violation.request = grant.request;
      return violation;
    }
  }
  if (leases_ != 0) {
    Violation violation;
    violation.code = Code::outstanding_lease;
    return violation;
  }
  if (retiring_ != 0 || resident_ != 0) {
    Violation violation;
    violation.code = Code::surviving_handle;
    return violation;
  }
  if (pending_ != 0 || slots_ != 0) {
    Violation violation;
    violation.code = Code::unsettled_grant;
    return violation;
  }
  if (has_snapshot_) {
    if (last_active_grants_ != 0 || last_pending_balance_ != 0 ||
        last_slot_balance_ != 0) {
      Violation violation;
      violation.code = Code::unsettled_grant;
      return violation;
    }
    if (last_retiring_balance_ != 0 || last_physical_live_ != 0) {
      Violation violation;
      violation.code = Code::surviving_handle;
      return violation;
    }
    if (last_lease_balance_ != 0) {
      Violation violation;
      violation.code = Code::outstanding_lease;
      return violation;
    }
  }
  if (have_handles_) {
    for (const std::uint64_t count : last_handles_) {
      if (count != 0) {
        Violation violation;
        violation.code = Code::surviving_handle;
        return violation;
      }
    }
  }
  return std::nullopt;
}

} // namespace edgellm::replay

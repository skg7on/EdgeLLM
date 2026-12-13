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

#include "runtime/request_table.hpp"

#include <limits>

namespace edgellm {
namespace {

bool is_fenced(ActionKind kind) noexcept {
  switch (kind) {
  case ActionKind::Retry:
  case ActionKind::ControlCommit:
  case ActionKind::Progress:
  case ActionKind::LastStep:
  case ActionKind::Error:
  case ActionKind::Overflow:
  case ActionKind::Fence:
    return true;
  default:
    return false;
  }
}

EndReason control_reason(ActionKind kind) noexcept {
  switch (kind) {
  case ActionKind::Deadline:
    return EndReason::deadline;
  case ActionKind::Shutdown:
    return EndReason::shutdown;
  case ActionKind::Cancel:
  case ActionKind::Detach:
    return EndReason::cancelled;
  default:
    return EndReason::cancelled;
  }
}

} // namespace

bool is_terminal(Phase phase) noexcept {
  switch (phase) {
  case Phase::Finished:
  case Phase::Cancelled:
  case Phase::Failed:
    return true;
  default:
    return false;
  }
}

std::optional<Phase> next_phase(Phase from, ActionKind action) {
  using P = Phase;
  using A = ActionKind;

  const bool control = action == A::Cancel || action == A::Detach ||
                       action == A::Shutdown || action == A::Deadline;
  const bool fenced = is_fenced(action);

  // Repeated controls and late terminal notifications are harmless no-ops on a
  // terminal request; a late fenced completion on a draining request is
  // suppressed (the matching Fence already owns the release).
  if ((control || fenced) &&
      (from == P::Finished || from == P::Failed || from == P::Cancelled)) {
    return from;
  }
  if (fenced && from == P::Draining && action != A::Fence) {
    return from;
  }

  switch (action) {
  case A::Admit:
    return from == P::Queued ? std::optional{P::Runnable} : std::nullopt;
  case A::ZeroOutput:
    return from == P::Queued ? std::optional{P::Finished} : std::nullopt;
  case A::Dispatch:
    return from == P::Runnable ? std::optional{P::InFlight} : std::nullopt;
  case A::Preempt:
    return from == P::Runnable ? std::optional{P::Preempted} : std::nullopt;
  case A::Retry:
    return from == P::InFlight ? std::optional{P::Preempted} : std::nullopt;
  case A::ControlCommit:
    return from == P::InFlight ? std::optional{P::Cancelled} : std::nullopt;
  case A::Replay:
    return from == P::Preempted ? std::optional{P::Queued} : std::nullopt;
  case A::Progress:
    return from == P::InFlight ? std::optional{P::Runnable} : std::nullopt;
  case A::LastStep:
    return from == P::InFlight ? std::optional{P::Finished} : std::nullopt;
  case A::Error:
    return from == P::InFlight ? std::optional{P::Failed} : std::nullopt;
  case A::Overflow:
    return from == P::InFlight ? std::optional{P::Cancelled} : std::nullopt;
  case A::Fence:
    return from == P::Draining ? std::optional{P::Cancelled} : std::nullopt;
  case A::Quarantine:
    switch (from) {
    case P::Queued:
    case P::Runnable:
    case P::Preempted:
      return std::optional{P::Failed};
    case P::InFlight:
      return std::optional{P::Draining};
    case P::Draining:
    case P::Finished:
    case P::Failed:
    case P::Cancelled:
      return std::optional{from};
    default:
      return std::nullopt;
    }
  case A::TeardownVerified:
    // apply() picks the exact terminal phase from the recorded control
    // outcome; the pure transition table can only name the default. A repeated
    // verified teardown is an idempotent no-op.
    if (from == P::Draining) {
      return std::optional{P::Failed};
    }
    if (from == P::Finished || from == P::Failed || from == P::Cancelled) {
      return std::optional{from};
    }
    return std::nullopt;
  case A::Cancel:
  case A::Detach:
  case A::Shutdown:
  case A::Deadline:
    switch (from) {
    case P::Queued:
    case P::Runnable:
    case P::Preempted:
      return std::optional{P::Cancelled};
    case P::InFlight:
      return std::optional{P::Draining};
    case P::Draining:
      return std::optional{P::Draining};
    default:
      return std::nullopt;
    }
  }
  return std::nullopt;
}

Result<RequestTable> RequestTable::from(std::uint32_t slots) {
  if (slots == 0) {
    return fail<RequestTable>(
        Error(StatusCode::invalid_argument, "request table: zero slots"));
  }
  return ok(RequestTable(std::vector<Slot>(slots)));
}

Result<RequestKey> RequestTable::allocate(RequestId id) {
  std::lock_guard<std::mutex> lock(*mutex_);
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    Slot &slot = slots_[index];
    if (slot.retired || slot.phase != Phase::Free) {
      continue;
    }
    if (slot.generation == std::numeric_limits<std::uint32_t>::max()) {
      slot.retired = true; // never wrap to zero
      continue;
    }
    slot.generation += 1;
    slot.id = id;
    slot.phase = Phase::Queued;
    slot.client_refs = 1;
    slot.device_leases = 0;
    slot.epoch = 1;
    slot.terminal_count = 0;
    slot.control_drain = false;
    return ok(RequestKey{static_cast<std::uint32_t>(index), slot.generation});
  }
  return fail<RequestKey>(
      Error(StatusCode::resource_exhausted, "request table: no free slot"));
}

Result<Effects> RequestTable::apply(RequestKey key, Action action) {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_of(key);
  if (!index) {
    return fail<Effects>(index.error());
  }
  Slot &slot = slots_[index.value()];

  if (is_fenced(action.kind) && action.epoch != slot.epoch) {
    return fail<Effects>(
        Error(StatusCode::invalid_argument, "request: epoch mismatch"));
  }

  auto next = next_phase(slot.phase, action.kind);
  if (!next) {
    return fail<Effects>(
        Error(StatusCode::internal_invariant, "request: invalid transition"));
  }

  Phase target = *next;
  if (action.kind == ActionKind::TeardownVerified && target == Phase::Failed &&
      slot.control_drain) {
    // Preserve the first terminal reason chosen by the winning control.
    target = Phase::Cancelled;
  }
  if (target == slot.phase) {
    return ok(Effects{});
  }

  if (record_transitions_) {
    transitions_.push_back(
        TransitionRecord{slot.id, slot.phase, action.kind, target});
  }

  Effects effects;
  switch (action.kind) {
  case ActionKind::Dispatch:
    if (slot.epoch == std::numeric_limits<std::uint64_t>::max()) {
      return fail<Effects>(
          Error(StatusCode::resource_exhausted, "request: epoch exhausted"));
    }
    ++slot.epoch;
    ++slot.device_leases;
    effects = Effects{EffectKind::Dispatch, slot.epoch, EndReason::max_tokens};
    break;
  case ActionKind::Retry:
    // The invalidated command's one device lease ends here; the fresh rebuild
    // is admitted later through Replay/Admit. No publication is produced.
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    effects = Effects{};
    break;
  case ActionKind::ControlCommit:
    // One terminal outcome and one lease release from the single fenced
    // transition; the owner publishes the matching terminal event.
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    ++slot.terminal_count;
    effects = Effects{EffectKind::PublishTerminal, 0, action.terminal_reason};
    break;
  case ActionKind::Progress:
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    effects = Effects{EffectKind::PublishToken, 0, EndReason::max_tokens};
    break;
  case ActionKind::LastStep:
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    ++slot.terminal_count;
    effects = Effects{EffectKind::PublishTerminal, 0, action.terminal_reason};
    break;
  case ActionKind::Error:
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    ++slot.terminal_count;
    effects = Effects{EffectKind::PublishTerminal, 0, EndReason::failed};
    break;
  case ActionKind::Overflow:
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    ++slot.terminal_count;
    effects = Effects{EffectKind::PublishTerminal, 0, EndReason::slow_reader};
    break;
  case ActionKind::Fence:
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    effects = Effects{EffectKind::Release, 0, EndReason::max_tokens};
    break;
  case ActionKind::ZeroOutput:
    ++slot.terminal_count;
    effects = Effects{EffectKind::PublishTerminal, 0, EndReason::max_tokens};
    break;
  case ActionKind::Cancel:
  case ActionKind::Detach:
  case ActionKind::Shutdown:
  case ActionKind::Deadline:
    ++slot.terminal_count;
    if (target == Phase::Draining) {
      slot.control_drain = true;
    }
    effects =
        Effects{EffectKind::PublishTerminal, 0, control_reason(action.kind)};
    break;
  case ActionKind::Quarantine:
    // A waiting request fails now. An in-flight one enters Draining and keeps
    // its device lease; it publishes exactly one failure terminal here and a
    // later verified teardown retires it without a second outcome.
    ++slot.terminal_count;
    effects = Effects{EffectKind::PublishTerminal, 0, EndReason::failed};
    break;
  case ActionKind::TeardownVerified:
    if (slot.device_leases > 0) {
      --slot.device_leases;
    }
    effects = Effects{EffectKind::Release, 0, EndReason::max_tokens};
    break;
  default:
    effects = Effects{};
    break;
  }

  slot.phase = target;
  return ok(effects);
}

bool RequestTable::release_client(RequestKey key) noexcept {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_by_generation(key);
  if (!index) {
    return false;
  }
  Slot &slot = slots_[index.value()];
  if (slot.phase == Phase::Free) {
    return false;
  }
  if (slot.client_refs > 0) {
    --slot.client_refs;
  }
  return true;
}

Result<bool> RequestTable::try_recycle(RequestKey key) {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_by_generation(key);
  if (!index) {
    return fail<bool>(index.error());
  }
  Slot &slot = slots_[index.value()];
  if (slot.phase == Phase::Free) {
    return ok(true);
  }
  if (!is_terminal(slot.phase)) {
    return ok(false);
  }
  if (slot.client_refs != 0 || slot.device_leases != 0) {
    return ok(false);
  }
  slot.phase = Phase::Free;
  slot.id = 0;
  slot.terminal_count = 0;
  slot.control_drain = false;
  return ok(true);
}

Result<Phase> RequestTable::phase_of(RequestKey key) const {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_of(key);
  if (!index) {
    return fail<Phase>(index.error());
  }
  return ok(slots_[index.value()].phase);
}

Result<RequestId> RequestTable::id_of(RequestKey key) const {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_of(key);
  if (!index) {
    return fail<RequestId>(index.error());
  }
  return ok(slots_[index.value()].id);
}

Result<std::uint64_t> RequestTable::epoch_of(RequestKey key) const {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_of(key);
  if (!index) {
    return fail<std::uint64_t>(index.error());
  }
  return ok(slots_[index.value()].epoch);
}

Result<std::uint32_t> RequestTable::terminal_count(RequestKey key) const {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_of(key);
  if (!index) {
    return fail<std::uint32_t>(index.error());
  }
  return ok(slots_[index.value()].terminal_count);
}

void RequestTable::set_generation_for_test(std::uint32_t slot,
                                           std::uint32_t generation) {
  std::lock_guard<std::mutex> lock(*mutex_);
  if (slot < slots_.size()) {
    slots_[slot].generation = generation;
  }
}

void RequestTable::set_epoch_for_test(RequestKey key, std::uint64_t epoch) {
  std::lock_guard<std::mutex> lock(*mutex_);
  auto index = index_by_generation(key);
  if (index) {
    slots_[index.value()].epoch = epoch;
  }
}

void RequestTable::set_record_transitions_for_test(bool enabled) noexcept {
  std::lock_guard<std::mutex> lock(*mutex_);
  record_transitions_ = enabled;
  if (!enabled) {
    transitions_.clear();
  }
}

std::vector<TransitionRecord> RequestTable::take_transitions_for_test() {
  std::lock_guard<std::mutex> lock(*mutex_);
  std::vector<TransitionRecord> records = std::move(transitions_);
  transitions_.clear();
  return records;
}

std::uint32_t RequestTable::live_slots() const noexcept {
  std::lock_guard<std::mutex> lock(*mutex_);
  std::uint32_t count = 0;
  for (const Slot &slot : slots_) {
    if (slot.phase != Phase::Free) {
      ++count;
    }
  }
  return count;
}

std::uint32_t RequestTable::outstanding_leases() const noexcept {
  std::lock_guard<std::mutex> lock(*mutex_);
  std::uint32_t count = 0;
  for (const Slot &slot : slots_) {
    if (slot.phase == Phase::InFlight || slot.phase == Phase::Draining) {
      ++count;
    }
  }
  return count;
}

std::uint32_t RequestTable::outstanding_clients() const noexcept {
  std::lock_guard<std::mutex> lock(*mutex_);
  std::uint32_t count = 0;
  for (const Slot &slot : slots_) {
    if (slot.client_refs > 0) {
      ++count;
    }
  }
  return count;
}

Result<std::size_t> RequestTable::index_of(RequestKey key) const {
  if (key.slot >= slots_.size()) {
    return fail<std::size_t>(
        Error(StatusCode::invalid_argument, "request: slot out of range"));
  }
  const Slot &slot = slots_[key.slot];
  if (slot.generation != key.generation || slot.phase == Phase::Free) {
    return fail<std::size_t>(
        Error(StatusCode::invalid_argument, "request: stale key"));
  }
  return ok(static_cast<std::size_t>(key.slot));
}

Result<std::size_t> RequestTable::index_by_generation(RequestKey key) const {
  if (key.slot >= slots_.size()) {
    return fail<std::size_t>(
        Error(StatusCode::invalid_argument, "request: slot out of range"));
  }
  if (slots_[key.slot].generation != key.generation) {
    return fail<std::size_t>(
        Error(StatusCode::invalid_argument, "request: stale key"));
  }
  return ok(static_cast<std::size_t>(key.slot));
}

} // namespace edgellm

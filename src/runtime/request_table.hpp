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

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

// Internal identity of one slot lifetime. `generation` advances on reuse so a
// stale key can never address a successor request.
struct RequestKey {
  std::uint32_t slot = 0;
  std::uint32_t generation = 0;
  friend bool operator==(const RequestKey &, const RequestKey &) = default;
};

// The owner-visible lifecycle phase. Terminal phases are Finished, Cancelled
// and Failed; Draining is the in-flight teardown before Cancelled.
enum class Phase : std::uint8_t {
  Free,
  Queued,
  Runnable,
  InFlight,
  Draining,
  Preempted,
  Finished,
  Cancelled,
  Failed,
};

bool is_terminal(Phase phase) noexcept;

// A closed owner action. Fenced actions carry the epoch they are answering;
// a mismatched epoch is a stale identity and is rejected without mutation.
enum class ActionKind : std::uint8_t {
  Admit,
  ZeroOutput,
  Dispatch,
  Preempt,
  // Fenced recovery from an invalidated source: InFlight -> Preempted,
  // releasing exactly one device lease so the worker can rebuild on fresh
  // storage and replay through Replay/Admit. Terminal and control phases are
  // rejected, so a fatal or repeated failure cannot silently restart output.
  Retry,
  // The owner's single fenced control decision after a completed command:
  // InFlight -> Cancelled, publishing exactly one terminal with the reason in
  // `Action::terminal_reason` and releasing exactly one device lease. One
  // transition replaces the old Cancel-then-Fence pair, so the commit decision
  // has no second fallible reducer call.
  ControlCommit,
  Replay,
  Progress,
  LastStep,
  Error,
  Overflow,
  Fence,
  Cancel,
  Detach,
  Shutdown,
  Deadline,
  // A device ambiguity (lost event, missing proof, fatal loss) moves the whole
  // outstanding command out of circulation. An in-flight request enters
  // Draining WITHOUT decrementing its device lease: the physical roots stay
  // charged until verified teardown. A waiting request gets one failure
  // terminal immediately. A request already draining is left untouched so the
  // first terminal reason is preserved.
  Quarantine,
  // Verified device teardown for this generation. Retires a draining request
  // into Failed (or the already chosen control outcome) and releases exactly
  // one retained device lease. It never publishes a second terminal.
  TeardownVerified,
};

struct Action {
  ActionKind kind = ActionKind::Cancel;
  std::uint64_t epoch = 0;
  // Terminal reason for LastStep (max_tokens/eos/stop) and Overflow.
  EndReason terminal_reason = EndReason::max_tokens;
};

// The observable effect of one applied action: at most one publication, one
// dispatch or one lease release.
enum class EffectKind : std::uint8_t {
  None,
  Dispatch,
  PublishToken,
  PublishTerminal,
  Release,
};

struct Effects {
  EffectKind kind = EffectKind::None;
  std::uint64_t epoch = 0;
  EndReason terminal_reason = EndReason::max_tokens;
};

// The pure phase transition. Returns nullopt for an unlisted (invalid) pair and
// the unchanged phase for a harmless no-op, so the reducer can reject invalid
// transitions explicitly while letting repeated controls stay idempotent.
std::optional<Phase> next_phase(Phase from, ActionKind action);

// One applied lifecycle transition. Tests enable recording so a seeded replay
// can compare owner decisions, not only observable events.
struct TransitionRecord {
  RequestId id = 0;
  Phase from = Phase::Free;
  ActionKind action = ActionKind::Cancel;
  Phase to = Phase::Free;
};

// Owner-only request table. Allocation assigns a free slot and an advanced
// generation under the ingress mutex (Task 3); `apply` is the single mutable
// reducer that publishes, dispatches or releases exactly one effect per call.
class RequestTable {
public:
  static Result<RequestTable> from(std::uint32_t slots);

  // Binds an external ID to a recycled slot, resetting its lifetime state.
  Result<RequestKey> allocate(RequestId id);

  // Reducer. Invalid slot or generation is invalid_argument; a mismatched
  // epoch on a fenced action is invalid_argument; an unlisted pair is
  // internal_invariant. No mutation happens on any failure.
  Result<Effects> apply(RequestKey key, Action action);

  // Detach a client reader. Returns true only when `key` still identified a
  // live slot and the reference was released, so the caller can wake the owner
  // exactly when a release can matter. Idempotent; stale or recycled keys are
  // harmless no-ops that return false.
  bool release_client(RequestKey key) noexcept;

  // Recycle a terminal slot when every reference has drained. Returns true only
  // when the slot became available again.
  Result<bool> try_recycle(RequestKey key);

  Result<Phase> phase_of(RequestKey key) const;
  Result<RequestId> id_of(RequestKey key) const;
  Result<std::uint64_t> epoch_of(RequestKey key) const;
  Result<std::uint32_t> terminal_count(RequestKey key) const;

  std::uint32_t slot_count() const noexcept {
    return static_cast<std::uint32_t>(slots_.size());
  }

  // Number of live (non-Free) slots, each with a bound cancellation cell, and
  // the number of slots still holding a client reference.
  std::uint32_t live_slots() const noexcept;
  std::uint32_t outstanding_clients() const noexcept;

  // Slots holding a device lease (InFlight or Draining) that has not yet been
  // released by a fence.
  std::uint32_t outstanding_leases() const noexcept;

  // Test-only seams for wrap and exhaustion injection.
  void set_generation_for_test(std::uint32_t slot, std::uint32_t generation);
  void set_epoch_for_test(RequestKey key, std::uint64_t epoch);

  // Test-only transition recording. Disabling clears any pending records.
  void set_record_transitions_for_test(bool enabled) noexcept;
  std::vector<TransitionRecord> take_transitions_for_test();

private:
  struct Slot {
    std::uint32_t generation = 0; // 0 == never allocated; advanced on reuse
    bool retired = false;         // generation reached its last value
    RequestId id = 0;
    Phase phase = Phase::Free;
    std::uint32_t client_refs = 0;
    std::uint32_t device_leases = 0;
    std::uint64_t epoch = 1;
    std::uint32_t terminal_count = 0;
    // Set when an owner control (cancel/deadline/shutdown) moved the request
    // into Draining. Verified teardown then retires into that control outcome
    // rather than an unrelated failure.
    bool control_drain = false;
  };

  explicit RequestTable(std::vector<Slot> slots)
      : mutex_(std::make_unique<std::mutex>()), slots_(std::move(slots)) {}

  Result<std::size_t> index_of(RequestKey key) const;
  Result<std::size_t> index_by_generation(RequestKey key) const;

  // Guards every public accessor and mutation. The owner holds it only for
  // the duration of one operation, never across a backend call. Heap-allocated
  // so the table stays movable.
  std::unique_ptr<std::mutex> mutex_;
  std::vector<Slot> slots_;
  bool record_transitions_ = false;
  std::vector<TransitionRecord> transitions_;
};

} // namespace edgellm

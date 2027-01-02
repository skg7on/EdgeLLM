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
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include "execution/completion.hpp"
#include "execution/control_gate.hpp"
#include "execution/descriptors.hpp"
#include "execution/plan.hpp"
#include "runtime/queue.hpp"
#include "runtime/request_table.hpp"
#include "sampling/reference.hpp"
#include "state/sequence_cursor.hpp"

namespace edgellm {
class Clock;
}

namespace edgellm::execution {
// Test-only hook invoked immediately after the sampler computed its answer and
// before the final live-control decision. Production never installs one.
using PostSamplerHook = void (*)() noexcept;
void set_post_sampler_hook_for_test(PostSamplerHook hook) noexcept;
} // namespace edgellm::execution

namespace edgellm::execution {

// One owner-issued query drawn from retained history. The token slice is a
// copy: the worker may read it after the owner releases its lock, but it never
// receives a mutable reference into request state.
struct StepQuery {
  std::uint32_t prior_kv = 0;
  std::uint32_t query_count = 0;
  EmitPolicy emit = EmitPolicy::none;
  std::vector<TokenId> tokens;
};

// Explicit EOS policy for one sequence. The tiny CPU reference recipe keeps
// its M1 behavior: an EOS sample produces an `eos` terminal without emitting
// its ID or text. Verified Qwen bindings retain the sampled EOS ID in history
// and publish it once through the token-then-terminal path; the renderer hides
// its text.
enum class EosPolicy : std::uint8_t {
  terminate_without_emit,
  emit_id_then_terminate,
};

// The validated configuration of one logical sequence owner.
struct SequenceSpec {
  RequestId id = 0;
  SamplingOptions sampling = SamplingOptions::greedy();
  std::uint64_t seed = 0;
  std::optional<TokenId> eos;
  EosPolicy eos_policy = EosPolicy::terminate_without_emit;
  std::uint32_t output_cap = 0;
  std::uint32_t query_limit = 0;
  std::uint32_t negotiated_features = 0;
  std::uint32_t vocab_size = 0;
  // The current opaque device destination. Owned by the state from `from`
  // until a publication installs a successor. A scripted source has none.
  SequenceHandle owner;
  // A scripted source is an in-memory, already-sampled transport with no
  // backend session, plan or candidate. It shares the owner commit decision
  // and publication ordering with the device path.
  bool scripted = false;
};

namespace detail {
// Forward declaration only. The definition lives in the scripted mock's
// private `backends/mock/fault.hpp`; core and engine code cannot call its
// factory without deliberately including that mock-owned header.
struct ScriptedMockFaultAuthority;
} // namespace detail

// Proof that the one recoverable fenced source fault came from the scripted
// mock path. The token has a private constructor; only
// `detail::ScriptedMockFaultAuthority` can mint one, so replay cannot be
// requested by setting a plain boolean. Task 5 mints the token only when the
// device backend is the scripted mock and the worker's fenced reply carries
// ELLM_STATUS_IO_ERROR with ELLM_STATE_INVALID.
class RecoverableMockFault {
public:
  RecoverableMockFault(RecoverableMockFault &&) noexcept = default;
  RecoverableMockFault &operator=(RecoverableMockFault &&) noexcept = default;
  RecoverableMockFault(const RecoverableMockFault &) = delete;
  RecoverableMockFault &operator=(const RecoverableMockFault &) = delete;
  ~RecoverableMockFault() = default;

private:
  friend struct detail::ScriptedMockFaultAuthority;
  RecoverableMockFault() noexcept = default;
};

// Owner-only inputs to one publication decision. The owner builds this after
// the worker returns the fenced plan; a device thread never sees it. It holds
// pointers to owner-scoped objects only, and the candidate destination stays
// owned by the caller until a successful decision consumes it.
struct CommitContext {
  RequestTable *table = nullptr;
  const CommandLease *lease = nullptr;
  Mailbox *mailbox = nullptr;
  RequestId id = 0;
  SequenceHandle *candidate = nullptr;
  bool shutdown = false;
  bool cancel_requested = false;
  bool deadline_expired = false;
  // Live controls rechecked at the final decision under the shared gate lock.
  // The gate lock is held through the noexcept publication so a cancellation
  // that loses the race to publication is linearized after it.
  ControlGate *control_gate = nullptr;
  const std::atomic<bool> *shutdown_flag = nullptr;
  const Deadline *deadline = nullptr;
  const edgellm::Clock *clock = nullptr;
  // A minted capability, never a boolean: only the scripted mock authority can
  // produce one, and replay is rejected without it.
  std::optional<RecoverableMockFault> recoverable_mock_fault;
  // Scripted transport: there is no backend candidate, and the in-memory
  // source may declare its own terminal independently of the output cap.
  bool scripted = false;
  std::optional<EndReason> forced_terminal;
  // Stream stop handoff: when a step emits a token that would also publish a
  // terminal (output cap or retained EOS), defer the terminal until the
  // reader acknowledges the token with its stop decision. The token commits
  // and is published normally; the request stays non-terminal.
  bool defer_token_terminal = false;
};

enum class PublicationKind : std::uint8_t {
  Tokens,     // a token and/or a terminal was accepted
  Suppressed, // a control won; no output, the command is resolved
  Overflow,   // the token ring was full; terminal only, prior tokens kept
  Retry,      // the source was invalidated; rebuild on fresh storage
  Fatal,      // a failure terminal was accepted
};

class SequenceState;

// A complete, already validated owner decision. Every fallible step (payload
// validation, sampling on a copy, reducer transition, capacity check) ran in
// `apply_completion`; `publish` only swaps handles, installs the prepared
// cursor, appends the preallocated history token, installs the published RNG
// and writes the mailbox. It must run exactly once on the owner thread while
// the owner's lock is held, and it never allocates, dispatches or throws.
class PreparedPublication {
public:
  PreparedPublication(PreparedPublication &&) noexcept = default;
  PreparedPublication &operator=(PreparedPublication &&) noexcept = default;
  PreparedPublication(const PreparedPublication &) = delete;
  PreparedPublication &operator=(const PreparedPublication &) = delete;
  ~PreparedPublication() = default;

  [[nodiscard]] PublicationKind kind() const noexcept { return kind_; }
  [[nodiscard]] const Effects &effects() const noexcept { return effects_; }
  // The emitted token value, when this publication accepted one. Internal
  // replay uses it in memory only; public traces never carry token values.
  [[nodiscard]] std::optional<TokenId> emitted_token() const noexcept {
    return history_token_;
  }

  // The terminal reason that a stream stop handoff deferred until the reader
  // acknowledges the emitted token, if any.
  [[nodiscard]] std::optional<EndReason>
  deferred_terminal_reason() const noexcept {
    return deferred_reason_;
  }

  void publish() && noexcept;

  // Handles displaced by the publication: the source replaced by the accepted
  // candidate, or the invalidated source. The caller retires them outside all
  // locks.
  [[nodiscard]] std::optional<SequenceHandle> take_displaced() noexcept {
    return std::move(displaced_);
  }

private:
  friend class SequenceState;

  PreparedPublication() = default;

  SequenceState *owner_ = nullptr;
  Mailbox *mailbox_ = nullptr;
  PublicationKind kind_ = PublicationKind::Suppressed;
  Effects effects_{};
  std::optional<Sequence::PreparedCommit> cursor_commit_;
  std::optional<Sequence::PreparedTerminal> terminal_commit_;
  std::optional<Sequence::PreparedInvalidation> invalidation_;
  std::optional<TokenEvent> token_event_;
  std::optional<TerminalEvent> terminal_event_;
  std::optional<TokenId> history_token_;
  std::optional<EndReason> deferred_reason_;
  std::optional<SequenceHandle> candidate_;
  std::optional<SequenceHandle> displaced_;
  std::unique_lock<std::mutex> control_lock_;
  RequestRng rng_{0};
  bool install_rng_ = false;
  bool retire_owner_ = false;
  bool mark_finished_ = false;
  bool replay_used_ = false;
  bool replay_pending_ = false;
};

// One logical sequence on the owner side: the retained prompt/history, the
// generated-token area, the current opaque device destination, sampler options,
// the request RNG, EOS and the output cap. Only the owner mutates it.
class SequenceState {
public:
  [[nodiscard]] static Result<SequenceState> from(Sequence sequence,
                                                  SequenceSpec spec);

  SequenceState(SequenceState &&) noexcept = default;
  SequenceState &operator=(SequenceState &&) noexcept = default;
  SequenceState(const SequenceState &) = delete;
  SequenceState &operator=(const SequenceState &) = delete;
  ~SequenceState() = default;

  [[nodiscard]] const Sequence &sequence() const noexcept { return sequence_; }
  [[nodiscard]] const Cursor &cursor() const noexcept {
    return sequence_.cursor();
  }
  [[nodiscard]] ellm_handle owner_handle() const noexcept;

  // Hands the current opaque destination to the caller for worker-side close.
  // Only terminal or replacement paths call this; the state is left without an
  // owner, so no further query may be issued.
  [[nodiscard]] std::optional<SequenceHandle> take_owner() noexcept {
    return std::exchange(owner_, std::nullopt);
  }
  [[nodiscard]] const RequestRng &rng() const noexcept { return rng_; }
  [[nodiscard]] RequestId id() const noexcept { return id_; }
  [[nodiscard]] bool finished() const noexcept { return finished_; }
  [[nodiscard]] bool replay_pending() const noexcept { return replay_pending_; }
  [[nodiscard]] std::uint32_t output_cap() const noexcept {
    return output_cap_;
  }
  [[nodiscard]] std::uint32_t query_limit() const noexcept {
    return query_limit_;
  }

  // The next legal query, or nullopt when no dispatch is allowed: the state is
  // finished, the output cap is reached, no new output is due, or the source
  // must first be rebuilt on fresh storage (`replay_pending()`). A pending
  // replay is a normal "no work" answer, not an error; only a corrupt non-replay
  // state without an owner fails. `query_count` is
  // min(history_len - committed_kv, query_limit) and the emission policy is
  // `next_token` only when the step reaches the known-history frontier.
  [[nodiscard]] Result<std::optional<StepQuery>> next_query() const;

  // The owner-only commit decision. `plan` is the worker's immutable batch and
  // `result` the validated fenced payload. On success the returned decision
  // must be published; on a typed error nothing in the live state changed and
  // the caller still owns the candidate destination.
  [[nodiscard]] Result<PreparedPublication>
  apply_completion(ExecutionPlan &plan, ExecutionResult result,
                   CommitContext &context);

  // Installs a fresh destination and drives Preempted -> Queued -> Runnable
  // after a retryable source invalidation. Call only while `replay_pending()`.
  [[nodiscard]] Result<void> begin_replay(SequenceHandle fresh,
                                          RequestTable &table, RequestKey key);

  // Pressure preemption of a fenced Runnable session with retained history:
  // rewinds committed_kv to 0 while preserving history_len, emitted and the
  // RNG, applies ActionKind::Preempt and detaches the current root so the
  // caller can close it and retire its charge before any replay.
  [[nodiscard]] Result<SequenceHandle> preempt(RequestTable &table,
                                               RequestKey key);

private:
  friend class PreparedPublication;

  SequenceState(Sequence sequence, SequenceSpec spec) noexcept;

  [[nodiscard]] Result<PreparedPublication>
  prepare_invalidation(const StepIntent &intent, CommitContext &context,
                       std::uint32_t disposition, ellm_status status);

  Sequence sequence_;
  RequestId id_ = 0;
  std::optional<SequenceHandle> owner_;
  SamplingOptions sampling_;
  RequestRng rng_;
  std::optional<TokenId> eos_;
  EosPolicy eos_policy_ = EosPolicy::terminate_without_emit;
  std::uint32_t output_cap_ = 0;
  std::uint32_t query_limit_ = 0;
  std::uint32_t negotiated_features_ = 0;
  std::uint32_t vocab_size_ = 0;
  bool finished_ = false;
  bool replay_used_ = false;
  bool replay_pending_ = false;
};

// The logical-owner entry point named by the M2.03 transaction contract.
[[nodiscard]] Result<PreparedPublication>
apply_completion(SequenceState &owner, ExecutionPlan &plan,
                 ExecutionResult result, CommitContext &context);

} // namespace edgellm::execution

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

// One ordered lifecycle observation. A transition never carries a prompt,
// token-ID list or raw namespace key: it names requests by run-local admission
// ordinal, commands by that lifetime plus epoch and submission serial, and
// backing storage by device lifetime plus allocation identity and generation.
// The reader of a trace is a pure consumer of this stream.

#pragma once

#include <array>
#include <cstdint>

#include <edgellm/types.hpp>

namespace edgellm::replay {

// The ordered observations a lifecycle stream can contain.
enum class TransitionKind : std::uint8_t {
  // Request admission names a slot/generation pair and starts a lifetime.
  admit = 0,
  // A ledger reservation admit: `bytes` pending and `slots` held.
  reserve,
  // A submit was accepted: the epoch/command identity exists and the request
  // holds a lease on `allocation`.
  submit_accepted,
  // Owner-visible controls. They never release a lease or a charge.
  cancel,
  deadline,
  preempt,
  stop,
  // Cursor/step progress with no publication.
  progress,
  // One published token at `position` (zero-based in the full history).
  emit,
  // One logical terminal published for the request.
  publish_terminal,
  // A queued event delivered to a reader; may arrive after later publications.
  deliver,
  // A real completion fence proved the command completed.
  fence,
  // The owner observed the completion disposition.
  complete,
  // The request's charge was logically discarded/retired after its terminal.
  discard,
  // A proof-carrying ledger reclaim of one allocation.
  reclaim,
  // A proven no-work rollback of an unmaterialized grant.
  rollback_no_work,
  // Verified context destruction releases every retiring charge.
  teardown_destroyed,
  // The backend acknowledged physical close/release of one allocation.
  physical_close,
  // The backend refused a close; charges are retained until acknowledgement.
  refused_close,
  // One command lease was explicitly dropped.
  release_lease,
  // One reservation grant was settled (once per grant).
  settle_grant,
  // Engine-derived rows. A physical backing allocation was acquired (from the
  // backend memory report) with its class, capacity and generation.
  allocate,
  // A command lease was claimed before any submit transfer.
  lease_acquire,
  // The backend accepted the submit and returned its private event.
  submit_proof,
  // A quiescent accounting snapshot: ledger balances, limits, physical bytes
  // and handle counts after one ordered handoff.
  snapshot,
  // A client detached its reader handle; the request still owes a terminal.
  detach,
  // A submit was rejected; no request lifetime or terminal obligation exists.
  arrival_rejected,
  // A pressure sample was injected by the driver.
  pressure,
  // One device-ready permit completed a pending poll.
  device_ready,
};

// Terminal outcomes, mirroring `edgellm::EndReason`. `none` is only valid for
// rows that are not a terminal publication.
enum class TerminalReason : std::uint8_t {
  none = 0,
  max_tokens,
  eos,
  stop,
  cancelled,
  deadline,
  slow_reader,
  shutdown,
  failed,
};

// Evidence flags accompanying a fence, reclaim, rollback or teardown row.
// A reclaim needs one completion proof (matching fence or proven no-work) and
// one physical proof (matching physical release or verified context
// destruction). A terminal publication, timeout, pending poll or plain drain
// carries none of these bits.
enum ProofFlag : std::uint32_t {
  proof_none = 0,
  proof_fenced = 1u << 0,
  proof_proven_no_work = 1u << 1,
  proof_physical_release = 1u << 2,
  proof_context_destroyed = 1u << 3,
};

// The four cursor values, matching `edgellm::Cursor` plus the prompt boundary.
struct CursorState {
  std::uint64_t prompt_len = 0;
  std::uint64_t history_len = 0;
  std::uint64_t committed_kv = 0;
  std::uint64_t emitted = 0;

  [[nodiscard]] bool operator==(const CursorState &) const noexcept = default;
};

// One observation. Fields not meaningful for a kind stay zero (or `none`).
struct Transition {
  // Ordering: contiguous 1-based observation serial and virtual time.
  std::uint64_t seq = 0;
  std::uint64_t time_ns = 0;
  TransitionKind kind = TransitionKind::admit;

  // Identity: request lifetime (admission ordinal + slot/generation) and
  // command (that lifetime + epoch + submission serial).
  std::uint64_t request = 0;
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  std::uint64_t epoch = 0;
  std::uint64_t command = 0;

  // Backing identity: device lifetime plus allocation identity/generation.
  std::uint64_t device = 0;
  std::uint64_t allocation = 0;
  std::uint64_t allocation_generation = 0;

  // Amounts: reservation bytes/slots, materialized capacity, emitted position.
  std::uint64_t bytes = 0;
  std::uint64_t slots = 0;
  std::uint64_t capacity_bytes = 0;
  std::uint64_t position = 0;
  std::int32_t token = -1;

  // Cursor before/after this observation.
  CursorState cursor_before{};
  CursorState cursor_after{};

  // Outcome and proof evidence.
  std::uint32_t proof = proof_none;
  std::uint64_t proof_device = 0;
  std::uint64_t proof_allocation = 0;
  std::uint64_t proof_generation = 0;
  TerminalReason reason = TerminalReason::none;
  StatusCode status = StatusCode::ok;
  bool committed = false;

  // Ordering: run-local action serial (0 for non-action rows) and session.
  std::uint64_t action = 0;
  std::uint64_t session = 1;

  // Accounting snapshot and deltas from the previous snapshot.
  std::int64_t resident_delta = 0;
  std::int64_t pending_delta = 0;
  std::int64_t retiring_delta = 0;
  std::int64_t slot_delta = 0;
  std::int64_t lease_delta = 0;
  std::uint64_t resident_balance = 0;
  std::uint64_t pending_balance = 0;
  std::uint64_t retiring_balance = 0;
  std::uint64_t slot_balance = 0;
  std::uint64_t lease_balance = 0;
  std::uint64_t cap_bytes = 0;
  std::uint64_t slot_limit_bytes = 0;
  std::uint64_t ledger_peak = 0;
  std::uint64_t active_grants = 0;
  std::array<std::uint64_t, 5> class_resident{};
  std::uint64_t physical_live = 0;
  std::uint64_t physical_peak = 0;
  std::uint64_t physical_limit = 0;
  std::array<std::uint64_t, 7> handles{};
  std::uint8_t allocation_class = 0;

  // Progress and virtual timing.
  std::uint64_t query_len = 0;
  std::uint64_t context_len = 0;
  std::uint64_t batch = 0;
  std::uint64_t predicted_ns = 0;
  std::uint64_t actual_ns = 0;
};

} // namespace edgellm::replay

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

// Internal replay control surface. The core calls only this interface: the
// replay library implements it, installs the deterministic backend binding on
// the worker thread and serializes observations, so the core never links to
// mock symbols. All methods are noexcept and never block while holding a core
// lock; `checkpoint` parks the calling participant at a scheduling boundary.

#pragma once

#include <cstdint>

#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

// Scheduling boundaries consulted by the core when a replay control is
// installed. The three park phases block until the driver grants a permit;
// the three observation phases return immediately.
enum class ReplayPhase : std::uint8_t {
  owner_idle_park = 0,  // owner has no work and parks for a wake permit
  owner_waiting_worker, // owner awaits a worker reply; one control-sweep permit
  worker_poll_pending,  // worker observed a pending poll; one ready permit
  worker_idle,          // observation: worker has no command in flight
  worker_command_begin, // observation: worker started one command
  worker_command_end,   // observation: worker published its reply
};

struct ReplayCommandKey {
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  std::uint64_t epoch = 0;
  std::uint64_t serial = 0;
};

// Immutable facts observed at their respective lifecycle boundaries and
// buffered for the driver. Allocation changes and decisions are observed on
// the owner thread; the submit acceptance proof is observed on the worker
// thread immediately after the backend accepted the submit.
enum class ReplayObservationKind : std::uint8_t {
  // One backing allocation reported by the backend memory report.
  allocation_acquired = 0,
  // One confirmed physical release reported by the backend memory report.
  physical_release,
  // The owner claimed the command lease, before any submit transfer.
  command_leased,
  // The worker observed the backend accept the submit and its private event.
  command_accepted,
  // A proven pre-submit control or no-work rejection resolved the command
  // without any transferred write.
  command_no_work,
  // The owner observed the completion fence and its bound KV allocation.
  command_fenced,
  // The owner published or suppressed one fenced step decision.
  step_decision,
  // A logical terminal was published (control or step terminal).
  terminal_published,
  // Verified context destruction proof was obtained: every remaining owner
  // and command lease may be released, and later child close acknowledgements
  // are redundant.
  teardown_verified,
};

struct ReplayObservation {
  ReplayObservationKind kind = ReplayObservationKind::allocation_acquired;
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  std::uint64_t epoch = 0;
  std::uint64_t serial = 0;
  // Backing identity from the M2.04 memory report.
  std::uint64_t device = 0;
  std::uint64_t allocation = 0;
  std::uint64_t allocation_generation = 0;
  std::uint64_t capacity_bytes = 0;
  std::uint16_t allocation_class = 0;
  // Progress before and after the decision.
  std::uint64_t prior_kv = 0;
  std::uint64_t query_count = 0;
  std::uint64_t prompt_before = 0;
  std::uint64_t history_before = 0;
  std::uint64_t committed_before = 0;
  std::uint64_t emitted_before = 0;
  std::uint64_t prompt_after = 0;
  std::uint64_t history_after = 0;
  std::uint64_t committed_after = 0;
  std::uint64_t emitted_after = 0;
  bool committed = false;
  bool terminal = false;
  std::uint64_t position = 0;
  // Emitted token value for replay checks in memory; never written to public
  // trace rows.
  std::int32_t token = -1;
  EndReason reason = EndReason::max_tokens;
  StatusCode status = StatusCode::ok;
};

// Optional worker-start hook invoked on the device worker thread immediately
// before registry open. The stress fixture uses it to install the instrumented
// mock binding without enabling replay permits.
class WorkerStartHook {
public:
  virtual ~WorkerStartHook() = default;
  virtual void run() noexcept = 0;
};

class ReplayControl {
public:
  virtual ~ReplayControl() = default;
  // Called once on the device worker thread immediately before registry open.
  // Installs any thread-local binding the instrumented backend needs.
  virtual void worker_start() noexcept = 0;
  // Bounded handoff at a scheduling boundary. Park phases block until the
  // driver grants the matching permit; observation phases return at once.
  virtual void checkpoint(ReplayPhase phase, ReplayCommandKey key) noexcept = 0;
  // Records one immutable observation without invoking test code under a lock.
  virtual void observe(const ReplayObservation &observation) noexcept = 0;
  // True once the driver is force-draining an episode: a pending poll stops
  // retrying and resolves as a device loss so shutdown can join.
  virtual bool abort_pending_poll() const noexcept { return false; }
  // Called on the owner thread after it consumed the worker's published reply,
  // so the gate can distinguish a pending reply from a consumed one.
  virtual void reply_consumed() noexcept {}
};

} // namespace edgellm

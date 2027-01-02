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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>

#include "execution/completion.hpp"
#include "execution/control_gate.hpp"
#include "execution/descriptors.hpp"
#include "execution/plan.hpp"
#include "execution/reservation.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/replay_control.hpp"
#include "runtime/request_table.hpp"
#include "state/budget_governor.hpp"
#include "state/ledger.hpp"
#include "state/local_budget.hpp"
#include "state/sequence_cursor.hpp"

namespace edgellm::execution {

// Test-only hook invoked on the worker thread immediately after a fenced
// submit has been accepted and before poll/readback. It lets a test inject a
// host-side exception (for example bad_alloc in readback) at the point where
// the physical command may already exist. Production never installs one.
using HostFaultHook = void (*)();
void set_host_fault_hook_for_test(HostFaultHook hook) noexcept;

struct FencedReply;

// Test-only hook invoked on the worker thread immediately before a successful
// fenced reply (with plan and candidate already moved in) is returned to the
// owner. It lets a test clear or alter the reply event at that handoff while
// the worker keeps its real event pinned. Production never installs one.
using ReplyHook = void (*)(FencedReply &reply) noexcept;
void set_reply_hook_for_test(ReplyHook hook) noexcept;

// Engine-bound backend configuration. It owns the registry, the explicit
// backend ID, the model source, the requested profile and the application
// limits so the engine can open the session without a second owning layer.
class BackendConfig {
public:
  [[nodiscard]] static Result<BackendConfig>
  make(BackendRegistry registry, std::string backend_id, ModelSource model,
       ProfileRequest profile, std::uint64_t application_bytes,
       std::uint32_t query_limit, std::optional<TokenId> eos,
       std::optional<PressureLimits> pressure_limits = std::nullopt,
       std::shared_ptr<ReplayControl> replay = nullptr,
       std::shared_ptr<WorkerStartHook> worker_start = nullptr);

  BackendConfig(BackendConfig &&) noexcept = default;
  BackendConfig &operator=(BackendConfig &&) noexcept = default;
  BackendConfig(const BackendConfig &) = delete;
  BackendConfig &operator=(const BackendConfig &) = delete;
  ~BackendConfig() = default;

  [[nodiscard]] const std::string &backend_id() const noexcept {
    return backend_id_;
  }
  [[nodiscard]] const ModelSource &model() const noexcept { return model_; }
  [[nodiscard]] const ProfileRequest &profile() const noexcept {
    return profile_;
  }
  [[nodiscard]] std::uint64_t application_bytes() const noexcept {
    return application_bytes_;
  }
  [[nodiscard]] std::uint32_t query_limit() const noexcept {
    return query_limit_;
  }
  [[nodiscard]] const std::optional<TokenId> &eos() const noexcept {
    return eos_;
  }
  [[nodiscard]] const std::optional<PressureLimits> &
  pressure_limits() const noexcept {
    return pressure_limits_;
  }
  [[nodiscard]] BackendRegistry &registry() noexcept { return registry_; }
  [[nodiscard]] const BackendRegistry &registry() const noexcept {
    return registry_;
  }
  [[nodiscard]] const std::shared_ptr<ReplayControl> &replay() const noexcept {
    return replay_;
  }
  [[nodiscard]] const std::shared_ptr<WorkerStartHook> &
  worker_start() const noexcept {
    return worker_start_;
  }

private:
  BackendConfig(BackendRegistry registry, std::string backend_id,
                ModelSource model, ProfileRequest profile,
                std::uint64_t application_bytes, std::uint32_t query_limit,
                std::optional<TokenId> eos,
                std::optional<PressureLimits> pressure_limits,
                std::shared_ptr<ReplayControl> replay,
                std::shared_ptr<WorkerStartHook> worker_start);

  BackendRegistry registry_;
  std::string backend_id_;
  ModelSource model_;
  ProfileRequest profile_;
  std::uint64_t application_bytes_ = 0;
  std::uint32_t query_limit_ = 0;
  std::optional<TokenId> eos_;
  std::optional<PressureLimits> pressure_limits_;
  std::shared_ptr<ReplayControl> replay_;
  std::shared_ptr<WorkerStartHook> worker_start_;
};

// The typed control that won before a physical submit. The worker reports it
// so the owner can apply the matching terminal instead of guessing.
enum class WorkerControl : std::uint8_t { none, cancel, deadline, shutdown };

enum class SubmissionKind : std::uint8_t {
  none,        // reserve/prepare failed before any submit
  rejected,    // a documented pre-transfer failure with zero event
  accepted,    // a validated owning event exists
  unproven,    // ambiguity: the write may have transferred
  device_lost, // the device was lost after acceptance
};

struct StageRequest {
  std::uint64_t step_id = 0;
  StepIntent intent{};
  Cursor cursor{};
  ellm_handle source = ELLM_HANDLE_INVALID;
  std::vector<TokenId> tokens;
};

struct StageReply {
  MemoryEstimate estimate{};
};

struct AdvanceRequest {
  std::uint64_t step_id = 0;
  std::uint64_t serial = 0;
  std::uint32_t negotiated_features = 0;
  // The owner-approved estimate the physical reserve must match exactly.
  MemoryEstimate approved_estimate{};
  std::shared_ptr<execution::ControlGate> control_gate;
  Deadline deadline{};
  const Clock *clock = nullptr;
  const std::atomic<bool> *shutdown_flag = nullptr;
  // Non-null only for a replay-controlled engine; the worker parks at pending
  // polls instead of sleeping on the wall clock.
  ReplayControl *replay = nullptr;
};

// The fenced outcome of one advance. `plan`, `candidate` and `result` are
// returned by move so the owner holds the immutable batch, the private
// destination and the validated payload; the worker keeps the physical plan,
// reservation and event pinned until the owner acknowledges retirement.
struct FencedReply {
  SubmissionKind submission = SubmissionKind::none;
  StatusCode status = StatusCode::ok;
  WorkerControl control = WorkerControl::none;
  execution::EventHandle event{};
  std::optional<ExecutionPlan> plan;
  std::optional<SequenceHandle> candidate;
  std::optional<ExecutionResult> result;
  bool has_result = false;
  StatusCode read_status = StatusCode::ok;
  // True when the worker still owns pinned physical handles after a failed or
  // aborted step; the owner must retain the physical charge until retire
  // cleanup succeeds.
  bool pinned = false;
};

// One command quarantined before teardown could be proven. The slot names the
// request that still owns the source prefix; the active reservation keeps the
// full grant (resident, peak, margin and the capacity-one writer slot) until
// verified teardown; any plan metadata or candidate returned by the worker
// before a failed identity check stay owned here and are never closed early.
struct QuarantinedStep {
  std::size_t slot = 0;
  std::optional<StepReservation> reservation;
  std::optional<ExecutionPlan> plan;
  std::optional<SequenceHandle> candidate;
};

// Forced-containment package moved from the owner through abandon/stop into
// process-lifetime storage when no teardown proof exists. The extra handles,
// ledger with its charges and writer are declared before the optional hold so
// the grant's dependencies outlive it.
struct AbandonPackage {
  std::vector<SequenceHandle> handles;
  std::unique_ptr<Ledger> ledger;
  std::vector<LedgerReservation> reservations;
  std::vector<ChargeSet> charges;
  std::vector<ChargeSet> held_charges;
  std::unique_ptr<WriterSlot> writer;
  std::optional<QuarantinedStep> hold;
};

struct TeardownReply {
  bool drained = false;
  bool destroyed = false;
  // True only when the backend telemetry snapshot reports zero live transient
  // handles (plans, events, results, reservations, sequences).
  bool clean = false;
  ellm_telemetry telemetry{};
};

// One typed worker reply. Everything a fenced step transfers by move lives
// here; the worker never keeps a second owning copy.
struct WorkerReply {
  enum class Kind : std::uint8_t {
    source,         // a fresh empty sequence was created
    staged,         // the checked batch and its estimate are ready
    fenced,         // a submit/abort/poll outcome
    aborted,        // the pre-submit control won; cleanup completed
    retired,        // the owner acknowledged a fenced decision
    retire_refused, // a child close was refused; retained for retry
    closed,         // a sequence was released (or is already gone)
    close_refused,  // live children pin the sequence; retry later
    teardown,       // drain/teardown result
    telemetry,      // backend telemetry snapshot
    memory_sample,  // extension memory-report sample
    session_closed, // the model and device release outcome of a shutdown close
    error,          // a typed local failure
    stopped,
  };

  Kind kind = Kind::error;
  StatusCode status = StatusCode::ok;
  std::uint64_t step_id = 0;
  // source
  std::optional<SequenceHandle> source;
  // staged
  MemoryEstimate estimate{};
  // fenced
  FencedReply fenced{};
  // close_refused
  std::optional<SequenceHandle> refused;
  // teardown
  TeardownReply teardown{};
  // telemetry
  ellm_telemetry telemetry{};
  // memory_sample
  ellm_memory_sample memory_sample{};
  // Ordered backend memory-change records emitted since the previous reply,
  // validated by the worker. The owner reconciles them against its grant.
  std::vector<ellm_memory_change> changes;
  bool changes_complete = true;
};

// One command/reply cell driven by a single std::jthread. The owner posts at
// most one command at a time; the worker executes sequence creation, estimate,
// physical reserve, prepare, submit, bounded poll, readback and cleanup on its
// own thread. A reply is published before the owner wake signal, after the
// worker lock is dropped.
class DeviceWorker {
public:
  // Starts the worker thread, opens and probes the device and obtains the
  // memory-report load quote without materializing weights. The owner must
  // call `approve_load` or `reject_load` to resolve the startup handshake.
  [[nodiscard]] static Result<std::unique_ptr<DeviceWorker>>
  start(BackendConfig config);

  // The validated load quote returned by the backend before materialization.
  [[nodiscard]] const MemoryEstimate &load_quote() const noexcept {
    return quote_;
  }

  // Approves the quoted load, waits for weight materialization and profile
  // negotiation, and returns a typed error when the backend or negotiation
  // fails. On success `load_changes` holds the backend's ordered allocation
  // records for the model load.
  [[nodiscard]] Result<void> approve_load();

  // Rejects the load: the worker releases the probed device without reading
  // any weight payload.
  void reject_load(StatusCode status) noexcept;

  [[nodiscard]] const std::vector<ellm_memory_change> &
  load_changes() const noexcept {
    return load_changes_;
  }
  [[nodiscard]] ellm_handle model_handle() const noexcept {
    return session_ ? session_->model() : ELLM_HANDLE_INVALID;
  }
  // Owner id of the opened device, preserved across model/device closure
  // retries so a report emitted while the model handle is already closed still
  // validates its owner against the device instead of owner zero.
  [[nodiscard]] std::uint32_t device_owner() const noexcept {
    return device_owner_.load(std::memory_order_acquire);
  }

  DeviceWorker(const DeviceWorker &) = delete;
  DeviceWorker &operator=(const DeviceWorker &) = delete;
  ~DeviceWorker();

  // Binds the engine wake handle. Called before the owner thread starts.
  void set_wake_signal(std::shared_ptr<WakeSignal> signal) noexcept;

  // Owner -> worker commands. Each returns after the command was posted; the
  // reply is taken with `try_take_reply`.
  [[nodiscard]] Result<void> post_create_source(std::uint64_t step_id);
  [[nodiscard]] Result<void> post_stage(StageRequest request);
  [[nodiscard]] Result<void> post_advance(AdvanceRequest request);
  [[nodiscard]] bool post_abort(std::uint64_t step_id);
  [[nodiscard]] bool post_decide(std::uint64_t step_id, bool commit);
  // Posts one sequence close. On backpressure the handle is left unmodified so
  // the caller (not the owner thread's destructor) retains ownership and can
  // retry. Returns true when the command was accepted by the worker.
  bool post_close(SequenceHandle &sequence);
  [[nodiscard]] bool post_teardown();
  [[nodiscard]] Result<void> post_plain_drain();
  [[nodiscard]] Result<void> post_telemetry();
  [[nodiscard]] Result<void> post_memory_sample();
  // Attempts to release the loaded model and then the device on the worker
  // thread. The reply reports whether both closures were acknowledged; a
  // refusal keeps the session and its handles alive for a later retry.
  [[nodiscard]] Result<void> post_close_session();

  // Waits at most `timeout` for the next reply. `nullopt` means the worker is
  // still busy; the caller may process owner controls and retry.
  [[nodiscard]] std::optional<WorkerReply>
  try_take_reply(std::chrono::milliseconds timeout);

  [[nodiscard]] bool busy() const noexcept;

  // Records the control snapshot the worker must recheck at the serialized
  // prepared-to-submit decision. `serial` binds the control to one physical
  // command; zero is reserved for a global shutdown that no later step may
  // start after.
  void set_control(WorkerControl control, std::uint64_t serial) noexcept;

  // Clears any stale binding before a new command is staged.
  void clear_control() noexcept;

  // Stops the worker, releasing every retained handle on the worker thread
  // before the session is destroyed. Any owner-held handles that could not be
  // routed through a close command are handed here so their final release also
  // runs on the worker thread.
  void shutdown() noexcept;
  void shutdown(std::vector<SequenceHandle> extra_handles) noexcept;

  // Stops the worker thread without releasing any retained handle or the
  // session. Used for forced engine destruction when no teardown proof or
  // cleanup success exists: quarantined owners, borrowed storage, the budget
  // and writer, and any unresolved grant stay physically alive for the process
  // lifetime.
  void abandon(AbandonPackage package) noexcept;

  // Last telemetry snapshot captured on the worker thread immediately before
  // its session was destroyed. Valid after `shutdown()` completes.
  [[nodiscard]] std::optional<ellm_telemetry> final_telemetry() const noexcept;

  [[nodiscard]] std::uint32_t negotiated_features() const noexcept {
    return negotiated_features_;
  }
  [[nodiscard]] const NegotiatedProfile &profile() const noexcept {
    return negotiated_profile_;
  }

private:
  enum class CommandKind : std::uint8_t {
    create_source,
    stage,
    advance,
    abort_step,
    decide,
    close_sequence,
    teardown,
    plain_drain,
    telemetry,
    memory_sample,
    close_session,
    stop,
  };

  struct Command {
    CommandKind kind = CommandKind::stop;
    std::uint64_t step_id = 0;
    StageRequest stage{};
    AdvanceRequest advance{};
    bool commit = false;
    bool preserve = false;
    std::optional<SequenceHandle> sequence;
    AbandonPackage package;
  };

  struct Staged {
    std::uint64_t step_id = 0;
    ExecutionPlan plan;
    Cursor cursor{};
  };

  explicit DeviceWorker(BackendConfig config);

  void loop(std::stop_token token);
  void stop_worker(AbandonPackage package, bool preserve) noexcept;
  void park_quarantined(AbandonPackage package) noexcept;

  [[nodiscard]] WorkerReply execute(Command command);
  [[nodiscard]] WorkerReply execute_stage(StageRequest &request);
  [[nodiscard]] WorkerReply execute_advance(AdvanceRequest &request);
  [[nodiscard]] bool cleanup_unsubmitted() noexcept;
  [[nodiscard]] bool cleanup_pinned() noexcept;
  [[nodiscard]] bool has_pinned() const noexcept;
  [[nodiscard]] bool read_telemetry(ellm_telemetry &out) const noexcept;
  void cleanup_before_exit() noexcept;
  [[nodiscard]] WorkerControl
  control_snapshot(std::uint64_t serial) const noexcept;
  [[nodiscard]] Result<SequenceHandle> create_sequence();
  void attach_changes(WorkerReply &reply);

  mutable std::mutex mutex_;
  std::condition_variable command_cv_;
  std::condition_variable reply_cv_;
  std::optional<Command> command_;
  std::optional<WorkerReply> reply_;
  bool stop_ = false;
  bool stopping_ = false;
  bool init_done_ = false;
  Error init_error_;
  std::condition_variable init_cv_;

  std::shared_ptr<WakeSignal> wake_;
  std::shared_ptr<ReplayControl> replay_;
  std::shared_ptr<WorkerStartHook> worker_start_;

  // Startup handshake. The worker probes and quotes on its own thread, then
  // waits without holding a shared lock until the bootstrap owner approves or
  // rejects the load.
  enum class LoadDecision : std::uint8_t { pending, approved, rejected };
  std::mutex decision_mutex_;
  std::condition_variable decision_cv_;
  LoadDecision decision_ = LoadDecision::pending;
  StatusCode rejection_ = StatusCode::ok;
  bool quote_done_ = false;
  MemoryEstimate quote_{};
  std::optional<ProbedDevice> probed_;
  std::vector<ellm_memory_change> load_changes_;
  std::uint64_t change_serial_ = 0;

  std::optional<BackendConfig> config_;
  std::optional<BackendSession> session_;
  std::shared_ptr<BackendDomain> domain_;
  NegotiatedProfile negotiated_profile_{};
  std::uint32_t negotiated_features_ = 0;
  std::atomic<std::uint32_t> device_owner_{0};

  // Worker-thread-only state.
  std::optional<Staged> staged_;
  std::optional<SequenceHandle> live_candidate_;
  std::optional<Plan> live_plan_;
  std::optional<Reservation> live_reservation_;
  std::optional<edgellm::EventHandle> live_event_;
  std::optional<ResultHandle> live_result_;
  std::uint64_t live_step_ = 0;
  std::vector<SequenceHandle> deferred_closes_;
  bool preserve_on_exit_ = false;

  // Captured on the worker thread before session destruction.
  std::optional<ellm_telemetry> final_telemetry_;

  std::atomic<WorkerControl> control_{WorkerControl::none};
  std::atomic<std::uint64_t> control_serial_{0};
  std::jthread thread_;
};

} // namespace edgellm::execution

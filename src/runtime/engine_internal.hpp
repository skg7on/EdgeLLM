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

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>

#include <edgellm/engine.hpp>

#include "execution/control_gate.hpp"
#include "execution/device_worker.hpp"
#include "execution/memory_report.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/queue.hpp"
#include "runtime/request_table.hpp"
#include "state/budget_governor.hpp"
#include "state/ledger.hpp"

namespace edgellm {

// Unvalidated limits as read from a profile. `EngineLimits::from` rejects any
// combination that cannot be allocated or admitted.
struct RawLimits {
  std::uint32_t slots = 0;
  std::uint32_t ingress_count = 0;
  std::uint64_t ingress_bytes = 0;
  std::uint32_t mailbox_tokens = 0;
  std::uint32_t max_prompt_tokens = 0;
  std::uint64_t max_prompt_bytes = 0;
  std::uint32_t max_new_tokens = 0;
  std::uint32_t context = 0;
  std::uint32_t vocab_size = 0;
  std::uint64_t seed = 0;
};

// A validated admission profile. The object exists only when every capacity is
// positive, pool products fit, and a full-size prompt fits its byte cap.
class EngineLimits {
public:
  static Result<EngineLimits> from(RawLimits raw);

  std::uint32_t slots() const noexcept { return slots_; }
  std::uint32_t ingress_count() const noexcept { return ingress_count_; }
  std::uint64_t ingress_bytes() const noexcept { return ingress_bytes_; }
  std::uint32_t mailbox_tokens() const noexcept { return mailbox_tokens_; }
  std::uint32_t max_prompt_tokens() const noexcept {
    return max_prompt_tokens_;
  }
  std::uint64_t max_prompt_bytes() const noexcept { return max_prompt_bytes_; }
  std::uint32_t max_new_tokens() const noexcept { return max_new_tokens_; }
  std::uint32_t context() const noexcept { return context_; }
  std::uint32_t vocab_size() const noexcept { return vocab_size_; }
  std::uint64_t seed() const noexcept { return seed_; }

private:
  EngineLimits() = default;

  std::uint32_t slots_ = 0;
  std::uint32_t ingress_count_ = 0;
  std::uint64_t ingress_bytes_ = 0;
  std::uint32_t mailbox_tokens_ = 0;
  std::uint32_t max_prompt_tokens_ = 0;
  std::uint64_t max_prompt_bytes_ = 0;
  std::uint32_t max_new_tokens_ = 0;
  std::uint32_t context_ = 0;
  std::uint32_t vocab_size_ = 0;
  std::uint64_t seed_ = 0;
};

// Process-wide monotonic request-ID source. IDs are nonzero; UINT64_MAX is the
// exhausted sentinel, so the last issued ID is UINT64_MAX - 1.
class IdSource {
public:
  IdSource();
  explicit IdSource(std::shared_ptr<std::atomic<std::uint64_t>> counter);

  Result<RequestId> next();

  void set_for_test(std::uint64_t value) noexcept;

private:
  std::shared_ptr<std::atomic<std::uint64_t>> counter_;
};

// The mailbox plus its synchronization, moved out of the ring so the ring
// stays a plain movable data structure.
struct MailboxControl {
  explicit MailboxControl(std::uint32_t capacity)
      : mailbox(std::move(Mailbox::from(capacity).value())) {}
  std::mutex mutex;
  std::condition_variable cv;
  Mailbox mailbox;
  bool closed = false;
};

// The claimed step's dispatch identity, written by the owner and read by the
// test-only trace seam. All three fields are one snapshot: a concurrent
// publication can never produce a mixed epoch/range pair.
struct DispatchIdentity {
  std::uint64_t epoch = 0;
  std::uint64_t cursor_before = 0;
  std::uint64_t cursor_after = 0;
};

// Shared per-request control block. The handle keeps this alive so a dropped
// or moved-from handle can signal cancellation and release its client credit
// safely even after the owner has recycled the slot.
struct RequestControl {
  RequestId id = 0;
  RequestKey key{};
  // The epoch the table assigned at admission. Retained with the control so a
  // client handle can still name its physical plan after the slot is recycled.
  std::uint64_t epoch = 0;
  // The per-step dispatch epoch and KV commit range of the command currently
  // claimed for this request (0 before the first dispatch), guarded by
  // `dispatch_mutex` so a reader sees one consistent snapshot. Published
  // events carry their own provenance instead; this identity is only for
  // control/pre-dispatch trace rows.
  std::mutex dispatch_mutex;
  DispatchIdentity dispatch_identity{};
  std::atomic<bool> cancel_requested{false};
  // Internal stream stop handoff: when set, each fenced token parks the
  // request until its reader acknowledges the stop decision.
  std::atomic<bool> stream_handoff{false};
  // Serializes client cancellation against the worker submit decision and the
  // owner publication decision. Every request has one.
  std::shared_ptr<execution::ControlGate> gate =
      std::make_shared<execution::ControlGate>();
  std::shared_ptr<RequestTable> table;
  std::shared_ptr<MailboxControl> mailbox;
  // Explicit low-priority designation for pressure victim eligibility. Zero
  // or absent designation never makes a session preemptible.
  std::atomic<bool> low_priority{false};
  std::atomic<std::uint32_t> pressure_priority{0};
  // Wakes the owner after the last reader reference drains. Weak so a handle
  // that outlives the engine can still be destroyed safely.
  std::weak_ptr<WakeSignal> wake;
};

// A fully admitted, dequeueable request. The prompt storage is normalized to
// its retained capacity so `byte_cost` reflects actual retained bytes.
struct Accepted {
  RequestId id = 0;
  RequestKey key{};
  std::vector<TokenId> prompt{};
  std::uint32_t max_new_tokens = 0;
  SamplingOptions sampling = SamplingOptions::greedy();
  std::uint64_t isolation_domain = 0;
  Deadline deadline{};
  std::uint64_t seed = 0;
  std::uint64_t byte_cost = 0;
  std::shared_ptr<RequestControl> control;
};

// Test-only admission observer. Called on the submitting thread with
// `entering == true` when a submit enters admission and `entering == false`
// when it leaves; never called while holding an ingress lock.
using AdmissionObserver = void (*)(void *context, bool entering) noexcept;

// Bounded admission. `accept` reserves a slot, a cancellation cell, an ID and
// the queued byte budget atomically under its mutex; `take` transfers the next
// record to the owner. The public `Engine::submit` delegates to `accept`.
class Ingress {
public:
  static Result<std::unique_ptr<Ingress>> create(EngineLimits limits);
  static Result<std::unique_ptr<Ingress>>
  create(EngineLimits limits, std::shared_ptr<IdSource> id_source);

  Result<RequestHandle> accept(RequestSpec spec);
  std::optional<Accepted> take();

  std::size_t queued_count() const noexcept;
  std::uint64_t queued_bytes() const noexcept;
  std::size_t cancel_cells() const noexcept;
  std::size_t outstanding_handles() const noexcept;

  std::shared_ptr<RequestTable> table() const noexcept { return table_; }

  void close() noexcept;
  bool closed() const noexcept;

  // Admission pause from the pressure governor. `accept` rechecks the flag
  // under the ingress mutex before assigning any ID and rejects with typed
  // backpressure; the owner rechecks it before allocating for a raced request.
  void set_pressure_pause(bool paused) noexcept;
  bool pressure_paused() const noexcept;

  // Wires the owner wake handle into each subsequently accepted request, so a
  // dropped reader can ask an idle owner to recycle the slot.
  void set_wake_signal(std::shared_ptr<WakeSignal> signal) noexcept;

  // Test seam: force the next storage allocation to fail and roll back.
  void set_fail_storage_for_test(bool fail) noexcept {
    fail_next_storage_ = fail;
  }

  // Test seam: observe submissions inside admission (entry and exit) without
  // holding the ingress mutex. Used by the concurrent stress fixture to prove
  // actual in-admission overlap and an in-progress submit across closure.
  void set_admission_hook_for_test(AdmissionObserver observer,
                                   void *context) noexcept {
    admission_observer_ = observer;
    admission_context_ = context;
  }

private:
  Ingress(EngineLimits limits, std::shared_ptr<RequestTable> table,
          std::shared_ptr<IdSource> id_source);

  std::uint64_t charge_bytes(const std::vector<TokenId> &prompt) const noexcept;

  mutable std::mutex mutex_;
  EngineLimits limits_;
  std::shared_ptr<RequestTable> table_;
  std::shared_ptr<IdSource> id_source_;
  std::deque<Accepted> queue_;
  std::uint64_t queued_bytes_ = 0;
  bool closed_ = false;
  std::atomic<bool> pressure_paused_{false};
  bool fail_next_storage_ = false;
  AdmissionObserver admission_observer_ = nullptr;
  void *admission_context_ = nullptr;
  std::weak_ptr<WakeSignal> wake_signal_;
};

// Test-only observation of the owner's actual commit or discard decision for
// one physical step. Fired on the owner thread after the decision is published
// and before the worker is retired. `context` is passed through unchanged.
struct OwnerDecisionObservation {
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  std::uint64_t epoch = 0;
  std::uint64_t cursor_before = 0;
  std::uint64_t cursor_after = 0;
  bool committed = false;
};
using OwnerDecisionObserver = void (*)(
    void *context, const OwnerDecisionObservation &observation) noexcept;
void set_owner_decision_observer_for_test(OwnerDecisionObserver observer,
                                          void *context) noexcept;

// Documented host-storage allowance constants (bytes) that form the static
// host baseline H reserved on the ledger before any pool is constructed. Each
// simultaneous copy is charged once: queued prompts, retained history, bounded
// mailbox tokens, per-slot control blocks, one immutable plan (tokens,
// positions and bounded overhead), the ledger tables and the bounded memory
// report buffers.
inline constexpr std::uint64_t kHostControlBlockBytes = 256;
// Conservative per-row allowance for the grant, allocation, publication and
// retirement tables; sized from the validated request slots so every live
// request root plus one transient candidate fits.
inline constexpr std::uint64_t kHostLedgerRowBytes = 128;
inline constexpr std::uint64_t host_ledger_grants(std::uint64_t slots) {
  return slots + 4;
}
inline constexpr std::uint64_t host_ledger_records(std::uint64_t slots) {
  return slots * 2 + 8;
}
// Report storage: the per-device backend MemoryTracker (allocation table,
// change log and counters) plus the worker's simultaneous report buffers: the
// retained load change batch, the in-flight reply batch, the raw attach
// buffer, the validated parse copy, the bounded model-path strings and a
// fixed allowance covering the report object across standard libraries.
inline constexpr std::uint64_t kHostReportObjectBytes = 256;
inline constexpr std::uint64_t kHostReportTableBytes =
    memory_tracker_storage_bytes() +
    3u * MemoryReport::kMaxChanges * sizeof(ellm_memory_change) +
    MemoryReport::kMaxChanges * sizeof(MemoryReport::Change) +
    2u * MemoryReport::kMaxPathBytes + kHostReportObjectBytes;
inline constexpr std::uint64_t kHostPlanOverheadBytes = 256;
// Confidence margin reserved with the owner-approved model load grant.
inline constexpr std::uint64_t kLoadMarginBytes = 256;

struct HostStorageBreakdown {
  std::uint64_t ingress_prompt_bytes = 0;
  std::uint64_t retained_history_bytes = 0;
  std::uint64_t mailbox_bytes = 0;
  std::uint64_t control_blocks_bytes = 0;
  std::uint64_t plan_storage_bytes = 0;
  std::uint64_t ledger_table_bytes = 0;
  std::uint64_t report_table_bytes = 0;
  std::uint64_t total = 0;
};

// Sizes the bounded host storage from validated limits and the query limit
// with checked arithmetic. Any overflow is resource_exhausted. The mailbox
// charge covers the actual TokenEvent ring cells plus the terminal cell per
// slot; the ledger table charge covers grants plus allocation, publication and
// retirement rows.
[[nodiscard]] Result<HostStorageBreakdown>
host_storage_breakdown(const EngineLimits &limits, std::uint32_t query_limit);

// Private construction seam for the engine until M2.06 publishes the portable
// embedding constructor. Binds a validated profile, a clock and a step source.
class EngineAccess {
public:
  static Result<std::unique_ptr<Engine>>
  start(EngineLimits limits, std::shared_ptr<Clock> clock,
        std::unique_ptr<StepSource> source);

  // The fence-backed device path. The same owner loop and commit decision run
  // for the scripted and real backends; only the transport differs.
  static Result<std::unique_ptr<Engine>>
  start_backend(EngineLimits limits, std::shared_ptr<Clock> clock,
                execution::BackendConfig config);

  // Portable embedding seam (M2.06). `create_unloaded` builds an engine that
  // owns no backend yet and retains its validated configuration and built-in
  // registry. `start_model` installs one started model binding into that
  // engine through the same startup path as `start_backend`, leaving the
  // engine unloaded and retryable when startup fails. The accessors expose the
  // embedding-owned state and the negotiated profile without leaking the
  // engine implementation.
  static Result<std::unique_ptr<Engine>>
  create_unloaded(EngineConfig config, BackendRegistry registry);
  [[nodiscard]] static const EngineConfig *
  embedding_config(const Engine &engine) noexcept;
  [[nodiscard]] static bool is_unloaded(const Engine &engine) noexcept;
  [[nodiscard]] static const BackendRegistry *
  embedding_registry(const Engine &engine) noexcept;
  [[nodiscard]] static Result<ModelHandle>
  start_model(Engine &engine, EngineLimits limits, std::shared_ptr<Clock> clock,
              execution::BackendConfig config, std::string lock_id,
              KvPrecision kv, bool retain_eos, std::uint32_t model_layers);
  [[nodiscard]] static std::optional<NegotiatedProfile>
  negotiated_profile(const Engine &engine) noexcept;

  // Internal stream stop handoff for the CLI stop-string renderer. Only the
  // CLI uses submit_stream; the public submit/poll/cancel API and ordinary
  // clients keep their M2.03 behavior. A stream request parks after each
  // published token until `acknowledge` supplies the matching epoch's stop
  // decision; at most one stream request may be outstanding per engine.
  [[nodiscard]] static Result<RequestHandle>
  submit_internal(Engine &engine, RequestSpec request, bool stream_handoff);
  [[nodiscard]] static Result<RequestHandle> submit_stream(Engine &engine,
                                                           RequestSpec request);
  [[nodiscard]] static Result<void> acknowledge(Engine &engine,
                                                RequestHandle &handle,
                                                std::uint64_t epoch, bool stop);

  // Bounded execution summary collected at owner commit and worker fence.
  struct ExecutionSummary {
    std::string backend_id;
    std::string lock_id;
    KvPrecision kv = KvPrecision::fp32;
    std::uint64_t dispatches = 0;
    std::uint64_t fenced_epochs = 0;
    std::uint64_t committed_epochs = 0;
    std::uint64_t terminal_count = 0;
    bool has_terminal = false;
    EndReason terminal_reason = EndReason::failed;
    StatusCode terminal_status = StatusCode::ok;
    std::uint32_t dispatches_while_unacknowledged = 0;
    std::uint32_t layers = 0;
    std::uint32_t negotiated_dtype = 0;
    bool has_final_telemetry = false;
    std::uint64_t live_handles = 0;
  };
  [[nodiscard]] static ExecutionSummary execution_summary(const Engine &engine);
  [[nodiscard]] static std::optional<TokenId>
  eos_token(const Engine &engine) noexcept;
  static void set_eos_policy_for_test(Engine &engine,
                                      bool retain_eos_id) noexcept;
  // Test-only phase clamp on the engine ledger's application byte limit.
  static void set_application_limit_for_test(Engine &engine,
                                             std::uint64_t limit) noexcept;

  // Test-only built-in registrar override for the public Engine::create. The
  // hook is process-global and returns the same typed Result as
  // register_builtins. Production leaves it unset; the injection seam stays
  // out of the public header.
  using BuiltinRegistrar = Result<void> (*)(BackendRegistry &);
  static void
  set_builtin_registrar_for_test(BuiltinRegistrar registrar) noexcept;
  [[nodiscard]] static BuiltinRegistrar builtin_registrar_for_test() noexcept;

  // Test seams. They observe the owner and the request table without changing
  // lifecycle behavior, so a regression can order a release against a truly
  // idle owner instead of racing a sleep.
  struct Residency {
    std::uint32_t live_slots = 0;
    std::uint32_t outstanding_clients = 0;
    std::uint32_t outstanding_leases = 0;
    std::size_t queued_count = 0;
    std::uint64_t queued_bytes = 0;
    // Resident bytes still charged for a quarantined physical prefix.
    std::uint64_t retained_bytes = 0;
  };

  static Residency residency(Engine &engine);

  // Coherent, read-only accounting snapshot of the engine's reservation
  // ledger. The scripted engine has no ledger and returns a zero snapshot.
  static LedgerSnapshot ledger_snapshot(const Engine &engine);

  // Test-only: the budget's currently charged resident bytes, including the
  // prepaid host metadata allowance. Used to prove the total charge equals
  // allowance + committed backend estimate.
  static std::uint64_t budget_resident_bytes(Engine &engine) noexcept;

  // Test-only: the budget's currently held temporary peak (including any
  // confidence margin) for an unresolved reservation.
  static std::uint64_t budget_reserved_peak_bytes(Engine &engine) noexcept;

  // Test-only observation: the physical slot, generation and the claimed
  // dispatch identity. The slot/generation are the admitted RequestKey;
  // `dispatch_epoch` and the cursor range are the command currently claimed for
  // this request (0 before the first claim). Published events carry their own
  // provenance, so this snapshot is only for control/pre-dispatch rows. It is
  // stable for the handle lifetime, so a trace can name the real plan even
  // after the slot is recycled.
  struct RequestTraceIdentity {
    std::uint64_t slot = 0;
    std::uint64_t generation = 0;
    std::uint64_t dispatch_epoch = 0;
    std::uint64_t dispatch_cursor_before = 0;
    std::uint64_t dispatch_cursor_after = 0;
  };
  static RequestTraceIdentity
  request_trace_identity(const RequestHandle &handle);

  // Transaction diagnostics used by the M2.03 engine/quarantine evidence.
  // They are observational only and never influence lifecycle behavior.
  struct Diagnostics {
    std::uint32_t dispatches_while_busy = 0;
    std::uint32_t duplicate_terminals = 0;
    std::uint32_t successful_restarts = 0;
    bool quarantined = false;
    StatusCode quarantine_status = StatusCode::ok;
    // Ledger reconciliation discrepancies since startup, and the true
    // allocated exposure recorded separately from bounded reservations.
    std::uint32_t ledger_violations = 0;
    std::uint64_t recorded_exposure_bytes = 0;
    bool admission_open = true;
  };

  static Diagnostics diagnostics(Engine &engine);

  // Test seam for the ordinary-drain proof: runs a plain backend drain and
  // reports whether any device lease was released. A plain drain never
  // authorizes release, so this must be false.
  static Result<bool> plain_drain(Engine &engine);

  // Test-only extension memory-report sample, taken on the worker thread while
  // the owner is idle (separate modeled and OS observation columns).
  static Result<ellm_memory_sample> backend_memory_sample(Engine &engine);

  // Pressure policy owner seams. The owner observes either an injected sample
  // or the installed sample source at each turn and bounded idle deadline.
  static Result<void> inject_pressure_sample(Engine &engine,
                                             PressureSample sample);
  static void
  set_pressure_sample_source(Engine &engine,
                             std::function<PressureSample()> source);
  struct PressureDiagnostics {
    bool configured = false;
    bool paused = false;
    std::uint64_t samples = 0;
    std::uint32_t preempted = 0;
    std::optional<RequestId> last_victim;
    bool no_victim = false;
    std::uint64_t reclaimed_bytes = 0;
    // Per remediation stage in kPressureRemediationOrder:
    // 0 none, 1 applied, 2 unavailable, 3 no victim.
    std::array<std::uint8_t, 4> stage_outcomes{};
  };
  static PressureDiagnostics pressure_diagnostics(Engine &engine);
  // Explicitly designates one live request as low priority for pressure
  // victim eligibility. Non-designated sessions are never victims.
  static Result<void> designate_low_priority(Engine &engine, RequestId id,
                                             std::uint32_t priority = 1);

  // Test-only backend telemetry snapshot, taken on the worker thread while the
  // owner is idle. It detects backend-side double releases and leaks that the
  // owner-side residency cannot see.
  static Result<ellm_telemetry> backend_telemetry(Engine &engine);
  // Last telemetry snapshot captured on the worker thread before its session
  // was released. Valid after a completed shutdown.
  static Result<ellm_telemetry> final_backend_telemetry(Engine &engine);
  static bool wait_owner_idle(Engine &engine,
                              std::chrono::milliseconds timeout);

  // Test-only independent observer of every logical terminal publication on
  // the owner thread, including requests whose client handle was detached.
  using TerminalObserver = void (*)(void *context, RequestId id,
                                    EndReason reason, StatusCode status);
  static void set_terminal_observer_for_test(Engine &engine,
                                             TerminalObserver observer,
                                             void *context) noexcept;

  // Test-only observer of submissions inside admission.
  static void set_admission_hook_for_test(Engine &engine,
                                          AdmissionObserver observer,
                                          void *context) noexcept;

  // Test-only lifecycle tracing used by the seeded replay.
  static void set_record_transitions(Engine &engine, bool enabled);
  static std::vector<TransitionRecord> take_transitions(Engine &engine);
};

} // namespace edgellm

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

#include <edgellm/engine.hpp>

#include <algorithm>
#include <atomic>
#include <limits>
#include <string>
#include <thread>
#include <utility>

#include "execution/completion.hpp"
#include "execution/device_worker.hpp"
#include "execution/plan.hpp"
#include "execution/reservation.hpp"
#include "model/checked_arith.hpp"
#include "runtime/engine_internal.hpp"
#include "state/sequence_cursor.hpp"
#include "state/sequence_state.hpp"

#include <common/abi_guard.hpp>

#include "mock/fault.hpp"

namespace edgellm {

TerminalEvent::TerminalEvent(RequestId id, EndReason reason,
                             StatusCode status) noexcept
    : id_(id), reason_(reason), status_(status) {}

TerminalEvent TerminalEvent::max_tokens(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::max_tokens, StatusCode::ok);
}

TerminalEvent TerminalEvent::eos(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::eos, StatusCode::ok);
}

TerminalEvent TerminalEvent::stop(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::stop, StatusCode::ok);
}

TerminalEvent TerminalEvent::cancelled(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::cancelled, StatusCode::cancelled);
}

TerminalEvent TerminalEvent::deadline(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::deadline, StatusCode::deadline_exceeded);
}

TerminalEvent TerminalEvent::slow_reader(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::slow_reader, StatusCode::backpressure);
}

TerminalEvent TerminalEvent::shutdown(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::shutdown, StatusCode::cancelled);
}

TerminalEvent TerminalEvent::failed(RequestId id, StatusCode status) noexcept {
  return TerminalEvent(id, EndReason::failed, status);
}

Result<RequestSpec> RequestSpec::from(std::vector<TokenId> prompt,
                                      std::uint32_t max_new_tokens,
                                      SamplingOptions sampling,
                                      std::uint64_t isolation_domain,
                                      Deadline deadline, std::uint64_t seed) {
  if (prompt.empty()) {
    return fail<RequestSpec>(
        Error(StatusCode::invalid_argument, "request: empty prompt"));
  }
  for (TokenId token : prompt) {
    if (token < 0) {
      return fail<RequestSpec>(
          Error(StatusCode::invalid_argument, "request: negative token id"));
    }
  }
  if (prompt.size() > std::numeric_limits<std::uint32_t>::max()) {
    return fail<RequestSpec>(
        Error(StatusCode::invalid_argument, "request: prompt length overflow"));
  }
  // The full retained history (prompt plus generated tokens) is stored in the
  // cursor as uint32_t counts; reject before it can wrap.
  const std::uint64_t history = static_cast<std::uint64_t>(prompt.size()) +
                                static_cast<std::uint64_t>(max_new_tokens);
  if (history > std::numeric_limits<std::uint32_t>::max()) {
    return fail<RequestSpec>(Error(StatusCode::invalid_argument,
                                   "request: history length overflow"));
  }

  RequestSpec spec;
  spec.prompt_ = std::move(prompt);
  spec.max_new_tokens_ = max_new_tokens;
  spec.sampling_ = std::move(sampling);
  spec.isolation_domain_ = isolation_domain;
  spec.deadline_ = deadline;
  spec.seed_ = seed;
  return ok(std::move(spec));
}

RequestHandle::RequestHandle(RequestHandle &&other) noexcept
    : id_(other.id_), control_(std::move(other.control_)) {
  other.id_ = 0;
}

RequestHandle &RequestHandle::operator=(RequestHandle &&other) noexcept {
  if (this != &other) {
    reset();
    id_ = other.id_;
    control_ = std::move(other.control_);
    other.id_ = 0;
  }
  return *this;
}

RequestHandle::~RequestHandle() { reset(); }

void RequestHandle::reset() noexcept {
  if (control_) {
    if (control_->gate) {
      std::lock_guard<std::mutex> lock(control_->gate->mutex);
      control_->gate->cancelled = true;
    }
    control_->cancel_requested.store(true, std::memory_order_release);
    // A live release can turn the slot recyclable or expose a pending
    // cancellation, so wake the owner after the table has recorded it. The
    // wake handle is weak: a handle that outlives the engine stays safe.
    if (control_->table->release_client(control_->key)) {
      if (auto wake = control_->wake.lock()) {
        wake->signal();
      }
    }
    control_.reset();
  }
  id_ = 0;
}

namespace {

std::atomic<OwnerDecisionObserver> g_owner_decision_observer{nullptr};
std::atomic<void *> g_owner_decision_context{nullptr};

void notify_owner_decision(std::uint64_t slot, std::uint64_t generation,
                           std::uint64_t epoch, std::uint64_t cursor_before,
                           std::uint64_t cursor_after,
                           bool committed) noexcept {
  const OwnerDecisionObserver observer =
      g_owner_decision_observer.load(std::memory_order_acquire);
  if (observer == nullptr) {
    return;
  }
  const OwnerDecisionObservation observation{
      slot, generation, epoch, cursor_before, cursor_after, committed};
  observer(g_owner_decision_context.load(std::memory_order_acquire),
           observation);
}

// External request IDs are process-wide. A retired ID must never address a
// request in a later engine, so default construction shares one checked
// counter; tests that exercise wrap or exhaustion inject their own.
std::shared_ptr<std::atomic<std::uint64_t>> process_id_counter() {
  static const auto counter = std::make_shared<std::atomic<std::uint64_t>>(1);
  return counter;
}

} // namespace

void set_owner_decision_observer_for_test(OwnerDecisionObserver observer,
                                          void *context) noexcept {
  if (observer == nullptr) {
    g_owner_decision_observer.store(nullptr, std::memory_order_release);
    g_owner_decision_context.store(nullptr, std::memory_order_release);
    return;
  }
  g_owner_decision_context.store(context, std::memory_order_release);
  g_owner_decision_observer.store(observer, std::memory_order_release);
}

IdSource::IdSource() : counter_(process_id_counter()) {}

IdSource::IdSource(std::shared_ptr<std::atomic<std::uint64_t>> counter)
    : counter_(std::move(counter)) {}

Result<RequestId> IdSource::next() {
  std::uint64_t expected = counter_->load(std::memory_order_relaxed);
  while (true) {
    if (expected == 0 ||
        expected >= std::numeric_limits<std::uint64_t>::max()) {
      return fail<RequestId>(
          Error(StatusCode::resource_exhausted, "request: id exhausted"));
    }
    if (counter_->compare_exchange_weak(expected, expected + 1,
                                        std::memory_order_relaxed)) {
      return ok(expected);
    }
  }
}

void IdSource::set_for_test(std::uint64_t value) noexcept {
  counter_->store(value, std::memory_order_relaxed);
}

Result<EngineLimits> EngineLimits::from(RawLimits raw) {
  if (raw.slots == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero slots"));
  }
  if (raw.ingress_count == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero ingress count"));
  }
  if (raw.ingress_bytes == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero ingress bytes"));
  }
  if (raw.mailbox_tokens == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero mailbox tokens"));
  }
  if (raw.max_prompt_tokens == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero max prompt tokens"));
  }
  if (raw.max_prompt_bytes == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero max prompt bytes"));
  }
  if (raw.context == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero context"));
  }
  if (raw.vocab_size == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero vocab size"));
  }

  const auto slots = static_cast<std::uint64_t>(raw.slots);
  const auto prompt_pool = detail::checked_mul(
      slots, static_cast<std::uint64_t>(raw.max_prompt_tokens),
      "limits: prompt pool");
  if (!prompt_pool) {
    return fail<EngineLimits>(prompt_pool.error());
  }
  const auto generated_pool =
      detail::checked_mul(slots, static_cast<std::uint64_t>(raw.max_new_tokens),
                          "limits: generated pool");
  if (!generated_pool) {
    return fail<EngineLimits>(generated_pool.error());
  }
  const auto token_cells =
      detail::checked_mul(slots, static_cast<std::uint64_t>(raw.mailbox_tokens),
                          "limits: token cells");
  if (!token_cells) {
    return fail<EngineLimits>(token_cells.error());
  }

  const auto min_prompt_bytes =
      detail::checked_mul(static_cast<std::uint64_t>(raw.max_prompt_tokens),
                          sizeof(TokenId), "limits: min prompt bytes");
  if (!min_prompt_bytes) {
    return fail<EngineLimits>(min_prompt_bytes.error());
  }
  if (raw.max_prompt_bytes < min_prompt_bytes.value()) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument,
              "limits: max prompt bytes below token capacity"));
  }
  if (raw.max_prompt_tokens > raw.context) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: prompt exceeds context"));
  }
  if (raw.max_new_tokens > raw.context) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: output exceeds context"));
  }

  EngineLimits limits;
  limits.slots_ = raw.slots;
  limits.ingress_count_ = raw.ingress_count;
  limits.ingress_bytes_ = raw.ingress_bytes;
  limits.mailbox_tokens_ = raw.mailbox_tokens;
  limits.max_prompt_tokens_ = raw.max_prompt_tokens;
  limits.max_prompt_bytes_ = raw.max_prompt_bytes;
  limits.max_new_tokens_ = raw.max_new_tokens;
  limits.context_ = raw.context;
  limits.vocab_size_ = raw.vocab_size;
  limits.seed_ = raw.seed;
  return ok(std::move(limits));
}

Ingress::Ingress(EngineLimits limits, std::shared_ptr<RequestTable> table,
                 std::shared_ptr<IdSource> id_source)
    : limits_(std::move(limits)), table_(std::move(table)),
      id_source_(std::move(id_source)) {}

Result<std::unique_ptr<Ingress>> Ingress::create(EngineLimits limits) {
  return create(std::move(limits), std::make_shared<IdSource>());
}

Result<std::unique_ptr<Ingress>>
Ingress::create(EngineLimits limits, std::shared_ptr<IdSource> id_source) {
  auto table = RequestTable::from(limits.slots());
  if (!table) {
    return fail<std::unique_ptr<Ingress>>(table.error());
  }
  return ok(std::unique_ptr<Ingress>(
      new Ingress(std::move(limits),
                  std::make_shared<RequestTable>(std::move(table.value())),
                  std::move(id_source))));
}

Result<RequestHandle> Ingress::accept(RequestSpec spec) {
  const AdmissionObserver admission_observer = admission_observer_;
  void *const admission_context = admission_context_;
  if (admission_observer != nullptr) {
    admission_observer(admission_context, true);
  }
  struct AdmissionExit {
    AdmissionObserver observer;
    void *context;
    ~AdmissionExit() {
      if (observer != nullptr) {
        observer(context, false);
      }
    }
  } admission_exit{admission_observer, admission_context};
  const std::vector<TokenId> &prompt = spec.prompt();
  if (prompt.size() > limits_.max_prompt_tokens()) {
    return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                     "ingress: prompt exceeds token cap"));
  }
  if (prompt.size() > limits_.context()) {
    return fail<RequestHandle>(
        Error(StatusCode::invalid_argument, "ingress: prompt exceeds context"));
  }
  for (TokenId token : prompt) {
    if (token < 0 ||
        static_cast<std::uint64_t>(token) >= limits_.vocab_size()) {
      return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                       "ingress: token out of vocabulary"));
    }
  }
  if (spec.max_new_tokens() > limits_.max_new_tokens()) {
    return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                     "ingress: output exceeds configured cap"));
  }
  if (spec.max_new_tokens() > 0 &&
      spec.max_new_tokens() - 1 > limits_.context() - prompt.size()) {
    return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                     "ingress: prompt plus output exceeds "
                                     "context"));
  }

  // Simulated storage allocation failure (injected before any shared mutation).
  if (fail_next_storage_) {
    fail_next_storage_ = false;
    return fail<RequestHandle>(Error(StatusCode::resource_exhausted,
                                     "ingress: storage allocation "
                                     "failed"));
  }

  // Normalize the caller's prompt into owned bounded storage and charge the
  // actual retained capacity.
  std::vector<TokenId> owned;
  owned.reserve(prompt.size());
  owned.insert(owned.end(), prompt.begin(), prompt.end());
  const std::uint64_t cost =
      static_cast<std::uint64_t>(owned.capacity()) * sizeof(TokenId);
  if (cost > limits_.max_prompt_bytes()) {
    return fail<RequestHandle>(Error(StatusCode::resource_exhausted,
                                     "ingress: prompt storage exceeds "
                                     "byte cap"));
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_) {
    return fail<RequestHandle>(Error(StatusCode::cancelled, "ingress: closed"));
  }
  if (pressure_paused_.load(std::memory_order_acquire)) {
    return fail<RequestHandle>(
        Error(StatusCode::backpressure, "ingress: admission paused"));
  }
  if (queue_.size() >= limits_.ingress_count()) {
    return fail<RequestHandle>(
        Error(StatusCode::backpressure, "ingress: command count full"));
  }
  if (cost > limits_.ingress_bytes() ||
      queued_bytes_ > limits_.ingress_bytes() - cost) {
    return fail<RequestHandle>(
        Error(StatusCode::backpressure, "ingress: byte budget full"));
  }

  auto id = id_source_->next();
  if (!id) {
    return fail<RequestHandle>(id.error());
  }
  auto key = table_->allocate(id.value());
  if (!key) {
    return fail<RequestHandle>(key.error());
  }

  auto control = std::make_shared<RequestControl>();
  control->id = id.value();
  control->key = key.value();
  if (auto epoch = table_->epoch_of(key.value()); epoch) {
    control->epoch = epoch.value();
  }
  control->table = table_;
  control->mailbox = std::make_shared<MailboxControl>(limits_.mailbox_tokens());
  control->wake = wake_signal_;

  Accepted accepted;
  accepted.id = id.value();
  accepted.key = key.value();
  accepted.prompt = std::move(owned);
  accepted.max_new_tokens = spec.max_new_tokens();
  accepted.sampling = spec.sampling();
  accepted.isolation_domain = spec.isolation_domain();
  accepted.deadline = spec.deadline();
  accepted.seed = spec.seed();
  accepted.byte_cost = cost;
  accepted.control = control;
  queue_.push_back(std::move(accepted));
  queued_bytes_ += cost;

  RequestHandle handle;
  handle.id_ = id.value();
  handle.control_ = std::move(control);
  return ok(std::move(handle));
}

std::optional<Accepted> Ingress::take() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (queue_.empty()) {
    return std::nullopt;
  }
  Accepted accepted = std::move(queue_.front());
  queue_.pop_front();
  queued_bytes_ -= accepted.byte_cost;
  return accepted;
}

std::size_t Ingress::queued_count() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return queue_.size();
}

std::uint64_t Ingress::queued_bytes() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return queued_bytes_;
}

std::size_t Ingress::cancel_cells() const noexcept {
  return table_->live_slots();
}

std::size_t Ingress::outstanding_handles() const noexcept {
  return table_->outstanding_clients();
}

void Ingress::close() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  closed_ = true;
}

bool Ingress::closed() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_;
}

void Ingress::set_pressure_pause(bool paused) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  pressure_paused_.store(paused, std::memory_order_release);
}

bool Ingress::pressure_paused() const noexcept {
  return pressure_paused_.load(std::memory_order_acquire);
}

void Ingress::set_wake_signal(std::shared_ptr<WakeSignal> signal) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  wake_signal_ = std::move(signal);
}

namespace {

TerminalEvent terminal_for(RequestId id, EndReason reason, StatusCode status) {
  switch (reason) {
  case EndReason::eos:
    return TerminalEvent::eos(id);
  case EndReason::stop:
    return TerminalEvent::stop(id);
  case EndReason::cancelled:
    return TerminalEvent::cancelled(id);
  case EndReason::deadline:
    return TerminalEvent::deadline(id);
  case EndReason::slow_reader:
    return TerminalEvent::slow_reader(id);
  case EndReason::shutdown:
    return TerminalEvent::shutdown(id);
  case EndReason::failed:
    return TerminalEvent::failed(id, status);
  case EndReason::max_tokens:
  default:
    return TerminalEvent::max_tokens(id);
  }
}

} // namespace

namespace {

// Shared owner wait state. Held strongly by the engine and weakly by request
// handles and the step source, so either can wake an idle owner without
// extending its lifetime.
struct OwnerWake {
  std::mutex mutex;
  std::condition_variable cv;
  bool work_pending = false;
  bool shutdown = false;
  // Observational: the owner is parked in its wait. Polled by tests; never
  // used to carry a wake notification, so it cannot steal a `notify_one`.
  std::atomic<bool> idle{false};
};

// The concrete lifetime-safe wake handle given to the clock and step source.
class OwnerWakeSignal final : public WakeSignal {
public:
  explicit OwnerWakeSignal(std::shared_ptr<OwnerWake> wake)
      : wake_(std::move(wake)) {}

  void signal() noexcept override {
    if (auto wake = wake_.lock()) {
      {
        std::lock_guard<std::mutex> lock(wake->mutex);
        wake->work_pending = true;
      }
      wake->cv.notify_one();
    }
  }

private:
  std::weak_ptr<OwnerWake> wake_;
};

} // namespace

struct EngineImpl {
  explicit EngineImpl(std::optional<EngineLimits> l) : limits(std::move(l)) {}
  EngineImpl() = default;

  enum class Lifecycle : std::uint8_t { unloaded, loaded, closing, drained };

  std::optional<EngineLimits> limits;
  std::atomic<Lifecycle> lifecycle{Lifecycle::loaded};
  // Embedding-created engines retain their validated configuration, built-in
  // registry and single model binding. Legacy EngineAccess::start and
  // start_backend engines begin directly in the loaded state without these.
  std::optional<EngineConfig> engine_config;
  std::optional<BackendRegistry> registry;
  std::optional<ModelHandle> binding;
  NegotiatedProfile negotiated_profile{};
  std::uint32_t negotiated_features = 0;
  bool has_negotiated_profile = false;
  std::string backend_id;
  std::uint32_t model_layers = 0;
  std::uint32_t negotiated_dtype = ELLM_DTYPE_UNSPECIFIED;
  std::shared_ptr<Clock> clock;
  std::unique_ptr<StepSource> source;
  std::unique_ptr<Ingress> ingress;
  std::shared_ptr<RequestTable> table;

  // One worker close that has not been acknowledged yet. `release_on_ack` is
  // the resident charge of the sequence being closed; it stays charged until
  // the worker confirms the physical release.
  struct DeferredClose {
    SequenceHandle sequence;
    std::optional<ChargeSet> release_on_ack;
  };

  struct RequestState {
    // Scripted source path.
    std::optional<execution::SequenceState> scripted;
    // Device path.
    std::optional<execution::SequenceState> device;
    bool device_launched = false;
    std::vector<TokenId> pending_prompt;
    SamplingOptions sampling = SamplingOptions::greedy();
    std::uint64_t seed = 0;
    std::optional<TokenId> eos;
    // Charge set of the request's current physical prefix.
    std::optional<ChargeSet> retained_charge;
    // Charge sets of worker-pinned or quarantined roots. They are released
    // only by verified teardown, together with `retained_charge`, because both
    // physical roots stay live.
    std::vector<ChargeSet> quarantine_charges;
    // The serial of the one physical command this request currently owns; a
    // control is bound to it so it can never abort another request's step.
    std::uint64_t device_serial = 0;
    // A sequence the worker refused to close; retried outside the step.
    std::vector<DeferredClose> deferred_closes;

    std::uint32_t max_new_tokens = 0;
    Deadline deadline = Deadline::max();
  };
  std::vector<RequestState> states;
  // Owner-only. Retain the exact reservation until its matching fence.
  std::optional<StepTicket> active_step;
  std::vector<std::shared_ptr<RequestControl>> controls;
  std::mutex controls_mutex;
  // Guards every `retained_charge` read and write, including the
  // RequestState reset in recycle_terminals. Leaf lock: never take an
  // ingress, table, budget or control lock while holding it.
  std::mutex charge_mutex;

  // Device transaction state. `worker` is null on the scripted path.
  std::unique_ptr<execution::DeviceWorker> worker;
  // Optional replay controller. When set, the owner and worker park at
  // deterministic boundaries instead of waiting on wall-clock time.
  std::shared_ptr<ReplayControl> replay;
  std::unique_ptr<execution::WriterSlot> writer;
  // Startup ledger and the static charges it owns: the host storage baseline
  // and the model weight allocation. Declared before the quarantine hold and
  // every charge set so all grants and charges are destroyed before the
  // ledger they reference.
  std::unique_ptr<Ledger> ledger;
  ChargeSet host_charge;
  ChargeSet weights_charge;
  // Compatibility diagnostics for the in-flight step grant: its resident
  // component and its held temporary+margin component. The ledger itself
  // carries the disjoint resident and pending balances.
  std::atomic<std::uint64_t> inflight_resident_part{0};
  std::atomic<std::uint64_t> inflight_peak_part{0};
  // Owner-thread only: physical release identities absorbed from worker
  // change reports, awaiting a matching retire proof.
  std::vector<AllocationId> released_allocations;
  // Owner-thread only: set by absorb_worker_changes when the latest reply
  // carried an invalid, malformed or misattributed change report.
  bool last_reply_violation = false;
  std::atomic<std::uint32_t> ledger_violations{0};
  std::atomic<std::uint64_t> recorded_exposure_bytes{0};
  std::atomic<bool> containment_requested{false};
  std::uint32_t owner_violations_seen = 0;
  // Pressure governor and owner-injected sample source.
  std::unique_ptr<BudgetGovernor> governor;
  mutable std::mutex pressure_mutex;
  std::optional<PressureSample> injected_pressure;
  std::function<PressureSample()> pressure_source;
  EngineAccess::PressureDiagnostics pressure_info;
  // Declared after the ledger and writer so the unresolved grant's
  // dependencies outlive it on destruction. One command can be quarantined at
  // a time; verified teardown rolls its grant back exactly once.
  std::optional<execution::QuarantinedStep> quarantined_step;
  std::unique_ptr<execution::CommandStream> commands;
  std::uint32_t query_limit = 0;
  std::optional<TokenId> eos;
  execution::EosPolicy eos_policy =
      execution::EosPolicy::terminate_without_emit;
  std::uint64_t host_storage = 0;

  // One preallocated stream stop-handoff cell keyed by the request,
  // generation and producing epoch. Guarded by `stream_mutex`: the owner
  // writes the token/deferred fields and a reader writes only the
  // acknowledgment fields. The owner never waits on this cell.
  struct StreamPark {
    bool reserved = false;
    bool active = false;
    RequestKey key{};
    RequestId id = 0;
    std::uint64_t epoch = 0;
    EventProvenance provenance{};
    std::optional<EndReason> deferred_reason;
    bool acknowledged = false;
    bool stop = false;
  };
  std::mutex stream_mutex;
  StreamPark stream;

  // Bounded execution summary counters collected at owner commit and worker
  // fence. Diagnostics only; they never influence lifecycle behavior.
  std::atomic<std::uint64_t> summary_dispatches{0};
  std::atomic<std::uint64_t> summary_fenced{0};
  std::atomic<std::uint64_t> summary_committed{0};
  std::atomic<std::uint64_t> summary_terminals{0};
  std::atomic<std::uint32_t> summary_dispatches_while_unacknowledged{0};
  std::atomic<std::uint32_t> summary_terminal_reason{0};
  std::atomic<std::uint32_t> summary_terminal_status{0};
  bool cleanup_verified = false;
  bool session_closed = false;
  bool worker_cleanup_pending = false;
  std::uint64_t cleanup_step_id = 0;
  std::uint64_t next_step_id = 1;
  std::uint64_t next_scripted_event = 1;

  std::atomic<bool> shutdown_requested{false};
  std::atomic<bool> abort_drain{false};
  std::atomic<bool> quarantined{false};
  std::atomic<StatusCode> quarantine_status{StatusCode::ok};
  std::atomic<std::uint32_t> dispatches_while_busy{0};
  std::atomic<std::uint32_t> duplicate_terminals{0};
  std::atomic<std::uint32_t> successful_restarts{0};

  // Per-engine test observer for logical terminal publication order.
  std::mutex terminal_observer_mutex;
  EngineAccess::TerminalObserver terminal_observer = nullptr;
  void *terminal_observer_context = nullptr;

  std::shared_ptr<OwnerWake> wake;
  std::shared_ptr<WakeSignal> wake_signal;

  std::mutex done_mutex;
  std::condition_variable done_cv;
  bool owner_done = false;

  std::jthread owner_thread;
};

namespace {

// Owner-side control publication is guarded for readers other than the owner:
// `submit` publishes a replacement control from the client thread, while the
// owner reads and clears the vector. Every access goes through these helpers
// so a replacement can never be observed half-installed or erased by cleanup.
std::shared_ptr<RequestControl> control_at(EngineImpl &impl, std::size_t slot) {
  std::lock_guard<std::mutex> lock(impl.controls_mutex);
  return impl.controls[slot];
}

void set_control(EngineImpl &impl, std::size_t slot,
                 std::shared_ptr<RequestControl> control) {
  std::lock_guard<std::mutex> lock(impl.controls_mutex);
  impl.controls[slot] = std::move(control);
}

// Stores the claimed step's identity as one snapshot. The owner is the only
// writer; the test-only trace seam reads it under the same mutex.
void record_dispatch_identity(RequestControl &control, std::uint64_t epoch,
                              std::uint64_t cursor_before,
                              std::uint64_t cursor_after) noexcept {
  std::lock_guard<std::mutex> lock(control.dispatch_mutex);
  control.dispatch_identity =
      DispatchIdentity{epoch, cursor_before, cursor_after};
}

// Stamps and publishes one terminal. A producing step passes its own
// provenance; a control terminal with no producing step leaves the default
// {0,0,0}, which the trace writer renders with the claimed dispatch identity.
void observe_replay(EngineImpl &impl,
                    const ReplayObservation &observation) noexcept {
  if (impl.replay) {
    impl.replay->observe(observation);
  }
}

void notify_terminal_observer(EngineImpl &impl, RequestId id, EndReason reason,
                              StatusCode status) noexcept {
  EngineAccess::TerminalObserver observer = nullptr;
  void *context = nullptr;
  {
    std::lock_guard<std::mutex> lock(impl.terminal_observer_mutex);
    observer = impl.terminal_observer;
    context = impl.terminal_observer_context;
  }
  if (observer != nullptr) {
    observer(context, id, reason, status);
  }
}

void publish_terminal(EngineImpl &impl, std::size_t slot, RequestId id,
                      EndReason reason, StatusCode status,
                      EventProvenance provenance = {}) {
  auto control = control_at(impl, slot);
  if (!control || !control->mailbox) {
    return;
  }
  auto &mailbox = control->mailbox;
  bool published = false;
  {
    std::lock_guard<std::mutex> lock(mailbox->mutex);
    TerminalEvent terminal = terminal_for(id, reason, status);
    terminal.set_provenance(provenance);
    if (mailbox->mailbox.finish(terminal)) {
      mailbox->cv.notify_all();
      ReplayObservation observation;
      observation.kind = ReplayObservationKind::terminal_published;
      observation.slot = control->key.slot;
      observation.generation = control->key.generation;
      observation.epoch = provenance.epoch;
      observation.reason = reason;
      observation.status = status;
      observe_replay(impl, observation);
      published = true;
    } else {
      // A second terminal is a protocol defect, never a second outcome.
      impl.duplicate_terminals.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (published) {
    impl.summary_terminals.fetch_add(1, std::memory_order_relaxed);
    impl.summary_terminal_reason.store(static_cast<std::uint32_t>(reason),
                                       std::memory_order_relaxed);
    impl.summary_terminal_status.store(static_cast<std::uint32_t>(status),
                                       std::memory_order_relaxed);
    notify_terminal_observer(impl, id, reason, status);
  }
}

// The provenance of the step named by a claimed ticket.
[[nodiscard]] EventProvenance provenance_of(const StepTicket &ticket) noexcept {
  return EventProvenance{ticket.epoch, ticket.prior_kv,
                         ticket.prior_kv + ticket.query_count};
}

// The single owner control decision shared by the scripted and device paths.
// It is a fenced `ControlCommit` from InFlight (one transition, one terminal,
// one lease release) or a `Fence` when a control already drained the request.
// It never makes a backend call and publishes at most one terminal.
void apply_owner_control(EngineImpl &impl, std::size_t slot, RequestId id,
                         const RequestKey &key, std::uint64_t epoch,
                         EndReason reason, StatusCode status) {
  auto phase = impl.table->phase_of(key);
  if (!phase) {
    return;
  }
  if (phase.value() == Phase::InFlight) {
    auto applied = impl.table->apply(
        key, Action{ActionKind::ControlCommit, epoch, reason});
    if (applied && applied.value().kind == EffectKind::PublishTerminal) {
      publish_terminal(impl, slot, id, reason, status);
    }
  } else if (phase.value() == Phase::Draining) {
    (void)impl.table->apply(key, Action{ActionKind::Fence, epoch, reason});
  }
}

// The scripted source has no backend batch or candidate; this adapter carries
// the already-sampled, fenced reply into the same owner control/reducer and
// publication ordering the device path uses.
struct ScriptedFence {
  std::uint32_t processed_count = 0;
  bool has_token = false;
  TokenId token = -1;
  bool finished = false;
  EndReason reason = EndReason::max_tokens;
  StatusCode error = StatusCode::ok;
};

[[nodiscard]] ScriptedFence
adapt_scripted_reply(const StepResult &result) noexcept {
  ScriptedFence fence;
  fence.processed_count = result.processed_count;
  fence.has_token = result.has_token;
  fence.token = result.token;
  fence.finished = result.finished;
  fence.reason = result.finish_reason;
  fence.error = result.error;
  return fence;
}

// Claim under the shutdown lock, but call the source only after unlocking.
std::optional<StepTicket> claim_runnable(EngineImpl &impl, std::size_t slot) {
  auto control = control_at(impl, slot);
  if (!control || impl.quarantined.load(std::memory_order_acquire)) {
    return std::nullopt;
  }
  const RequestKey key = control->key;
  auto phase = impl.table->phase_of(key);
  if (!phase || phase.value() != Phase::Runnable) {
    return std::nullopt;
  }
  const RequestId id = control->id;
  EngineImpl::RequestState &state = impl.states[slot];

  if (control->cancel_requested.load(std::memory_order_acquire)) {
    (void)impl.table->apply(
        key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
    publish_terminal(impl, slot, id, EndReason::cancelled,
                     StatusCode::cancelled);
    return std::nullopt;
  }
  if (state.deadline <= impl.clock->now()) {
    (void)impl.table->apply(
        key, Action{ActionKind::Deadline, 0, EndReason::deadline});
    publish_terminal(impl, slot, id, EndReason::deadline,
                     StatusCode::deadline_exceeded);
    return std::nullopt;
  }

  const Cursor &cursor = state.scripted->cursor();
  std::uint32_t query_count = 0;
  if (cursor.committed_kv < cursor.prompt_len) {
    query_count = cursor.prompt_len - cursor.committed_kv;
  } else {
    query_count = 1;
  }

  auto dispatch = impl.table->apply(
      key, Action{ActionKind::Dispatch, 0, EndReason::max_tokens});
  if (!dispatch)
    return std::nullopt;
  const StepTicket ticket{key, dispatch.value().epoch, cursor.committed_kv,
                          query_count, 0};
  record_dispatch_identity(*control, ticket.epoch, ticket.prior_kv,
                           ticket.prior_kv + ticket.query_count);
  return ticket;
}

void apply_result(EngineImpl &impl, const StepResult &result) {
  // An old epoch can arrive while the same slot is in flight again.
  const RequestKey key = result.key;
  if (!impl.active_step || impl.active_step->key != key ||
      impl.active_step->epoch != result.epoch)
    return;
  const StepTicket ticket = *impl.active_step;
  std::lock_guard<std::mutex> lock(impl.wake->mutex);
  auto control = control_at(impl, key.slot);
  if (!control || control->key.generation != key.generation) {
    return;
  }
  auto phase = impl.table->phase_of(key);
  if (!phase) {
    return;
  }
  const RequestId id = control->id;
  EngineImpl::RequestState &state = impl.states[key.slot];

  if (phase.value() != Phase::InFlight && phase.value() != Phase::Draining &&
      !is_terminal(phase.value())) {
    impl.active_step.reset();
    return;
  }

  const ScriptedFence reply = adapt_scripted_reply(result);
  const Cursor cursor = state.scripted->cursor();

  // Construct the equivalent validated, already-sampled reply. These checks
  // mirror what the shared decision will revalidate against the frozen batch.
  auto fail_scripted = [&](StatusCode status) {
    impl.active_step.reset();
    if (impl.table->apply(
            key, Action{ActionKind::Error, ticket.epoch, EndReason::failed})) {
      publish_terminal(impl, key.slot, id, EndReason::failed, status,
                       provenance_of(ticket));
    }
  };
  if (reply.processed_count != ticket.query_count ||
      cursor.committed_kv != ticket.prior_kv) {
    fail_scripted(StatusCode::internal_invariant);
    return;
  }
  std::vector<TokenId> tokens;
  if (auto copied = state.scripted->sequence().copy_history(
          ticket.prior_kv, ticket.query_count, tokens);
      !copied) {
    fail_scripted(copied.error().code());
    return;
  }
  const execution::EmitPolicy emit = reply.has_token
                                         ? execution::EmitPolicy::next_token
                                         : execution::EmitPolicy::none;
  const execution::StepIntent intent{ticket.key, ticket.epoch, ticket.prior_kv,
                                     ticket.query_count, emit};
  auto plan_result = execution::ExecutionPlan::from_scripted(
      intent, cursor, impl.limits->vocab_size(), impl.limits->context(),
      tokens);
  if (!plan_result) {
    fail_scripted(plan_result.error().code());
    return;
  }
  execution::ExecutionPlan plan = std::move(plan_result).value();

  const ellm_status operation_status = reply.error == StatusCode::ok
                                           ? ELLM_STATUS_OK
                                           : to_abi_status(reply.error);
  const std::uint32_t disposition = reply.error == StatusCode::ok
                                        ? ELLM_STATE_REPLACED
                                        : ELLM_STATE_PRESERVED;
  const std::uint32_t selection =
      reply.has_token ? ELLM_SELECTION_TOKEN : ELLM_SELECTION_NONE;
  auto adapted = ExecutionResult::from_scripted(
      ellm_request_key{ticket.key.slot, ticket.key.generation}, ticket.epoch,
      reply.processed_count, disposition, selection, reply.token,
      operation_status);
  if (!adapted) {
    fail_scripted(adapted.error().code());
    return;
  }

  // The scripted source has no backend event, so the engine creates the
  // equivalent fenced identity for its own one-command stream. The event is
  // engine-local and never crosses the backend ABI.
  auto claimed = impl.commands->claim(key, ticket.epoch);
  if (!claimed) {
    fail_scripted(claimed.error().code());
    return;
  }
  execution::CommandLease lease = std::move(claimed).value();
  const std::uint64_t event_value = impl.next_scripted_event++;
  const execution::EventHandle scripted_event{event_value == 0 ? 1
                                                               : event_value};
  (void)lease.observe(execution::Observation{
      execution::ObservationKind::Prepared, lease.serial(), ticket.epoch, {}});
  (void)lease.observe(
      execution::Observation{execution::ObservationKind::Accepted,
                             lease.serial(), ticket.epoch, scripted_event});
  (void)lease.observe(execution::Observation{execution::ObservationKind::Fence,
                                             lease.serial(), ticket.epoch,
                                             scripted_event});

  execution::CommitContext context;
  context.table = impl.table.get();
  context.lease = &lease;
  context.mailbox = &control->mailbox->mailbox;
  context.id = id;
  context.candidate = nullptr;
  context.scripted = true;
  context.shutdown = impl.wake->shutdown;
  context.cancel_requested =
      control->cancel_requested.load(std::memory_order_acquire);
  context.deadline_expired = state.deadline <= impl.clock->now();
  context.control_gate = control->gate.get();
  context.shutdown_flag = &impl.shutdown_requested;
  context.deadline = &state.deadline;
  context.clock = impl.clock.get();
  context.forced_terminal =
      reply.finished ? std::optional<EndReason>(reply.reason) : std::nullopt;

  // The same owner commit decision and mailbox publication ordering as the
  // device path: hold the mailbox lock across the capacity check, the final
  // reducer call and the noexcept publication, then unlock and notify.
  MailboxControl &mailbox = *control->mailbox;
  std::unique_lock<std::mutex> reader_lock(mailbox.mutex);
  auto prepared = state.scripted->apply_completion(
      plan, std::move(adapted).value(), context);
  if (!prepared) {
    reader_lock.unlock();
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::AbortCompletion,
                               lease.serial(), ticket.epoch, scripted_event});
    fail_scripted(prepared.error().code());
    return;
  }
  execution::PreparedPublication publication = std::move(prepared).value();
  const execution::PublicationKind kind = publication.kind();
  std::move(publication).publish();
  reader_lock.unlock();
  mailbox.cv.notify_all();

  const bool committed = kind == execution::PublicationKind::Tokens ||
                         kind == execution::PublicationKind::Overflow;
  (void)lease.observe(execution::Observation{
      committed ? execution::ObservationKind::Commit
                : execution::ObservationKind::AbortCompletion,
      lease.serial(), ticket.epoch, scripted_event});
  impl.active_step.reset();
}

void drain_ingress(EngineImpl &impl) {
  while (auto accepted = impl.ingress->take()) {
    const std::size_t slot = accepted->key.slot;
    if (impl.ingress->pressure_paused()) {
      // A submit that raced the pause flag already has an ID; the owner
      // rechecks before any allocation and rejects with typed backpressure.
      set_control(impl, slot, accepted->control);
      (void)impl.table->apply(
          accepted->key, Action{ActionKind::Quarantine, 0, EndReason::failed});
      publish_terminal(impl, slot, accepted->id, EndReason::failed,
                       StatusCode::backpressure);
      continue;
    }
    EngineImpl::RequestState &state = impl.states[slot];
    if (impl.worker) {
      // The device path defers physical launch until the first dispatch. The
      // prompt is retained as the owner-issued replay source and the request
      // is admitted to the table without any backend work.
      state.pending_prompt = std::move(accepted->prompt);
      state.sampling = accepted->sampling;
      state.seed = accepted->seed;
      state.eos = impl.eos;
      state.device.reset();
      state.device_launched = false;
      state.deferred_closes.clear();
    }
    state.max_new_tokens = accepted->max_new_tokens;
    state.deadline = accepted->deadline;
    set_control(impl, slot, accepted->control);
    if (!impl.worker) {
      // The scripted transport shares the owner commit decision: its retained
      // history and cursor live in the same `SequenceState` the device path
      // uses, with no device owner.
      auto sequence = Sequence::from_prompt(std::move(accepted->prompt));
      execution::SequenceSpec spec;
      spec.id = accepted->id;
      spec.sampling = accepted->sampling;
      spec.seed = accepted->seed;
      spec.eos = std::nullopt;
      spec.output_cap = accepted->max_new_tokens;
      spec.query_limit = impl.limits->max_prompt_tokens();
      spec.negotiated_features =
          ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING;
      spec.vocab_size = impl.limits->vocab_size();
      spec.scripted = true;
      auto scripted =
          sequence ? execution::SequenceState::from(std::move(sequence).value(),
                                                    std::move(spec))
                   : fail<execution::SequenceState>(sequence.error());
      if (!scripted) {
        (void)impl.table->apply(
            accepted->key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
        publish_terminal(impl, slot, accepted->id, EndReason::failed,
                         scripted.error().code());
        continue;
      }
      state.scripted = std::move(scripted).value();
    }

    if (accepted->max_new_tokens == 0) {
      (void)impl.table->apply(accepted->key, Action{ActionKind::ZeroOutput, 0,
                                                    EndReason::max_tokens});
      publish_terminal(impl, slot, accepted->id, EndReason::max_tokens,
                       StatusCode::ok);
    } else {
      (void)impl.table->apply(
          accepted->key, Action{ActionKind::Admit, 0, EndReason::max_tokens});
    }
  }
}

void process_controls(EngineImpl &impl, Deadline now) {
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase) {
      continue;
    }
    // Only phases with an owner decision pending answer a cancel or expiry.
    // A terminal request must not publish a second terminal, and a Draining
    // one already published its outcome and waits for the fence.
    switch (phase.value()) {
    case Phase::Runnable:
    case Phase::InFlight:
    case Phase::Preempted:
      break;
    default:
      continue;
    }
    const RequestId id = control->id;
    if (control->cancel_requested.load(std::memory_order_acquire)) {
      (void)impl.table->apply(
          control->key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
      publish_terminal(impl, slot, id, EndReason::cancelled,
                       StatusCode::cancelled);
      if (impl.worker && impl.states[slot].device_serial != 0) {
        impl.worker->set_control(execution::WorkerControl::cancel,
                                 impl.states[slot].device_serial);
      }
    } else if (impl.states[slot].deadline <= now) {
      (void)impl.table->apply(
          control->key, Action{ActionKind::Deadline, 0, EndReason::deadline});
      publish_terminal(impl, slot, id, EndReason::deadline,
                       StatusCode::deadline_exceeded);
      if (impl.worker && impl.states[slot].device_serial != 0) {
        impl.worker->set_control(execution::WorkerControl::deadline,
                                 impl.states[slot].device_serial);
      }
    }
  }
}

void clear_stream_park_locked(EngineImpl &impl, bool release_reservation);

// Recycle terminal slots whose client and device references have drained, and
// clear their owner-side state so the slot can be reused by a later admission.
void recycle_terminals(EngineImpl &impl) {
  if (impl.worker_cleanup_pending) {
    return;
  }
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || !is_terminal(phase.value())) {
      continue;
    }
    EngineImpl::RequestState &state = impl.states[slot];
    {
      std::lock_guard<std::mutex> charge_lock(impl.charge_mutex);
      if (!state.deferred_closes.empty() || state.retained_charge ||
          !state.quarantine_charges.empty()) {
        // A refused close still owns a physical sequence (and its charge). Do
        // not reset the state or recycle the slot until the worker acknowledges;
        // resetting here would leak the charge and destroy the deferred handle
        // on the owner thread.
        continue;
      }
    }

    // Hold the publication lock across both the recycle and the clear. The
    // table only frees the slot inside try_recycle, so a concurrent submit can
    // allocate the same slot but cannot publish its replacement until this
    // critical section ends. The identity check additionally refuses to erase
    // a successor installed by an earlier admission.
    std::lock_guard<std::mutex> lock(impl.controls_mutex);
    if (impl.controls[slot] != control) {
      continue;
    }
    auto recycled = impl.table->try_recycle(control->key);
    if (recycled && recycled.value()) {
      {
        std::lock_guard<std::mutex> stream_lock(impl.stream_mutex);
        if (impl.stream.reserved && impl.stream.key == control->key) {
          clear_stream_park_locked(impl, true);
        }
      }
      impl.controls[slot].reset();
      // The reset clears `retained_charge`; hold the charge lock so a
      // concurrent residency() scan never observes a half-cleared optional.
      std::lock_guard<std::mutex> charge_lock(impl.charge_mutex);
      impl.states[slot] = EngineImpl::RequestState{};
    }
  }
}

// ---------------------------------------------------------------------------
// Device transaction path. The owner issues one query at a time; the worker
// performs every physical call on its own thread. Ownership of the physical
// command stays on the worker until the owner acknowledges retirement.
// ---------------------------------------------------------------------------

void drain_all(EngineImpl &impl);

// In-flight compatibility counters: the ledger itself exposes disjoint
// resident and pending balances; these split the active grant's resident
// component so existing M2.03 diagnostics keep their meaning.
void clear_inflight(EngineImpl &impl) noexcept {
  impl.inflight_resident_part.store(0, std::memory_order_release);
  impl.inflight_peak_part.store(0, std::memory_order_release);
}

void set_inflight(EngineImpl &impl, const MemoryEstimate &estimate) {
  impl.inflight_resident_part.store(estimate.extra_resident_bytes,
                                    std::memory_order_release);
  const auto peak =
      detail::checked_add(estimate.extra_peak_temp_bytes,
                          estimate.confidence_margin, "engine: inflight peak");
  impl.inflight_peak_part.store(peak ? peak.value() : 0,
                                std::memory_order_release);
}

// Absorbs validated backend change reports from a worker reply. Physical
// release identities that match a ledger charge are remembered until a
// matching retire proof arrives; malformed ownership is a recorded violation.
void absorb_worker_changes(EngineImpl &impl,
                           const execution::WorkerReply &reply,
                           const ReplayCommandKey *reply_command = nullptr) {
  if (!impl.worker) {
    impl.last_reply_violation = false;
    return;
  }
  // The device owner identifies every handle reported by this session. It is
  // preserved across closure retries so a report emitted after the model was
  // released still validates against the still-open device rather than owner
  // zero.
  const std::uint32_t owner = impl.worker->device_owner();
  bool bad = !reply.changes_complete;
  for (const ellm_memory_change &change : reply.changes) {
    if (owner == 0 || ellm_handle_owner(change.subject) != owner ||
        change.generation == 0) {
      bad = true;
      continue;
    }
    if (impl.replay && (change.kind == ELLM_MEMORY_CHANGE_ALLOCATION ||
                        change.kind == ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE)) {
      ReplayObservation observation;
      observation.kind = change.kind == ELLM_MEMORY_CHANGE_ALLOCATION
                             ? ReplayObservationKind::allocation_acquired
                             : ReplayObservationKind::physical_release;
      observation.device = change.domain;
      observation.allocation = change.index;
      observation.allocation_generation = change.generation;
      observation.capacity_bytes = change.capacity_bytes;
      observation.allocation_class =
          static_cast<std::uint16_t>(change.class_id);
      observation.epoch = change.subject_serial;
      if (reply_command != nullptr) {
        observation.slot = reply_command->slot;
        observation.generation = reply_command->generation;
        observation.epoch = reply_command->epoch;
        observation.serial = reply_command->serial;
      }
      observe_replay(impl, observation);
    }
    if (change.kind == ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE && impl.ledger) {
      const AllocationId id{change.domain, change.arena, change.index,
                            change.generation};
      if (impl.ledger->allocation(id).has_value() &&
          std::find(impl.released_allocations.begin(),
                    impl.released_allocations.end(),
                    id) == impl.released_allocations.end() &&
          impl.released_allocations.size() < 256) {
        impl.released_allocations.push_back(id);
      }
    }
  }
  impl.last_reply_violation = bad;
  if (bad) {
    impl.ledger_violations.fetch_add(1, std::memory_order_acq_rel);
    impl.containment_requested.store(true, std::memory_order_release);
  }
}

bool consume_release(EngineImpl &impl, const AllocationId &id) {
  const auto it = std::find(impl.released_allocations.begin(),
                            impl.released_allocations.end(), id);
  if (it == impl.released_allocations.end()) {
    return false;
  }
  impl.released_allocations.erase(it);
  return true;
}

std::uint64_t charge_capacity(EngineImpl &impl, const ChargeSet &set) {
  if (!impl.ledger) {
    return 0;
  }
  std::uint64_t total = 0;
  for (const ChargeSet::Entry &entry : set.entries()) {
    const auto state = impl.ledger->allocation(entry.id);
    if (state) {
      total += state->capacity_bytes;
    }
  }
  return total;
}

// Retires one charge set and reclaims each entry only with a matching
// physical-release record or verified context destruction. A missing proof or
// a refused reclaim leaves the record retiring and charged, records a
// discrepancy and is retried by the verified-teardown sweep.
void reclaim_charge(EngineImpl &impl, ChargeSet &&set, bool context_destroyed) {
  if (!impl.ledger || set.empty()) {
    return;
  }
  std::vector<AllocationId> ids;
  ids.reserve(set.size());
  for (const ChargeSet::Entry &entry : set.entries()) {
    ids.push_back(entry.id);
  }
  impl.ledger->retire(std::move(set));
  for (const AllocationId &id : ids) {
    ReleaseClaims claims;
    if (context_destroyed) {
      claims = ReleaseClaims{false, true, false, true};
      (void)consume_release(impl, id);
    } else if (consume_release(impl, id)) {
      claims = ReleaseClaims{true, false, true, false};
    } else {
      impl.ledger_violations.fetch_add(1, std::memory_order_acq_rel);
      impl.containment_requested.store(true, std::memory_order_release);
      continue;
    }
    auto proof = ReleaseProof::from(id, claims);
    if (!proof) {
      impl.ledger_violations.fetch_add(1, std::memory_order_acq_rel);
      impl.containment_requested.store(true, std::memory_order_release);
      continue;
    }
    if (auto reclaimed = impl.ledger->reclaim(proof.value()); !reclaimed) {
      impl.ledger_violations.fetch_add(1, std::memory_order_acq_rel);
      impl.containment_requested.store(true, std::memory_order_release);
    }
  }
}

// True when every entry of `set` already has an absorbed physical-release
// record. Used to release a charge immediately on a successful close even
// while another request's worker cleanup is still pending.
bool has_release_proofs(EngineImpl &impl, const ChargeSet &set) {
  for (const ChargeSet::Entry &entry : set.entries()) {
    if (std::find(impl.released_allocations.begin(),
                  impl.released_allocations.end(),
                  entry.id) == impl.released_allocations.end()) {
      return false;
    }
  }
  return true;
}

// Verified teardown sweep: reclaims every retiring record whose references
// and leases reached zero under the context-destruction proof and reports any
// charge that still cannot be reclaimed.
void sweep_retiring_charges(EngineImpl &impl) {
  if (!impl.ledger) {
    return;
  }
  (void)impl.ledger->reclaim_retiring_on_teardown();
  if (impl.ledger->snapshot().retiring != 0) {
    impl.ledger_violations.fetch_add(1, std::memory_order_acq_rel);
    impl.containment_requested.store(true, std::memory_order_release);
  }
}

// Reclaims any retained worker charge whose every entry already carries an
// absorbed physical-release proof. Execution allocations are released by the
// worker's result close independently of the request's root close, so their
// charges return as soon as that release is reported instead of waiting for
// the root close to free the backend slot for reuse.
void reclaim_proven_worker_charges(EngineImpl &impl) {
  for (std::size_t slot = 0; slot < impl.states.size(); ++slot) {
    EngineImpl::RequestState &state = impl.states[slot];
    std::vector<ChargeSet> proven;
    {
      std::lock_guard<std::mutex> lock(impl.charge_mutex);
      auto &charges = state.quarantine_charges;
      auto it = charges.begin();
      while (it != charges.end()) {
        if (!it->empty() && has_release_proofs(impl, *it)) {
          proven.push_back(std::move(*it));
          it = charges.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (ChargeSet &set : proven) {
      reclaim_charge(impl, std::move(set), false);
    }
  }
}

// Waits for the next worker reply while still processing owner controls. A
// shutdown request drains the table once and tells the worker that the next
// serialized prepared-to-submit decision is lost; the wait never abandons an
// outstanding command, because only a real reply can resolve its lease.
execution::WorkerReply
wait_worker(EngineImpl &impl, const ReplayCommandKey *reply_command = nullptr) {
  bool drained = false;
  while (true) {
    if (!drained && impl.shutdown_requested.load(std::memory_order_acquire)) {
      drain_all(impl);
      impl.worker->set_control(execution::WorkerControl::shutdown, 0);
      drained = true;
    }
    auto reply =
        impl.worker->try_take_reply(impl.replay ? std::chrono::milliseconds(0)
                                                : std::chrono::milliseconds(2));
    if (reply) {
      execution::WorkerReply value = std::move(reply).value();
      if (impl.replay) {
        impl.replay->reply_consumed();
      }
      absorb_worker_changes(impl, value, reply_command);
      return value;
    }
    // Admit queued work and answer deadlines while the worker is busy. Neither
    // path performs a backend call, so an outstanding fence is never delayed.
    drain_ingress(impl);
    process_controls(impl, impl.clock->now());
    if (impl.replay) {
      impl.replay->checkpoint(ReplayPhase::owner_waiting_worker,
                              ReplayCommandKey{});
    }
  }
}

// Retires the model-weight charge and reclaims it under the verified
// context-destruction proof once the worker acknowledged both releases.
void settle_model_weights(EngineImpl &impl) {
  if (!impl.ledger) {
    return;
  }
  impl.ledger->retire(std::move(impl.weights_charge));
  sweep_retiring_charges(impl);
}

// Asks the worker to release the model and then the device on its own thread.
// Returns true only after the backend acknowledged both closures; a refused
// release keeps every model charge intact so the shutdown drain retries until
// closure or verified context destruction is confirmed.
bool confirm_session_closure(EngineImpl &impl) {
  if (impl.session_closed) {
    return true;
  }
  auto posted = impl.worker->post_close_session();
  if (!posted) {
    return false;
  }
  auto reply = wait_worker(impl);
  if (reply.kind != execution::WorkerReply::Kind::session_closed ||
      reply.status != StatusCode::ok) {
    return false;
  }
  impl.session_closed = true;
  settle_model_weights(impl);
  return true;
}

// Confirms model and device closure for a worker whose startup failed before
// an owner existed. A refused release keeps the session and its handles owned
// on the worker, so the same close command is retried until both closures are
// acknowledged or the bounded startup cleanup window is exhausted.
bool close_startup_session(execution::DeviceWorker &worker) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  for (int attempt = 0; attempt < 4096; ++attempt) {
    if (std::chrono::steady_clock::now() >= deadline) {
      break;
    }
    auto posted = worker.post_close_session();
    if (posted) {
      std::optional<execution::WorkerReply> reply;
      while (!reply && std::chrono::steady_clock::now() < deadline) {
        reply = worker.try_take_reply(std::chrono::milliseconds(10));
      }
      if (reply &&
          reply->kind == execution::WorkerReply::Kind::session_closed &&
          reply->status == StatusCode::ok) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

// Sends one retire/cleanup command and records a refused child close for
// retry. A refused cleanup keeps every pinned owner and its charge live and
// blocks the next dispatch until the worker acknowledges the child-first close.
bool retire_worker(EngineImpl &impl, std::uint64_t step_id, bool commit) {
  if (!impl.worker->post_decide(step_id, commit)) {
    impl.worker_cleanup_pending = true;
    impl.cleanup_step_id = step_id;
    return false;
  }
  auto reply = wait_worker(impl);
  reclaim_proven_worker_charges(impl);
  if (reply.kind == execution::WorkerReply::Kind::retired) {
    impl.worker_cleanup_pending = false;
    return true;
  }
  impl.worker_cleanup_pending = true;
  impl.cleanup_step_id = step_id;
  return false;
}

bool retry_worker_cleanup(EngineImpl &impl) {
  if (!impl.worker_cleanup_pending) {
    return true;
  }
  if (!impl.worker->post_decide(impl.cleanup_step_id, false)) {
    return false;
  }
  auto reply = wait_worker(impl);
  reclaim_proven_worker_charges(impl);
  if (reply.kind == execution::WorkerReply::Kind::retired) {
    impl.worker_cleanup_pending = false;
    return true;
  }
  return false;
}

// Releases a staged but never-submitted batch on the worker. No possible
// transfer has happened, so an abort is safe; a refused or unavailable
// acknowledgment is retained for the owner's cleanup retry.
bool abort_staged(EngineImpl &impl, std::uint64_t step_id) {
  if (!impl.worker->post_abort(step_id)) {
    impl.worker_cleanup_pending = true;
    impl.cleanup_step_id = step_id;
    return false;
  }
  auto reply = wait_worker(impl);
  if (reply.kind == execution::WorkerReply::Kind::retired) {
    impl.worker_cleanup_pending = false;
    return true;
  }
  impl.worker_cleanup_pending = true;
  impl.cleanup_step_id = step_id;
  return false;
}

bool finish_worker_cleanup(EngineImpl &impl) {
  if (impl.worker_cleanup_pending) {
    return retry_worker_cleanup(impl);
  }
  if (!impl.worker->post_abort(0)) {
    return false;
  }
  auto reply = wait_worker(impl);
  reclaim_proven_worker_charges(impl);
  if (reply.kind == execution::WorkerReply::Kind::retired) {
    return true;
  }
  impl.worker_cleanup_pending = true;
  impl.cleanup_step_id = 0;
  return false;
}

// A failed pre-submit step releases the device lease without submitting.
void fail_device_step(EngineImpl &impl, std::size_t slot,
                      const StepTicket &ticket, StatusCode status) {
  auto control = control_at(impl, slot);
  if (!control) {
    return;
  }
  auto phase = impl.table->phase_of(ticket.key);
  if (!phase) {
    return;
  }
  if (phase.value() == Phase::InFlight) {
    auto applied = impl.table->apply(
        ticket.key, Action{ActionKind::Error, ticket.epoch, EndReason::failed});
    if (applied) {
      publish_terminal(impl, slot, control->id, EndReason::failed, status,
                       provenance_of(ticket));
    }
  } else if (phase.value() == Phase::Draining) {
    (void)impl.table->apply(
        ticket.key, Action{ActionKind::Fence, ticket.epoch, EndReason::failed});
  }
}

void close_if_terminal(EngineImpl &impl, std::size_t slot);

// Idempotent quarantine sweep. It closes ingress, disables claims, gives every
// still-live request one failure terminal (unless a control already won) and
// releases a terminated launched request's source and charge. It is safe to
// call again after a submit that raced the initial quarantine.
void quarantine_sweep(EngineImpl &impl) {
  const StatusCode status =
      impl.quarantine_status.load(std::memory_order_acquire);
  impl.ingress->close();
  impl.worker->set_control(execution::WorkerControl::shutdown, 0);
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto effects = impl.table->apply(
        control->key, Action{ActionKind::Quarantine, 0, EndReason::failed});
    if (effects && effects.value().kind == EffectKind::PublishTerminal) {
      publish_terminal(impl, slot, control->id, EndReason::failed, status);
    }
  }
  // A launched waiting request that this sweep terminated keeps its physical
  // source; return it (and its charge) now. The draining command stays pinned
  // for verified teardown.
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    close_if_terminal(impl, slot);
  }
}

void enter_quarantine(EngineImpl &impl, StatusCode status) {
  bool expected = false;
  if (!impl.quarantined.compare_exchange_strong(expected, true,
                                                std::memory_order_acq_rel)) {
    return;
  }
  impl.quarantine_status.store(status, std::memory_order_release);
  quarantine_sweep(impl);
}

void retire_draining(EngineImpl &impl) {
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || phase.value() != Phase::Draining) {
      continue;
    }
    (void)impl.table->apply(control->key, Action{ActionKind::TeardownVerified,
                                                 0, EndReason::failed});
    EngineImpl::RequestState &state = impl.states[slot];
    std::optional<ChargeSet> retained;
    std::vector<ChargeSet> quarantined;
    {
      std::lock_guard<std::mutex> lock(impl.charge_mutex);
      retained = std::move(state.retained_charge);
      state.retained_charge.reset();
      quarantined = std::move(state.quarantine_charges);
      state.quarantine_charges.clear();
    }
    // Verified teardown destroyed both the source and the candidate roots, so
    // both resident charges can finally be returned with context proof.
    if (retained) {
      reclaim_charge(impl, std::move(*retained), true);
    }
    for (ChargeSet &set : quarantined) {
      reclaim_charge(impl, std::move(set), true);
    }
  }
}

// Moves the live grant and any owner-returned metadata or destination into the
// single quarantine hold. Called from every unproven owner exit before
// enter_quarantine; nothing is released or closed here.
void hold_quarantine(EngineImpl &impl, std::size_t slot,
                     execution::StepReservation &reservation,
                     std::optional<execution::ExecutionPlan> plan,
                     std::optional<SequenceHandle> candidate) {
  execution::QuarantinedStep hold;
  hold.slot = slot;
  if (reservation.active()) {
    hold.reservation = std::move(reservation);
  }
  hold.plan = std::move(plan);
  hold.candidate = std::move(candidate);
  std::lock_guard<std::mutex> lock(impl.charge_mutex);
  if (!impl.quarantined_step) {
    impl.quarantined_step = std::move(hold);
    return;
  }
  // One physical command can be unresolved at a time while admission is
  // closed; retain any additional returned owner rather than releasing it.
  if (!impl.quarantined_step->reservation && hold.reservation) {
    impl.quarantined_step->reservation = std::move(hold.reservation);
  }
  if (!impl.quarantined_step->plan && hold.plan) {
    impl.quarantined_step->plan = std::move(hold.plan);
  }
  if (!impl.quarantined_step->candidate && hold.candidate) {
    impl.quarantined_step->candidate = std::move(hold.candidate);
  }
}

// Keeps one checked resident charge charged until worker cleanup or physical
// close succeeds. The slot's quarantine_charge field is the generic retained
// worker-pinned charge: it is released only when the worker has no pending
// cleanup and no deferred close (or after verified teardown).
void retain_worker_charge(EngineImpl &impl, std::size_t slot,
                          std::optional<ChargeSet> charge) {
  if (!charge) {
    return;
  }
  std::lock_guard<std::mutex> lock(impl.charge_mutex);
  impl.states[slot].quarantine_charges.push_back(std::move(*charge));
}

// Routes one sequence close to the worker. `release_on_ack` (the resident
// charge of the sequence being closed) is returned only after the worker
// confirms the physical release; on backpressure or refusal it travels with
// the deferred handle. Returns true when the close was acknowledged.
bool route_close(EngineImpl &impl, std::size_t slot,
                 std::optional<SequenceHandle> sequence,
                 std::optional<ChargeSet> release_on_ack = std::nullopt) {
  // A moved-from or already-released handle needs no worker round trip; posting
  // an empty close would otherwise wait for a reply that never comes.
  if (!sequence || !*sequence) {
    if (release_on_ack) {
      if (impl.worker_cleanup_pending &&
          !has_release_proofs(impl, *release_on_ack)) {
        retain_worker_charge(impl, slot, std::move(release_on_ack));
      } else {
        reclaim_charge(impl, std::move(*release_on_ack), false);
      }
    }
    return true;
  }
  EngineImpl::RequestState &state = impl.states[slot];
  if (!impl.worker->post_close(*sequence)) {
    state.deferred_closes.push_back(EngineImpl::DeferredClose{
        std::move(*sequence), std::move(release_on_ack)});
    return false;
  }
  auto reply = wait_worker(impl);
  if (reply.kind != execution::WorkerReply::Kind::closed) {
    if (reply.refused) {
      state.deferred_closes.push_back(EngineImpl::DeferredClose{
          std::move(*reply.refused), std::move(release_on_ack)});
    } else {
      retain_worker_charge(impl, slot, std::move(release_on_ack));
    }
    return false;
  }
  if (release_on_ack) {
    if (impl.worker_cleanup_pending &&
        !has_release_proofs(impl, *release_on_ack)) {
      retain_worker_charge(impl, slot, std::move(release_on_ack));
    } else {
      reclaim_charge(impl, std::move(*release_on_ack), false);
    }
  }
  return true;
}

void retry_deferred_closes(EngineImpl &impl, std::size_t slot) {
  EngineImpl::RequestState &state = impl.states[slot];
  if (state.deferred_closes.empty()) {
    return;
  }
  std::vector<EngineImpl::DeferredClose> pending =
      std::move(state.deferred_closes);
  state.deferred_closes.clear();
  for (auto &entry : pending) {
    std::optional<SequenceHandle> sequence = std::move(entry.sequence);
    route_close(impl, slot, std::move(sequence),
                std::move(entry.release_on_ack));
  }
}

// Every terminal request routes its current sequence back to the worker for
// close; recycling or slot reuse waits until that close is acknowledged.
void close_if_terminal(EngineImpl &impl, std::size_t slot) {
  auto control = control_at(impl, slot);
  if (!control) {
    return;
  }
  auto phase = impl.table->phase_of(control->key);
  if (!phase || !is_terminal(phase.value())) {
    return;
  }
  EngineImpl::RequestState &state = impl.states[slot];
  if (state.device) {
    route_close(impl, slot, state.device->take_owner());
  }
  retry_deferred_closes(impl, slot);
  // The physical prefix is gone once every close was acknowledged; only then
  // is its resident charge returned. A refused close keeps the charge, and a
  // slot with anything deferred is never recycled.
  if (state.deferred_closes.empty() && !impl.worker_cleanup_pending) {
    std::optional<ChargeSet> retained;
    std::vector<ChargeSet> quarantined;
    {
      std::lock_guard<std::mutex> lock(impl.charge_mutex);
      retained = std::move(state.retained_charge);
      state.retained_charge.reset();
      quarantined = std::move(state.quarantine_charges);
      state.quarantine_charges.clear();
    }
    if (retained) {
      reclaim_charge(impl, std::move(*retained), false);
    }
    for (ChargeSet &set : quarantined) {
      reclaim_charge(impl, std::move(set), false);
    }
  }
}

// Clears the stream stop-handoff cell. The caller holds stream_mutex.
void clear_stream_park_locked(EngineImpl &impl, bool release_reservation) {
  impl.stream.active = false;
  impl.stream.acknowledged = false;
  impl.stream.stop = false;
  impl.stream.deferred_reason.reset();
  if (release_reservation) {
    impl.stream.reserved = false;
    impl.stream.key = RequestKey{};
    impl.stream.id = 0;
    impl.stream.epoch = 0;
  }
}

// True while the request owns a stream stop-handoff cell the owner has not
// consumed yet. A parked request may neither dispatch nor replay.
bool stream_park_blocks_request(EngineImpl &impl, const RequestKey &key) {
  std::lock_guard<std::mutex> lock(impl.stream_mutex);
  return impl.stream.active && impl.stream.key == key;
}

// Consumes one stream stop-handoff decision on the owner thread. Returns true
// when the owner made progress and should run another turn. The owner never
// waits on the cell: a park without an acknowledgment simply yields no work.
bool settle_stream_park(EngineImpl &impl) {
  struct Snapshot {
    bool active = false;
    bool acknowledged = false;
    bool stop = false;
    RequestKey key{};
    RequestId id = 0;
    std::uint64_t epoch = 0;
    EventProvenance provenance{};
    std::optional<EndReason> deferred;
  };
  Snapshot snapshot;
  {
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    if (!impl.stream.active) {
      return false;
    }
    snapshot.active = true;
    snapshot.acknowledged = impl.stream.acknowledged;
    snapshot.stop = impl.stream.stop;
    snapshot.key = impl.stream.key;
    snapshot.id = impl.stream.id;
    snapshot.epoch = impl.stream.epoch;
    snapshot.provenance = impl.stream.provenance;
    snapshot.deferred = impl.stream.deferred_reason;
  }
  (void)snapshot.active;
  (void)snapshot.epoch;
  const std::size_t slot = snapshot.key.slot;
  auto control = slot < impl.controls.size()
                     ? control_at(impl, slot)
                     : std::shared_ptr<RequestControl>{};
  auto phase = impl.table->phase_of(snapshot.key);
  const bool live = control && phase && control->key == snapshot.key &&
                    control->id == snapshot.id && !is_terminal(phase.value());
  if (!live) {
    // A control (cancel, deadline, detach, shutdown) or a failure already
    // terminated the request. Consume the cell so later acknowledgments are
    // stale and the one-cell reservation is released.
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    clear_stream_park_locked(impl, true);
    return true;
  }
  if (!snapshot.acknowledged) {
    return false;
  }
  if (snapshot.stop || snapshot.deferred.has_value()) {
    const EndReason reason =
        snapshot.stop ? EndReason::stop : *snapshot.deferred;
    const Result<Effects> applied =
        impl.table->apply(snapshot.key, Action{ActionKind::Cancel, 0, reason});
    if (applied) {
      publish_terminal(impl, slot, snapshot.id, reason, StatusCode::ok,
                       snapshot.provenance);
    }
    {
      std::lock_guard<std::mutex> lock(impl.stream_mutex);
      clear_stream_park_locked(impl, true);
    }
    close_if_terminal(impl, slot);
    return true;
  }
  // A plain acknowledgment allows the next forward; the one-cell reservation
  // stays with this request until it terminates. A preempted request resumes
  // through its replay path.
  {
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    clear_stream_park_locked(impl, false);
  }
  return true;
}

void close_all_sequences(EngineImpl &impl) {
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    EngineImpl::RequestState &state = impl.states[slot];
    std::optional<SequenceHandle> owner;
    if (state.device) {
      owner = state.device->take_owner();
    }
    route_close(impl, slot, std::move(owner));
    retry_deferred_closes(impl, slot);
  }
}

bool preempt_session(EngineImpl &impl, std::size_t slot, bool &acked,
                     std::uint64_t &reclaimed) {
  auto control = control_at(impl, slot);
  if (!control) {
    return false;
  }
  auto phase = impl.table->phase_of(control->key);
  if (!phase || phase.value() != Phase::Runnable) {
    return false;
  }
  EngineImpl::RequestState &state = impl.states[slot];
  if (!state.device || state.device_serial != 0 ||
      !state.deferred_closes.empty() || !impl.worker) {
    return false;
  }
  auto detached = state.device->preempt(*impl.table, control->key);
  if (!detached) {
    return false;
  }
  std::optional<ChargeSet> charge;
  {
    std::lock_guard<std::mutex> lock(impl.charge_mutex);
    charge = std::move(state.retained_charge);
    state.retained_charge.reset();
  }
  const std::uint64_t capacity = charge ? charge_capacity(impl, *charge) : 0;
  // Retire the detached root through the Task 5 close path: the charge is
  // reclaimed only after the worker acknowledges the physical release.
  acked =
      route_close(impl, slot, std::move(detached).value(), std::move(charge));
  reclaimed = acked ? capacity : 0;
  return true;
}

// Owner-side pressure observation: samples one reading, applies the governor
// decision to ingress admission, records unavailable remediation stages and
// preempts at most one eligible low-priority victim. Never holds the pressure
// lock across a worker wait.
void observe_pressure(EngineImpl &impl) {
  if (!impl.governor || impl.quarantined.load(std::memory_order_acquire) ||
      impl.shutdown_requested.load(std::memory_order_acquire)) {
    return;
  }
  std::optional<PressureSample> sample;
  std::function<PressureSample()> source;
  {
    std::lock_guard<std::mutex> lock(impl.pressure_mutex);
    if (impl.injected_pressure) {
      sample = *impl.injected_pressure;
      impl.injected_pressure.reset();
    } else {
      source = impl.pressure_source;
    }
  }
  if (!sample && source) {
    sample = source();
  }
  if (!sample) {
    return;
  }
  std::vector<PressureVictim> victims;
  std::vector<std::size_t> victim_slots;
  const bool quarantine = impl.quarantined.load(std::memory_order_acquire);
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control || !control->low_priority.load(std::memory_order_acquire)) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || is_terminal(phase.value()) || phase.value() == Phase::Free) {
      continue;
    }
    EngineImpl::RequestState &state = impl.states[slot];
    PressureVictim victim;
    victim.low_priority = true;
    victim.fenced_runnable =
        phase.value() == Phase::Runnable && state.device_serial == 0;
    victim.has_retained_history =
        state.device.has_value() && state.device->cursor().history_len > 0;
    victim.pending_close = !state.deferred_closes.empty();
    victim.quarantined = quarantine;
    victim.priority =
        control->pressure_priority.load(std::memory_order_acquire);
    victim.age = std::numeric_limits<std::uint64_t>::max() - control->id;
    victims.push_back(victim);
    victim_slots.push_back(slot);
  }
  const PressureDecision decision = impl.governor->observe(*sample, victims);
  impl.ingress->set_pressure_pause(decision.paused);
  std::array<std::uint8_t, 4> stages{};
  bool preempted = false;
  bool no_victim = false;
  std::optional<RequestId> victim_id;
  std::uint64_t reclaimed = 0;
  if (decision.paused) {
    // Optional overlap/speculation, idle scratch trimming and the prefix cache
    // are not present in this build; record each as unavailable before
    // considering a fenced low-priority victim.
    stages[0] = 2;
    stages[1] = 2;
    stages[2] = 2;
    if (decision.victim) {
      const std::size_t slot = victim_slots[*decision.victim];
      bool acked = false;
      std::uint64_t bytes = 0;
      if (preempt_session(impl, slot, acked, bytes)) {
        preempted = true;
        stages[3] = 1;
        auto control = control_at(impl, slot);
        if (control) {
          victim_id = control->id;
        }
        reclaimed = bytes;
      } else {
        no_victim = true;
        stages[3] = 3;
      }
    } else {
      no_victim = true;
      stages[3] = 3;
    }
  }
  std::lock_guard<std::mutex> lock(impl.pressure_mutex);
  impl.pressure_info.configured = true;
  impl.pressure_info.paused = decision.paused;
  ++impl.pressure_info.samples;
  if (preempted) {
    ++impl.pressure_info.preempted;
  }
  if (victim_id) {
    impl.pressure_info.last_victim = victim_id;
  }
  impl.pressure_info.no_victim = no_victim;
  impl.pressure_info.reclaimed_bytes += reclaimed;
  impl.pressure_info.stage_outcomes = stages;
}

bool launch_device(EngineImpl &impl, std::size_t slot) {
  EngineImpl::RequestState &state = impl.states[slot];
  auto control = control_at(impl, slot);
  if (!control) {
    return false;
  }
  auto source_posted = impl.worker->post_create_source(0);
  execution::WorkerReply reply =
      source_posted ? wait_worker(impl) : execution::WorkerReply{};
  if (!source_posted || reply.kind != execution::WorkerReply::Kind::source ||
      !reply.source) {
    // Admission already reserved the slot; fail it through the reducer.
    if (impl.table->apply(control->key, Action{ActionKind::Cancel, 0,
                                               EndReason::cancelled})) {
      publish_terminal(impl, slot, control->id, EndReason::failed,
                       StatusCode::resource_exhausted);
    }
    return false;
  }
  auto sequence = Sequence::from_prompt(std::move(state.pending_prompt));
  if (!sequence) {
    if (impl.table->apply(control->key, Action{ActionKind::Cancel, 0,
                                               EndReason::cancelled})) {
      publish_terminal(impl, slot, control->id, EndReason::failed,
                       sequence.error().code());
    }
    return false;
  }
  execution::SequenceSpec spec;
  spec.id = control->id;
  spec.sampling = state.sampling;
  spec.seed = state.seed;
  spec.eos = state.eos;
  spec.eos_policy = impl.eos_policy;
  spec.output_cap = state.max_new_tokens;
  spec.query_limit = impl.query_limit;
  spec.negotiated_features = impl.worker->negotiated_features();
  spec.vocab_size = impl.limits->vocab_size();
  spec.owner = std::move(reply.source).value();
  auto device = execution::SequenceState::from(std::move(sequence).value(),
                                               std::move(spec));
  if (!device) {
    if (impl.table->apply(control->key, Action{ActionKind::Cancel, 0,
                                               EndReason::cancelled})) {
      publish_terminal(impl, slot, control->id, EndReason::failed,
                       device.error().code());
    }
    return false;
  }
  state.device = std::move(device).value();
  state.device_launched = true;
  state.pending_prompt.clear();
  return true;
}

bool launch_replay(EngineImpl &impl, std::size_t slot) {
  EngineImpl::RequestState &state = impl.states[slot];
  auto control = control_at(impl, slot);
  if (!control || !state.device) {
    return false;
  }
  auto source_posted = impl.worker->post_create_source(0);
  execution::WorkerReply reply =
      source_posted ? wait_worker(impl) : execution::WorkerReply{};
  if (!source_posted || reply.kind != execution::WorkerReply::Kind::source ||
      !reply.source) {
    enter_quarantine(impl, StatusCode::resource_exhausted);
    return false;
  }
  auto replayed = state.device->begin_replay(std::move(reply.source).value(),
                                             *impl.table, control->key);
  if (!replayed) {
    enter_quarantine(impl, replayed.error().code());
    return false;
  }
  // A real replay was admitted on fresh storage. Fatal device loss never
  // reaches this path, so the counter distinguishes recovery from quarantine.
  impl.successful_restarts.fetch_add(1, std::memory_order_relaxed);
  return true;
}

struct StepChargeOutcome {
  bool violation = false;
  // Resident charges for the step's root allocations (KV, retained pool).
  std::optional<ChargeSet> charge;
  // Resident charges for execution allocations still live at publication;
  // released independently when the worker reports their physical release.
  std::optional<ChargeSet> execution_charge;
  std::uint64_t exposure_bytes = 0;
};

// Validates the backend's fenced change report against the approved grant
// components and materializes the KV root charge through the owned grant.
// HOST allocations are covered by the static host baseline; EXECUTION
// allocations are bounded by the temporary component and, when still live at
// publication, become a separate resident charge held until the worker
// reports their physical release; KV allocations are the resident charge and
// must belong to the candidate, name the active step epoch, fit the approved
// resident component and consume at most the granted slots.
StepChargeOutcome materialize_step(EngineImpl &impl,
                                   execution::StepReservation &reservation,
                                   const execution::WorkerReply &reply,
                                   ellm_handle candidate_handle,
                                   std::uint64_t step_epoch,
                                   bool reply_violation) {
  StepChargeOutcome out;
  if (!impl.ledger) {
    return out;
  }
  const MemoryEstimate &estimate = reservation.estimate();
  if (!reply.changes_complete || reply_violation) {
    out.violation = true;
    return out;
  }
  std::vector<AllocationFact> facts;
  struct ReportedAllocation {
    AllocationId id{};
    ellm_handle subject = ELLM_HANDLE_INVALID;
    std::uint64_t serial = 0;
    std::uint32_t class_id = 0;
    std::uint64_t capacity_bytes = 0;
    bool released = false;
  };
  std::vector<ReportedAllocation> reported;
  reported.reserve(reply.changes.size());
  std::uint64_t resident_bytes = 0;
  std::uint64_t execution_bytes = 0;
  std::uint64_t host_bytes = 0;
  std::uint64_t kv_facts = 0;
  bool has_kv = false;
  const auto add_checked = [](std::uint64_t &target, std::uint64_t value) {
    const auto sum =
        detail::checked_add(target, value, "engine: step allocation bytes");
    if (!sum) {
      return false;
    }
    target = sum.value();
    return true;
  };
  const auto id_of = [](const ellm_memory_change &change) {
    return AllocationId{change.domain, change.arena, change.index,
                        change.generation};
  };
  // The report is ordered by ascending serial. Every physical release must
  // match a preceding allocation record in this same reply — same backing
  // identity, subject, class and capacity — before it can drop a charge; a
  // release is applied only after its allocation was accepted in order, so a
  // forged or stale release can never refund a live execution buffer.
  for (const ellm_memory_change &change : reply.changes) {
    if (change.kind == ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE) {
      ReportedAllocation *matched = nullptr;
      for (ReportedAllocation &entry : reported) {
        if (entry.id == id_of(change) && !entry.released &&
            entry.serial < change.serial) {
          matched = &entry;
          break;
        }
      }
      if (matched == nullptr || matched->subject != change.subject ||
          matched->class_id != change.class_id ||
          matched->capacity_bytes != change.capacity_bytes) {
        out.violation = true;
        out.exposure_bytes =
            change.class_id == ELLM_MEMORY_CLASS_EXECUTION ||
                    (matched != nullptr &&
                     matched->class_id == ELLM_MEMORY_CLASS_EXECUTION)
                ? execution_bytes
                : resident_bytes;
        return out;
      }
      matched->released = true;
      continue;
    }
    if (change.kind != ELLM_MEMORY_CHANGE_ALLOCATION) {
      continue;
    }
    switch (change.class_id) {
    case ELLM_MEMORY_CLASS_KV: {
      // A reply that does not return the candidate handle (for example a
      // completed error without a result) still owns the KV allocation made
      // for this step's private destination; the report is scoped to this
      // command, so only a returned candidate must match its subject. The
      // allocation's subject serial must name the active step epoch: a stale
      // report must never authorize publication.
      if (change.subject_serial != step_epoch ||
          (candidate_handle != ELLM_HANDLE_INVALID &&
           change.subject != candidate_handle) ||
          kv_facts >= estimate.required_free_slots) {
        out.violation = true;
        return out;
      }
      if (!add_checked(resident_bytes, change.capacity_bytes) ||
          resident_bytes > estimate.extra_resident_bytes) {
        out.violation = true;
        out.exposure_bytes = resident_bytes;
        return out;
      }
      ++kv_facts;
      has_kv = true;
      facts.push_back(AllocationFact{id_of(change), AllocationClass::kv,
                                     change.capacity_bytes});
      reported.push_back(ReportedAllocation{id_of(change), change.subject,
                                            change.serial, change.class_id,
                                            change.capacity_bytes, false});
      break;
    }
    case ELLM_MEMORY_CLASS_EXECUTION: {
      if (change.subject_serial != step_epoch ||
          !add_checked(execution_bytes, change.capacity_bytes) ||
          execution_bytes > estimate.extra_peak_temp_bytes) {
        out.violation = true;
        out.exposure_bytes = execution_bytes;
        return out;
      }
      reported.push_back(ReportedAllocation{id_of(change), change.subject,
                                            change.serial, change.class_id,
                                            change.capacity_bytes, false});
      break;
    }
    case ELLM_MEMORY_CLASS_HOST:
      // Host plan/control metadata is covered by the static baseline H. A
      // reply claiming more host growth than the whole baseline is rejected.
      if (!add_checked(host_bytes, change.capacity_bytes) ||
          host_bytes > impl.host_storage) {
        out.violation = true;
        out.exposure_bytes = host_bytes;
        return out;
      }
      reported.push_back(ReportedAllocation{id_of(change), change.subject,
                                            change.serial, change.class_id,
                                            change.capacity_bytes, false});
      break;
    case ELLM_MEMORY_CLASS_ALLOCATOR_RETAINED:
      // Retained allocator capacity is charged once as resident bytes against
      // the approved resident estimate; it does not transfer a private slot.
      if (!add_checked(resident_bytes, change.capacity_bytes) ||
          resident_bytes > estimate.extra_resident_bytes) {
        out.violation = true;
        out.exposure_bytes = resident_bytes;
        return out;
      }
      facts.push_back(AllocationFact{id_of(change),
                                     AllocationClass::allocator_retained,
                                     change.capacity_bytes});
      reported.push_back(ReportedAllocation{id_of(change), change.subject,
                                            change.serial, change.class_id,
                                            change.capacity_bytes, false});
      break;
    default:
      out.violation = true;
      return out;
    }
  }
  if (!has_kv || facts.empty()) {
    // Every accepted dense step materializes its candidate KV root; a reply
    // without that fact is a reconciliation violation, never an empty charge.
    out.violation = true;
    out.exposure_bytes = resident_bytes;
    return out;
  }
  // Execution buffers still live at publication are materialized as resident
  // X charges: they stay charged until the worker reports their physical
  // release, never refunded while the result allocation remains live. A
  // verified same-reply release above keeps its allocation out of the charge.
  std::vector<AllocationId> execution_ids;
  for (const ReportedAllocation &entry : reported) {
    if (entry.class_id != ELLM_MEMORY_CLASS_EXECUTION || entry.released) {
      continue;
    }
    facts.push_back(AllocationFact{entry.id, AllocationClass::execution,
                                   entry.capacity_bytes});
    execution_ids.push_back(entry.id);
  }
  auto prepared = impl.ledger->prepare(
      reservation.grant(),
      std::span<const AllocationFact>(facts.data(), facts.size()));
  if (!prepared) {
    out.violation = true;
    out.exposure_bytes = resident_bytes;
    return out;
  }
  ChargeSet published = prepared.value().publish();
  if (!execution_ids.empty()) {
    ChargeSet execution;
    if (impl.ledger->split_charge(
            published, execution,
            std::span<const AllocationId>(execution_ids.data(),
                                          execution_ids.size()))) {
      out.execution_charge = std::move(execution);
    }
  }
  out.charge = std::move(published);
  clear_inflight(impl);
  (void)reservation.commit();
  return out;
}

// Records a ledger reconciliation discrepancy and enters containment with no
// emission: the unresolved grant and both roots stay held for verified
// teardown, and the true exposure is recorded separately.
void hold_violation(EngineImpl &impl, std::size_t slot,
                    execution::StepReservation &reservation,
                    std::optional<execution::ExecutionPlan> plan,
                    std::optional<SequenceHandle> candidate,
                    std::uint64_t exposure_bytes, bool count_violation = true) {
  if (count_violation) {
    impl.ledger_violations.fetch_add(1, std::memory_order_acq_rel);
  }
  if (exposure_bytes != 0) {
    impl.recorded_exposure_bytes.fetch_add(exposure_bytes,
                                           std::memory_order_acq_rel);
  }
  hold_quarantine(impl, slot, reservation, std::move(plan),
                  std::move(candidate));
  enter_quarantine(impl, StatusCode::internal_invariant);
}

// Applies one fenced device step. Returns after the worker acknowledged the
// retire, or immediately after entering quarantine (the worker then pins the
// physical command until verified teardown).
void run_device_step(EngineImpl &impl, std::size_t slot,
                     const StepTicket &ticket, execution::StepQuery query) {
  EngineImpl::RequestState &state = impl.states[slot];
  auto control = control_at(impl, slot);
  if (!control || !state.device) {
    return;
  }
  const std::uint64_t step_id = impl.next_step_id++;

  // Drop any binding left by a previous step before staging a new command.
  impl.worker->clear_control();

  execution::StageRequest stage;
  stage.step_id = step_id;
  stage.intent =
      execution::StepIntent{ticket.key, ticket.epoch, ticket.prior_kv,
                            ticket.query_count, query.emit};
  stage.cursor = state.device->cursor();
  stage.source = state.device->owner_handle();
  stage.tokens = std::move(query.tokens);
  auto posted = impl.worker->post_stage(std::move(stage));
  if (!posted) {
    fail_device_step(impl, slot, ticket, StatusCode::resource_exhausted);
    return;
  }
  execution::WorkerReply staged = wait_worker(impl);
  if (staged.kind != execution::WorkerReply::Kind::staged) {
    fail_device_step(impl, slot, ticket,
                     staged.status == StatusCode::ok
                         ? StatusCode::internal_invariant
                         : staged.status);
    return;
  }
  if (!staged.changes_complete || impl.last_reply_violation) {
    // A failed or malformed change report on the staged reply is a
    // reconciliation violation. Abort the staged command and enter containment
    // before any advance can submit or publish a token; never let the later
    // advance reply overwrite the violation flag.
    (void)abort_staged(impl, step_id);
    enter_quarantine(impl, StatusCode::internal_invariant);
    return;
  }

  // The prepaid host metadata allowance was charged once in start_backend and
  // is not part of the backend's physical estimate, so the estimate is charged
  // as reported. Subtracting the allowance here would under-charge by up to
  // that allowance on every step.
  MemoryEstimate estimate = staged.estimate;
  auto acquired =
      execution::StepReservation::acquire(*impl.ledger, estimate, *impl.writer);
  if (!acquired) {
    fail_device_step(impl, slot, ticket, acquired.error().code());
    (void)abort_staged(impl, step_id);
    return;
  }
  execution::StepReservation reservation = std::move(acquired).value();
  set_inflight(impl, estimate);

  auto claimed = impl.commands->claim(ticket.key, ticket.epoch);
  if (!claimed) {
    reservation.rollback();
    clear_inflight(impl);
    fail_device_step(impl, slot, ticket, claimed.error().code());
    (void)abort_staged(impl, step_id);
    return;
  }
  execution::CommandLease lease = std::move(claimed).value();
  state.device_serial = lease.serial();
  struct SerialReset {
    EngineImpl &impl;
    std::size_t slot;
    ~SerialReset() {
      impl.states[slot].device_serial = 0;
      impl.worker->clear_control();
    }
  } serial_reset{impl, slot};
  (void)serial_reset;
  const execution::Observation prepared_observation{
      execution::ObservationKind::Prepared, lease.serial(), ticket.epoch, {}};
  if (!lease.observe(prepared_observation)) {
    // No submit was attempted, so the claim owns no physical command. Resolve
    // the one-command stream explicitly instead of leaving it live.
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::RejectedNoWork,
                               lease.serial(),
                               ticket.epoch,
                               {}});
    reservation.rollback();
    clear_inflight(impl);
    fail_device_step(impl, slot, ticket, StatusCode::internal_invariant);
    (void)abort_staged(impl, step_id);
    return;
  }
  if (impl.replay) {
    ReplayObservation observation;
    observation.kind = ReplayObservationKind::command_leased;
    observation.slot = ticket.key.slot;
    observation.generation = ticket.key.generation;
    observation.epoch = ticket.epoch;
    observation.serial = lease.serial();
    observe_replay(impl, observation);
  }
  const auto emit_no_work = [&]() {
    if (!impl.replay) {
      return;
    }
    ReplayObservation observation;
    observation.kind = ReplayObservationKind::command_no_work;
    observation.slot = ticket.key.slot;
    observation.generation = ticket.key.generation;
    observation.epoch = ticket.epoch;
    observation.serial = lease.serial();
    observation.status = StatusCode::ok;
    observe_replay(impl, observation);
  };

  // Snapshot the owner controls for the serialized prepared-to-submit decision
  // on the worker. No backend call is made while this snapshot is taken.
  execution::WorkerControl control_kind = execution::WorkerControl::none;
  if (impl.shutdown_requested.load(std::memory_order_acquire)) {
    control_kind = execution::WorkerControl::shutdown;
  } else if (control->cancel_requested.load(std::memory_order_acquire)) {
    control_kind = execution::WorkerControl::cancel;
  } else if (state.deadline <= impl.clock->now()) {
    control_kind = execution::WorkerControl::deadline;
  }
  impl.worker->set_control(control_kind, lease.serial());

  auto advance_posted = impl.worker->post_advance(execution::AdvanceRequest{
      step_id, lease.serial(), impl.worker->negotiated_features(), estimate,
      control->gate, state.deadline, impl.clock.get(), &impl.shutdown_requested,
      impl.replay.get()});
  if (!advance_posted) {
    // The advance never reached the worker: proven no work. Resolve the claim
    // before failing so a successor can use the stream.
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::RejectedNoWork,
                               lease.serial(),
                               ticket.epoch,
                               {}});
    emit_no_work();
    reservation.rollback();
    clear_inflight(impl);
    fail_device_step(impl, slot, ticket, StatusCode::resource_exhausted);
    (void)abort_staged(impl, step_id);
    return;
  }
  const ReplayCommandKey reply_command{ticket.key.slot, ticket.key.generation,
                                       ticket.epoch, lease.serial()};
  execution::WorkerReply reply = wait_worker(impl, &reply_command);
  const bool reply_violation = impl.last_reply_violation;

  const auto retire = [&](bool commit) {
    return retire_worker(impl, step_id, commit);
  };
  const auto finish_control = [&](execution::WorkerControl kind, bool pinned) {
    const execution::ObservationKind observation =
        kind == execution::WorkerControl::shutdown
            ? execution::ObservationKind::Shutdown
        : kind == execution::WorkerControl::deadline
            ? execution::ObservationKind::Deadline
            : execution::ObservationKind::Cancel;
    (void)lease.observe(
        execution::Observation{observation, lease.serial(), ticket.epoch, {}});
    emit_no_work();
    const EndReason reason =
        kind == execution::WorkerControl::shutdown   ? EndReason::shutdown
        : kind == execution::WorkerControl::deadline ? EndReason::deadline
                                                     : EndReason::cancelled;
    const StatusCode status =
        reason == EndReason::shutdown   ? StatusCode::cancelled
        : reason == EndReason::deadline ? StatusCode::deadline_exceeded
                                        : StatusCode::cancelled;
    apply_owner_control(impl, slot, control->id, ticket.key, ticket.epoch,
                        reason, status);
    // Pre-submit control: no resident allocation was materialized. Refund the
    // unused balance once and retain any pinned children for close.
    (void)pinned;
    reservation.rollback();
    clear_inflight(impl);
    retire(false);
  };

  if (reply.kind == execution::WorkerReply::Kind::aborted) {
    finish_control(reply.fenced.control, reply.fenced.pinned);
    close_if_terminal(impl, slot);
    return;
  }
  if (reply.kind != execution::WorkerReply::Kind::fenced) {
    // The worker failed without classifying the command (a typed local error or
    // an exception after possible transfer). Nothing proves the write did not
    // happen, so fail closed: quarantine, keep both roots, the full grant and
    // the metadata, and never retire or roll back. A lease destroyed here must
    // not leave a reusable serial; the quarantine keeps admission closed.
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::Unproven,
                               lease.serial(),
                               ticket.epoch,
                               {}});
    hold_quarantine(impl, slot, reservation, std::nullopt, std::nullopt);
    enter_quarantine(impl, reply.status == StatusCode::ok
                               ? StatusCode::internal_invariant
                               : reply.status);
    return;
  }

  execution::FencedReply &fenced = reply.fenced;
  if (fenced.submission == execution::SubmissionKind::none) {
    // A local reserve/prepare/adopt failure never transferred the command.
    // Observe the proven no-work outcome so the one-command serial stream is
    // resolved, then keep the charge if the worker retained a pinned handle
    // that retire cleanup must close.
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::RejectedNoWork,
                               lease.serial(),
                               ticket.epoch,
                               {}});
    emit_no_work();
    (void)fenced.pinned;
    reservation.rollback();
    clear_inflight(impl);
    fail_device_step(impl, slot, ticket,
                     fenced.status == StatusCode::ok
                         ? StatusCode::internal_invariant
                         : fenced.status);
    retire(false);
    close_if_terminal(impl, slot);
    return;
  }
  if (fenced.submission == execution::SubmissionKind::rejected) {
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::RejectedNoWork,
                               lease.serial(),
                               ticket.epoch,
                               {}});
    emit_no_work();
    (void)fenced.pinned;
    reservation.rollback();
    clear_inflight(impl);
    fail_device_step(impl, slot, ticket, fenced.status);
    retire(false);
    close_if_terminal(impl, slot);
    return;
  }
  if (fenced.submission == execution::SubmissionKind::unproven ||
      fenced.submission == execution::SubmissionKind::device_lost) {
    // Bind the accepted event first when the worker produced one; the lease
    // state machine requires a submitted command before it can name a device
    // loss. A bad or missing event still quarantines as unproven.
    bool accepted_event = false;
    if (fenced.event.value != 0) {
      auto accepted_phase = lease.observe(
          execution::Observation{execution::ObservationKind::Accepted,
                                 lease.serial(), ticket.epoch, fenced.event});
      accepted_event = accepted_phase &&
                       accepted_phase.value() == execution::Phase::Submitted;
    }
    const execution::ObservationKind outcome =
        accepted_event &&
                fenced.submission == execution::SubmissionKind::device_lost
            ? execution::ObservationKind::DeviceLost
            : execution::ObservationKind::Unproven;
    (void)lease.observe(execution::Observation{outcome, lease.serial(),
                                               ticket.epoch, fenced.event});
    // The physical write may exist. Keep the source charge and hold the full
    // grant (resident, peak, margin and writer) plus any returned owners;
    // verified teardown releases everything once.
    hold_quarantine(impl, slot, reservation, std::move(fenced.plan),
                    std::move(fenced.candidate));
    enter_quarantine(impl, fenced.status == StatusCode::device_lost
                               ? StatusCode::device_lost
                               : StatusCode::internal_invariant);
    return;
  }

  // Accepted: bind the event and require a real fence before any decision.
  const execution::Observation accepted{execution::ObservationKind::Accepted,
                                        lease.serial(), ticket.epoch,
                                        fenced.event};
  auto accepted_phase = lease.observe(accepted);
  if (!accepted_phase ||
      accepted_phase.value() != execution::Phase::Submitted) {
    // A malformed, foreign or missing event cannot prove the physical identity
    // of a possible write. Quarantine instead of releasing anything; never
    // close the returned candidate before teardown is proven.
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::Unproven,
                               lease.serial(),
                               ticket.epoch,
                               {}});
    hold_quarantine(impl, slot, reservation, std::move(fenced.plan),
                    std::move(fenced.candidate));
    enter_quarantine(impl, StatusCode::internal_invariant);
    return;
  }
  const execution::Observation fence{execution::ObservationKind::Fence,
                                     lease.serial(), ticket.epoch,
                                     fenced.event};
  auto fence_phase = lease.observe(fence);
  if (!fence_phase || fence_phase.value() != execution::Phase::Completed) {
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::Unproven,
                               lease.serial(), ticket.epoch, fenced.event});
    hold_quarantine(impl, slot, reservation, std::move(fenced.plan),
                    std::move(fenced.candidate));
    enter_quarantine(impl, StatusCode::internal_invariant);
    return;
  }
  impl.summary_fenced.fetch_add(1, std::memory_order_relaxed);
  if (impl.replay) {
    ReplayObservation observation;
    observation.kind = ReplayObservationKind::command_fenced;
    observation.slot = ticket.key.slot;
    observation.generation = ticket.key.generation;
    observation.epoch = ticket.epoch;
    observation.serial = lease.serial();
    for (const ellm_memory_change &change : reply.changes) {
      if (change.kind == ELLM_MEMORY_CHANGE_ALLOCATION &&
          change.class_id == ELLM_MEMORY_CLASS_KV) {
        observation.device = change.domain;
        observation.allocation = change.index;
        observation.allocation_generation = change.generation;
        observation.capacity_bytes = change.capacity_bytes;
        observation.allocation_class =
            static_cast<std::uint16_t>(change.class_id);
        break;
      }
    }
    observe_replay(impl, observation);
  }

  // Validate the backend's memory-report changes against the approved grant
  // before any publication. A missing record, unauthorized allocation or
  // growth past the approved component enters containment without emission.
  const ellm_handle candidate_raw = (fenced.candidate && *fenced.candidate)
                                        ? fenced.candidate->get()
                                        : ELLM_HANDLE_INVALID;
  StepChargeOutcome charge_out = materialize_step(
      impl, reservation, reply, candidate_raw, ticket.epoch, reply_violation);
  if (charge_out.violation) {
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::AbortCompletion,
                               lease.serial(), ticket.epoch, fenced.event});
    notify_owner_decision(ticket.key.slot, ticket.key.generation, ticket.epoch,
                          ticket.prior_kv, ticket.prior_kv + ticket.query_count,
                          false);
    if (impl.replay) {
      const Cursor cursor = state.device->cursor();
      ReplayObservation observation;
      observation.kind = ReplayObservationKind::step_decision;
      observation.slot = ticket.key.slot;
      observation.generation = ticket.key.generation;
      observation.epoch = ticket.epoch;
      observation.serial = lease.serial();
      observation.prior_kv = ticket.prior_kv;
      observation.query_count = ticket.query_count;
      observation.prompt_before = observation.prompt_after = cursor.prompt_len;
      observation.history_before = observation.history_after =
          cursor.history_len;
      observation.committed_before = observation.committed_after =
          cursor.committed_kv;
      observation.emitted_before = observation.emitted_after = cursor.emitted;
      observation.committed = false;
      observe_replay(impl, observation);
    }
    hold_violation(impl, slot, reservation, std::move(fenced.plan),
                   std::move(fenced.candidate), charge_out.exposure_bytes,
                   !reply_violation);
    return;
  }
  std::optional<ChargeSet> step_charge = std::move(charge_out.charge);
  // A still-live execution allocation is released by the worker's result
  // close, independently of the candidate root close. Retain it as a
  // worker-pinned charge; the cleanup sweep returns it on release proof.
  retain_worker_charge(impl, slot, std::move(charge_out.execution_charge));

  // A malformed payload is a fenced mismatch: fail the original command and
  // suppress every output. It is not ambiguity and does not quarantine.
  if (!fenced.has_result || fenced.read_status != StatusCode::ok ||
      !fenced.plan || !fenced.candidate || !fenced.result) {
    const execution::Observation abort{
        execution::ObservationKind::AbortCompletion, lease.serial(),
        ticket.epoch, fenced.event};
    (void)lease.observe(abort);
    notify_owner_decision(ticket.key.slot, ticket.key.generation, ticket.epoch,
                          ticket.prior_kv, ticket.prior_kv + ticket.query_count,
                          false);
    if (impl.replay) {
      const Cursor cursor = state.device->cursor();
      ReplayObservation observation;
      observation.kind = ReplayObservationKind::step_decision;
      observation.slot = ticket.key.slot;
      observation.generation = ticket.key.generation;
      observation.epoch = ticket.epoch;
      observation.serial = lease.serial();
      observation.prior_kv = ticket.prior_kv;
      observation.query_count = ticket.query_count;
      observation.prompt_before = observation.prompt_after = cursor.prompt_len;
      observation.history_before = observation.history_after =
          cursor.history_len;
      observation.committed_before = observation.committed_after =
          cursor.committed_kv;
      observation.emitted_before = observation.emitted_after = cursor.emitted;
      observation.committed = false;
      observe_replay(impl, observation);
    }
    // The candidate was written and must be closed before its charge can be
    // reclaimed; carry the materialized charge to the close ack, or retain it
    // in the slot when the worker keeps the pinned candidate.
    if (!fenced.candidate || !*fenced.candidate) {
      retain_worker_charge(impl, slot, std::move(step_charge));
    }
    fail_device_step(impl, slot, ticket,
                     fenced.read_status != StatusCode::ok
                         ? StatusCode::internal_invariant
                         : (fenced.status == StatusCode::ok
                                ? StatusCode::internal_invariant
                                : fenced.status));
    retire(false);
    if (fenced.candidate && *fenced.candidate) {
      route_close(impl, slot, std::move(fenced.candidate),
                  std::move(step_charge));
    }
    close_if_terminal(impl, slot);
    return;
  }

  std::optional<SequenceHandle> candidate = std::move(fenced.candidate);
  std::optional<ExecutionResult> result = std::move(fenced.result);
  execution::ExecutionPlan plan = std::move(*fenced.plan);

  // The mock's one recoverable fenced fault is minted only when the negotiated
  // device carries the scripted-fault capability and the payload proves an
  // invalid source. The capability survives a test wrapper, unlike a literal
  // backend-id comparison.
  std::optional<execution::RecoverableMockFault> recoverable;
  if ((impl.worker->negotiated_features() & kScriptedFaultFeature) != 0) {
    const auto rows = result->items();
    const bool invalid_source =
        rows.size() == 1 && rows[0].state_disposition == ELLM_STATE_INVALID;
    if (result->operation_status() == ELLM_STATUS_IO_ERROR && invalid_source) {
      recoverable =
          execution::detail::ScriptedMockFaultAuthority::issue_mock_fault();
    }
  }

  execution::CommitContext context;
  context.table = impl.table.get();
  context.lease = &lease;
  context.mailbox = &control->mailbox->mailbox;
  context.id = control->id;
  context.candidate = &*candidate;
  context.shutdown = impl.shutdown_requested.load(std::memory_order_acquire);
  context.cancel_requested =
      control->cancel_requested.load(std::memory_order_acquire);
  context.deadline_expired = state.deadline <= impl.clock->now();
  context.control_gate = control->gate.get();
  context.shutdown_flag = &impl.shutdown_requested;
  context.deadline = &state.deadline;
  context.clock = impl.clock.get();
  context.recoverable_mock_fault = std::move(recoverable);
  context.defer_token_terminal =
      control->stream_handoff.load(std::memory_order_acquire);

  // Hold the mailbox lock across the capacity check, the final reducer call
  // and the noexcept publication, then notify the reader after unlocking, as
  // the scripted path does.
  MailboxControl &mailbox = *control->mailbox;
  const Cursor decision_before = state.device->cursor();
  std::unique_lock<std::mutex> reader_lock(mailbox.mutex);
  auto prepared =
      state.device->apply_completion(plan, std::move(*result), context);
  if (!prepared) {
    reader_lock.unlock();
    const execution::Observation abort{
        execution::ObservationKind::AbortCompletion, lease.serial(),
        ticket.epoch, fenced.event};
    (void)lease.observe(abort);
    notify_owner_decision(ticket.key.slot, ticket.key.generation, ticket.epoch,
                          ticket.prior_kv, ticket.prior_kv + ticket.query_count,
                          false);
    if (impl.replay) {
      ReplayObservation observation;
      observation.kind = ReplayObservationKind::step_decision;
      observation.slot = ticket.key.slot;
      observation.generation = ticket.key.generation;
      observation.epoch = ticket.epoch;
      observation.serial = lease.serial();
      observation.prior_kv = ticket.prior_kv;
      observation.query_count = ticket.query_count;
      observation.prompt_before = observation.prompt_after =
          decision_before.prompt_len;
      observation.history_before = observation.history_after =
          decision_before.history_len;
      observation.committed_before = observation.committed_after =
          decision_before.committed_kv;
      observation.emitted_before = observation.emitted_after =
          decision_before.emitted;
      observation.committed = false;
      observe_replay(impl, observation);
    }
    // Keep the candidate's charge until its physical close is acknowledged.
    if (!candidate || !*candidate) {
      retain_worker_charge(impl, slot, std::move(step_charge));
    }
    fail_device_step(impl, slot, ticket, prepared.error().code());
    retire(false);
    if (candidate && *candidate) {
      route_close(impl, slot, std::move(candidate), std::move(step_charge));
    }
    close_if_terminal(impl, slot);
    return;
  }

  execution::PreparedPublication publication = std::move(prepared).value();
  const execution::PublicationKind kind = publication.kind();
  const Effects decision_effects = publication.effects();
  const std::optional<EndReason> deferred_reason =
      publication.deferred_terminal_reason();
  // Install the stream park cell before the token becomes visible to the
  // reader so an immediate acknowledgment always finds its matching epoch.
  const bool stream_token =
      control->stream_handoff.load(std::memory_order_acquire) &&
      kind == execution::PublicationKind::Tokens &&
      publication.emitted_token().has_value();
  if (stream_token) {
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    impl.stream.active = true;
    impl.stream.key = ticket.key;
    impl.stream.id = control->id;
    impl.stream.epoch = ticket.epoch;
    impl.stream.provenance = provenance_of(ticket);
    impl.stream.deferred_reason = deferred_reason;
    impl.stream.acknowledged = false;
    impl.stream.stop = false;
  }
  // Publication populates `displaced_`; take it only after publish, so the
  // replaced owner is routed back to the worker instead of being destroyed on
  // the owner thread.
  std::move(publication).publish();
  std::optional<SequenceHandle> displaced = publication.take_displaced();
  reader_lock.unlock();
  mailbox.cv.notify_all();

  const bool committed = kind == execution::PublicationKind::Tokens;
  if (committed) {
    impl.summary_committed.fetch_add(1, std::memory_order_relaxed);
  }
  notify_owner_decision(ticket.key.slot, ticket.key.generation, ticket.epoch,
                        ticket.prior_kv, ticket.prior_kv + ticket.query_count,
                        committed);
  const bool decision_terminal =
      ((kind == execution::PublicationKind::Tokens ||
        kind == execution::PublicationKind::Suppressed) &&
       decision_effects.kind == EffectKind::PublishTerminal) ||
      kind == execution::PublicationKind::Overflow ||
      kind == execution::PublicationKind::Fatal;
  const EndReason decision_reason =
      decision_effects.kind == EffectKind::PublishTerminal ||
              kind == execution::PublicationKind::Overflow
          ? decision_effects.terminal_reason
          : EndReason::failed;
  if (decision_terminal) {
    const StatusCode decision_status =
        kind == execution::PublicationKind::Overflow ? StatusCode::backpressure
                                                     : StatusCode::ok;
    impl.summary_terminals.fetch_add(1, std::memory_order_relaxed);
    impl.summary_terminal_reason.store(
        static_cast<std::uint32_t>(decision_reason), std::memory_order_relaxed);
    impl.summary_terminal_status.store(
        static_cast<std::uint32_t>(decision_status), std::memory_order_relaxed);
    notify_terminal_observer(impl, control->id, decision_reason,
                             decision_status);
  }
  if (impl.replay) {
    const Cursor decision_after = state.device->cursor();
    ReplayObservation observation;
    observation.kind = ReplayObservationKind::step_decision;
    observation.slot = ticket.key.slot;
    observation.generation = ticket.key.generation;
    observation.epoch = ticket.epoch;
    observation.serial = lease.serial();
    observation.prior_kv = ticket.prior_kv;
    observation.query_count = ticket.query_count;
    observation.prompt_before = decision_before.prompt_len;
    observation.history_before = decision_before.history_len;
    observation.committed_before = decision_before.committed_kv;
    observation.emitted_before = decision_before.emitted;
    observation.prompt_after = decision_after.prompt_len;
    observation.history_after = decision_after.history_len;
    observation.committed_after = decision_after.committed_kv;
    observation.emitted_after = decision_after.emitted;
    observation.committed = committed;
    observation.terminal = decision_terminal;
    observation.reason =
        decision_terminal ? decision_reason : EndReason::max_tokens;
    if (committed && decision_after.emitted > decision_before.emitted) {
      observation.position = decision_before.history_len;
      observation.token =
          static_cast<std::int32_t>(publication.emitted_token().value_or(-1));
    }
    observe_replay(impl, observation);
  }
  std::optional<ChargeSet> previous;
  std::optional<ChargeSet> candidate_charge;
  if (committed) {
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::Commit,
                               lease.serial(), ticket.epoch, fenced.event});
    {
      std::lock_guard<std::mutex> lock(impl.charge_mutex);
      previous = std::move(state.retained_charge);
      state.retained_charge = std::move(step_charge);
    }
  } else {
    (void)lease.observe(
        execution::Observation{execution::ObservationKind::AbortCompletion,
                               lease.serial(), ticket.epoch, fenced.event});
    // The candidate was written (including a discarded overflow candidate) but
    // not installed; keep its resident charge until the worker confirms the
    // physical close.
    candidate_charge = std::move(step_charge);
  }

  retire(committed);
  if (candidate && *candidate) {
    route_close(impl, slot, std::move(candidate), std::move(candidate_charge));
  } else if (candidate_charge) {
    retain_worker_charge(impl, slot, std::move(candidate_charge));
  }
  if (displaced && *displaced) {
    if (committed) {
      // The new prefix replaced the old one: the old charge is retired only
      // after the worker acknowledges the physical close. A refused close keeps
      // it in the deferred entry.
      route_close(impl, slot, std::move(displaced), std::move(previous));
    } else {
      // The displaced physical root is closed while the old prefix charge is
      // released on its close acknowledgment. Retaining the old charge past
      // the close would leave a live ledger record for a freed backend slot
      // and make a replay's replacement allocation fail as a generation
      // conflict.
      std::optional<ChargeSet> displaced_charge;
      {
        std::lock_guard<std::mutex> lock(impl.charge_mutex);
        displaced_charge = std::move(state.retained_charge);
        state.retained_charge.reset();
      }
      route_close(impl, slot, std::move(displaced),
                  std::move(displaced_charge));
    }
  } else if (committed && previous) {
    reclaim_charge(impl, std::move(*previous), false);
  }
  if (kind == execution::PublicationKind::Retry ||
      (state.device && state.device->replay_pending())) {
    (void)launch_replay(impl, slot);
  }
  close_if_terminal(impl, slot);
}

bool run_turn_device(EngineImpl &impl) {
  bool progressed = false;
  while (!impl.shutdown_requested.load(std::memory_order_acquire)) {
    observe_pressure(impl);
    drain_ingress(impl);
    process_controls(impl, impl.clock->now());
    if (impl.containment_requested.exchange(false, std::memory_order_acq_rel)) {
      enter_quarantine(impl, StatusCode::internal_invariant);
      return progressed;
    }
    if (impl.quarantined.load(std::memory_order_acquire)) {
      // Re-sweep: a submit that raced the initial quarantine may have won the
      // ingress lock and been admitted after the first sweep.
      quarantine_sweep(impl);
      return progressed;
    }
    if (impl.worker_cleanup_pending) {
      if (!retry_worker_cleanup(impl)) {
        // Block dispatch and slot reuse while a child close is refused; retry
        // at a bounded interval so the owner still processes ingress/controls.
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      progressed = true;
      continue;
    }
    // A control can terminate a launched request while another step was in
    // flight; route its sequence back to the worker now that the command cell
    // is free.
    for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
      close_if_terminal(impl, slot);
    }
    if (settle_stream_park(impl)) {
      progressed = true;
      continue;
    }
    // Any unresolved retirement blocks the next claim until the worker
    // acknowledges every refused close, so no new step begins while a prior
    // owner is still physically alive.
    bool unresolved_retirement = false;
    for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
      EngineImpl::RequestState &state = impl.states[slot];
      if (state.deferred_closes.empty()) {
        continue;
      }
      retry_deferred_closes(impl, slot);
      if (!state.deferred_closes.empty()) {
        unresolved_retirement = true;
      } else {
        close_if_terminal(impl, slot);
      }
    }
    if (unresolved_retirement) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      progressed = true;
      continue;
    }
    // Recovery: explicitly visit Phase::Preempted before the Runnable-only
    // scan. A preempted session replays only once its closed root was
    // acknowledged and admission pressure has cleared; cancellation and
    // deadlines were already applied by process_controls above.
    if (impl.governor == nullptr || !impl.governor->paused()) {
      bool resumed = false;
      for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
        EngineImpl::RequestState &state = impl.states[slot];
        auto control = control_at(impl, slot);
        if (!control) {
          continue;
        }
        auto phase = impl.table->phase_of(control->key);
        if (!phase || phase.value() != Phase::Preempted) {
          continue;
        }
        if (!state.device || !state.deferred_closes.empty() ||
            !state.device->replay_pending()) {
          continue;
        }
        if (control->cancel_requested.load(std::memory_order_acquire) ||
            state.deadline <= impl.clock->now()) {
          continue;
        }
        if (stream_park_blocks_request(impl, control->key)) {
          continue;
        }
        if (launch_replay(impl, slot)) {
          resumed = true;
          break;
        }
      }
      if (resumed) {
        progressed = true;
        continue;
      }
    }
    bool did = false;
    for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
      EngineImpl::RequestState &state = impl.states[slot];
      auto control = control_at(impl, slot);
      if (!control) {
        continue;
      }
      auto phase = impl.table->phase_of(control->key);
      if (!phase || phase.value() != Phase::Runnable) {
        continue;
      }
      if (!state.device_launched) {
        (void)launch_device(impl, slot);
        did = true;
        break;
      }
      if (!state.device) {
        continue;
      }
      if (stream_park_blocks_request(impl, control->key)) {
        // Park the relevant request only: no forward is issued until the
        // reader acknowledges the previously published token.
        continue;
      }
      if (state.device->replay_pending()) {
        (void)launch_replay(impl, slot);
        did = true;
        break;
      }
      auto query = state.device->next_query();
      if (!query) {
        continue;
      }
      if (!query.value()) {
        continue;
      }
      if (control->cancel_requested.load(std::memory_order_acquire)) {
        (void)impl.table->apply(
            control->key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
        publish_terminal(impl, slot, control->id, EndReason::cancelled,
                         StatusCode::cancelled);
        did = true;
        break;
      }
      if (state.deadline <= impl.clock->now()) {
        (void)impl.table->apply(
            control->key, Action{ActionKind::Deadline, 0, EndReason::deadline});
        publish_terminal(impl, slot, control->id, EndReason::deadline,
                         StatusCode::deadline_exceeded);
        did = true;
        break;
      }
      if (impl.table->outstanding_leases() > 0) {
        impl.dispatches_while_busy.fetch_add(1, std::memory_order_relaxed);
      }
      {
        std::lock_guard<std::mutex> stream_lock(impl.stream_mutex);
        if (impl.stream.active && impl.stream.key == control->key &&
            !impl.stream.acknowledged) {
          impl.summary_dispatches_while_unacknowledged.fetch_add(
              1, std::memory_order_relaxed);
        }
      }
      auto dispatch = impl.table->apply(
          control->key, Action{ActionKind::Dispatch, 0, EndReason::max_tokens});
      if (!dispatch) {
        continue;
      }
      impl.summary_dispatches.fetch_add(1, std::memory_order_relaxed);
      StepTicket ticket{control->key, dispatch.value().epoch,
                        state.device->cursor().committed_kv,
                        query.value()->query_count, 0};
      record_dispatch_identity(*control, ticket.epoch, ticket.prior_kv,
                               ticket.prior_kv + ticket.query_count);
      run_device_step(impl, slot, ticket, std::move(*query.value()));
      did = true;
      break;
    }
    if (!did) {
      break;
    }
    progressed = true;
  }
  // Recycle only after every terminal sequence was routed back to the worker
  // and its close acknowledged.
  recycle_terminals(impl);
  return progressed;
}

void run_turn(EngineImpl &impl) {
  if (impl.worker) {
    (void)run_turn_device(impl);
    return;
  }
  observe_pressure(impl);
  std::unique_lock<std::mutex> lock(impl.wake->mutex);
  if (impl.wake->shutdown)
    return;
  drain_ingress(impl);
  while (!impl.wake->shutdown) {
    // A synchronous step can advance time before this turn ends.
    process_controls(impl, impl.clock->now());
    std::optional<StepTicket> dispatch;
    if (!impl.active_step) {
      for (std::size_t slot = 0; slot < impl.states.size(); ++slot) {
        dispatch = claim_runnable(impl, slot);
        if (dispatch) {
          impl.active_step = dispatch;
          break;
        }
      }
    }

    lock.unlock();
    if (dispatch) {
      auto started = impl.source->start(*dispatch);
      if (!started) {
        StepResult rejection;
        rejection.key = dispatch->key;
        rejection.epoch = dispatch->epoch;
        rejection.error = started.error().code();
        apply_result(impl, rejection);
      }
    }
    auto result = impl.source->poll();
    if (result)
      apply_result(impl, *result);
    lock.lock();
    if (!dispatch && !result)
      break;
  }
  recycle_terminals(impl);
}

// The earliest deadline that still needs an owner decision. A resolved
// deadline must not be reported again: re-arming an already expired deadline
// would wake the owner in a tight loop until the slot is recycled.
std::optional<Deadline> next_deadline(EngineImpl &impl) {
  std::optional<Deadline> earliest;
  for (std::size_t slot = 0; slot < impl.states.size(); ++slot) {
    const EngineImpl::RequestState &state = impl.states[slot];
    if ((!state.scripted && !state.device) ||
        state.deadline == Deadline::max()) {
      continue;
    }
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase) {
      continue;
    }
    switch (phase.value()) {
    case Phase::Runnable:
    case Phase::InFlight:
    case Phase::Preempted:
      break;
    default:
      continue;
    }
    if (!earliest || state.deadline < *earliest) {
      earliest = state.deadline;
    }
  }
  return earliest;
}

void drain_all(EngineImpl &impl) {
  // Admission is closed. Include every accepted command even if its caller
  // has yet to publish the control. Return queue credits without dispatch.
  while (auto accepted = impl.ingress->take())
    set_control(impl, accepted->key.slot, accepted->control);
  // Transition every still-live request to its shutdown terminal and wake the
  // reader. An in-flight request becomes Draining and retains its lease until
  // a real fence arrives.
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || phase.value() == Phase::Free || is_terminal(phase.value())) {
      continue;
    }
    auto effects = impl.table->apply(
        control->key, Action{ActionKind::Shutdown, 0, EndReason::shutdown});
    // A request already draining published its control terminal; the reducer
    // returns no publication effect and this path must not add a second one.
    if (effects && effects.value().kind == EffectKind::PublishTerminal) {
      publish_terminal(impl, slot, control->id, EndReason::shutdown,
                       StatusCode::cancelled);
    }
  }
}

// Publish shutdown terminals and then wait for every device lease to be
// released by a real fence and every physical owner to be closed. The owner
// stays alive here until drained; the caller's `shutdown(timeout)` enforces the
// deadline by returning timeout while this loop keeps retrying.
void drain_shutdown_device(EngineImpl &impl) {
  bool quarantine_proof = false;
  while (!impl.abort_drain) {
    // Shutdown is a terminal control: a parked stream request was already
    // terminated by drain_all, so consume its cell instead of waiting for an
    // acknowledgment that can no longer arrive.
    (void)settle_stream_park(impl);
    if (impl.worker_cleanup_pending) {
      if (!retry_worker_cleanup(impl)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
    }
    if (impl.quarantined.load(std::memory_order_acquire)) {
      if (!quarantine_proof) {
        // The explicit teardown may reclaim unreachable children and report a
        // destruction proof. Nothing is released before that proof.
        if (impl.worker->post_teardown()) {
          auto reply = wait_worker(impl);
          if (reply.kind == execution::WorkerReply::Kind::teardown &&
              reply.teardown.destroyed) {
            quarantine_proof = true;
            if (impl.replay) {
              ReplayObservation observation;
              observation.kind = ReplayObservationKind::teardown_verified;
              observation.status = StatusCode::ok;
              observe_replay(impl, observation);
            }
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      // Proof obtained. Release the worker's pinned handles child-first; a
      // refused close stays retained and blocks sequence retirement.
      if (!finish_worker_cleanup(impl)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      // Close every owner-held sequence and wait for physical acknowledgment.
      close_all_sequences(impl);
      // A candidate returned by the worker before a failed identity check is
      // owned by the quarantine hold; route it to the worker only now that
      // destruction is proven.
      std::optional<SequenceHandle> held_candidate;
      std::size_t held_slot = 0;
      {
        std::lock_guard<std::mutex> lock(impl.charge_mutex);
        if (impl.quarantined_step) {
          held_slot = impl.quarantined_step->slot;
          if (impl.quarantined_step->candidate) {
            held_candidate = std::move(impl.quarantined_step->candidate);
            impl.quarantined_step->candidate.reset();
          }
        }
      }
      if (held_candidate) {
        route_close(impl, held_slot, std::move(held_candidate));
      }
      bool owners_closed = true;
      for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
        auto control = control_at(impl, slot);
        if (!control) {
          continue;
        }
        EngineImpl::RequestState &state = impl.states[slot];
        if (!state.deferred_closes.empty() ||
            (state.device &&
             state.device->owner_handle() != ELLM_HANDLE_INVALID)) {
          owners_closed = false;
          break;
        }
      }
      if (owners_closed) {
        std::lock_guard<std::mutex> lock(impl.charge_mutex);
        if (impl.quarantined_step && impl.quarantined_step->candidate) {
          owners_closed = false;
        }
      }
      if (!owners_closed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      // Verified destruction plus completed physical cleanup: retire draining
      // requests, release leases and retained charges, then release the held
      // grant once. Move the hold out under the leaf lock before destroying it.
      retire_draining(impl);
      std::optional<execution::QuarantinedStep> hold;
      {
        std::lock_guard<std::mutex> lock(impl.charge_mutex);
        hold = std::move(impl.quarantined_step);
        impl.quarantined_step.reset();
      }
      if (hold) {
        if (hold->reservation) {
          hold->reservation->rollback();
        }
      }
      clear_inflight(impl);
      hold.reset();
      for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
        close_if_terminal(impl, slot);
      }
      if (!impl.worker->post_telemetry()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      auto telemetry_reply = wait_worker(impl);
      if (telemetry_reply.kind == execution::WorkerReply::Kind::telemetry &&
          telemetry_reply.status == StatusCode::ok &&
          telemetry_reply.telemetry.live_plans == 0 &&
          telemetry_reply.telemetry.live_events == 0 &&
          telemetry_reply.telemetry.live_results == 0 &&
          telemetry_reply.telemetry.live_reservations == 0 &&
          telemetry_reply.telemetry.live_sequences == 0) {
        if (!confirm_session_closure(impl)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        sweep_retiring_charges(impl);
        impl.cleanup_verified = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    // Normal shutdown: all leases must be fenced, all sequences and deferred
    // closes acknowledged, and all resident charges returned.
    for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
      close_if_terminal(impl, slot);
      retry_deferred_closes(impl, slot);
    }
    bool clean =
        impl.table->outstanding_leases() == 0 && !impl.worker_cleanup_pending;
    if (clean) {
      for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
        EngineImpl::RequestState &state = impl.states[slot];
        if (!state.deferred_closes.empty() ||
            (state.device &&
             state.device->owner_handle() != ELLM_HANDLE_INVALID)) {
          clean = false;
          break;
        }
        std::lock_guard<std::mutex> charge_lock(impl.charge_mutex);
        if (state.retained_charge || !state.quarantine_charges.empty()) {
          clean = false;
          break;
        }
      }
    }
    if (!clean) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    if (impl.worker->post_teardown()) {
      auto reply = wait_worker(impl);
      if (reply.kind == execution::WorkerReply::Kind::teardown &&
          reply.teardown.drained && reply.teardown.clean) {
        if (impl.replay) {
          ReplayObservation observation;
          observation.kind = ReplayObservationKind::teardown_verified;
          observation.status = StatusCode::ok;
          observe_replay(impl, observation);
        }
        if (!confirm_session_closure(impl)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        sweep_retiring_charges(impl);
        impl.cleanup_verified = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  if (!impl.cleanup_verified) {
    // Forced destruction after timeout: hand every owner-held handle, and the
    // budget, writer and unresolved grant to the worker stop command so their
    // final release still runs on the worker thread and no backend handle is
    // destroyed on the caller's thread.
    execution::AbandonPackage package;
    for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
      EngineImpl::RequestState &state = impl.states[slot];
      if (state.device) {
        if (auto owner = state.device->take_owner()) {
          package.handles.push_back(std::move(*owner));
        }
      }
      for (auto &entry : state.deferred_closes) {
        if (entry.sequence) {
          package.handles.push_back(std::move(entry.sequence));
        }
      }
      state.deferred_closes.clear();
    }
    package.ledger = std::move(impl.ledger);
    if (!impl.host_charge.empty()) {
      package.charges.push_back(std::move(impl.host_charge));
    }
    if (!impl.weights_charge.empty()) {
      package.charges.push_back(std::move(impl.weights_charge));
    }
    for (EngineImpl::RequestState &state : impl.states) {
      if (state.retained_charge) {
        package.held_charges.push_back(std::move(*state.retained_charge));
        state.retained_charge.reset();
      }
      for (ChargeSet &set : state.quarantine_charges) {
        package.held_charges.push_back(std::move(set));
      }
      state.quarantine_charges.clear();
    }
    package.writer = std::move(impl.writer);
    {
      std::lock_guard<std::mutex> lock(impl.charge_mutex);
      package.hold = std::move(impl.quarantined_step);
      impl.quarantined_step.reset();
    }
    // Without teardown proof, never release quarantined owners, borrowed
    // storage or the unresolved grant: abandon the worker with them intact.
    impl.worker->abandon(std::move(package));
    return;
  }
  impl.worker->shutdown();
}

void drain_shutdown(EngineImpl &impl) {
  drain_all(impl);
  if (impl.worker) {
    drain_shutdown_device(impl);
    return;
  }
  while (impl.table->outstanding_leases() > 0) {
    while (auto result = impl.source->poll()) {
      apply_result(impl, *result);
    }
    if (impl.table->outstanding_leases() == 0) {
      break;
    }
    impl.source->wait_ready(std::chrono::milliseconds(10));
  }
}

void owner_main(EngineImpl &impl) {
  OwnerWake &wake = *impl.wake;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(wake.mutex);
      if (wake.shutdown) {
        break;
      }
      if (impl.replay) {
        wake.work_pending = false;
      } else if (wake.work_pending) {
        wake.work_pending = false;
      } else {
        const auto deadline = next_deadline(impl);
        std::optional<std::chrono::milliseconds> delay;
        if (deadline) {
          delay = impl.clock->real_delay_until(*deadline);
        }
        if (impl.governor) {
          // Bounded sampling deadline: wake even while completely idle so a
          // pressure source is re-observed and recovery can be published.
          const auto sample_interval = std::chrono::milliseconds(5);
          if (!delay || sample_interval < *delay) {
            delay = sample_interval;
          }
        }
        if (delay && *delay <= std::chrono::milliseconds::zero()) {
          // Already due: run a turn immediately rather than blocking on a
          // deadline the clock has reached.
        } else {
          wake.idle.store(true, std::memory_order_release);
          if (delay) {
            (void)wake.cv.wait_for(lock, *delay, [&wake] {
              return wake.work_pending || wake.shutdown;
            });
          } else {
            // Externally driven clock: time only moves when the driver
            // advances it, and that advance signals this wake.
            wake.cv.wait(
                lock, [&wake] { return wake.work_pending || wake.shutdown; });
          }
          wake.idle.store(false, std::memory_order_release);
          wake.work_pending = false;
        }
      }
    }
    if (impl.replay) {
      impl.replay->checkpoint(ReplayPhase::owner_idle_park, ReplayCommandKey{});
      if (impl.shutdown_requested.load(std::memory_order_acquire)) {
        break;
      }
    }
    run_turn(impl);
  }
  wake.idle.store(false, std::memory_order_release);
  drain_shutdown(impl);
  {
    std::lock_guard<std::mutex> lock(impl.done_mutex);
    impl.owner_done = true;
  }
  impl.done_cv.notify_all();
}

// Request a turn. The persistent flag is set under the owner's mutex before the
// notification, so a signal that arrives between the owner's last empty poll
// and its entry into the wait is preserved.
void wake_owner(EngineImpl &impl) {
  if (!impl.wake) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(impl.wake->mutex);
    impl.wake->work_pending = true;
  }
  impl.wake->cv.notify_one();
}

// Close admission and stop new claims at a single owner decision boundary.
void request_shutdown(EngineImpl &impl) {
  if (!impl.wake || !impl.ingress) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(impl.wake->mutex);
    impl.ingress->close();
    impl.wake->shutdown = true;
  }
  impl.shutdown_requested.store(true, std::memory_order_release);
  if (impl.worker) {
    impl.worker->set_control(execution::WorkerControl::shutdown, 0);
  }
  impl.wake->cv.notify_all();
}

} // namespace

Result<RequestHandle> EngineAccess::submit_internal(Engine &engine,
                                                    RequestSpec request,
                                                    bool stream_handoff) {
  EngineImpl &impl = *engine.impl_;
  if (stream_handoff) {
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    if (impl.stream.reserved) {
      return fail<RequestHandle>(
          Error(StatusCode::resource_exhausted,
                "stream: another stop-decision stream is active"));
    }
    impl.stream.reserved = true;
  }
  const auto release_reservation = [&]() {
    if (!stream_handoff) {
      return;
    }
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    impl.stream.reserved = false;
  };
  if (!impl.ingress) {
    release_reservation();
    return fail<RequestHandle>(
        Error(StatusCode::invalid_argument, "engine: model is not loaded"));
  }
  // A quarantined or failed engine rejects new work before allocating an ID.
  if (impl.quarantined.load(std::memory_order_acquire)) {
    release_reservation();
    const StatusCode status =
        impl.quarantine_status.load(std::memory_order_acquire);
    return fail<RequestHandle>(Error(
        status == StatusCode::ok ? StatusCode::internal_invariant : status,
        "engine: quarantined device"));
  }
  auto handle = impl.ingress->accept(std::move(request));
  if (!handle) {
    release_reservation();
    wake_owner(impl);
    return fail<RequestHandle>(handle.error());
  }
  if (auto control = handle.value().control_) {
    if (stream_handoff) {
      control->stream_handoff.store(true, std::memory_order_release);
      std::lock_guard<std::mutex> lock(impl.stream_mutex);
      impl.stream.key = control->key;
      impl.stream.id = control->id;
      impl.stream.epoch = 0;
      impl.stream.active = false;
      impl.stream.acknowledged = false;
      impl.stream.stop = false;
      impl.stream.deferred_reason.reset();
    }
    // Publish the control immediately so a concurrent cancel() can find it
    // before the owner has drained the ingress queue.
    set_control(impl, control->key.slot, control);
  } else if (stream_handoff) {
    release_reservation();
  }
  // Wake on rejection too: a failed admission can mean every slot is occupied
  // by terminal state an idle owner has not recycled yet. The turn is cheap.
  wake_owner(impl);
  return handle;
}

Engine::Engine() = default;

Engine::~Engine() {
  if (!impl_) {
    return;
  }
  request_shutdown(*impl_);
  // A drain that cannot prove device destruction must not hang destruction:
  // the worker performs its own controlled teardown when it stops.
  impl_->abort_drain.store(true, std::memory_order_release);
  if (impl_->owner_thread.joinable()) {
    impl_->owner_thread.request_stop();
    impl_->owner_thread.join();
  }
}

Result<std::unique_ptr<Engine>>
EngineAccess::start(EngineLimits limits, std::shared_ptr<Clock> clock,
                    std::unique_ptr<StepSource> source) {
  auto ingress = Ingress::create(limits);
  if (!ingress) {
    return fail<std::unique_ptr<Engine>>(ingress.error());
  }
  auto wake = std::make_shared<OwnerWake>();
  auto wake_signal = std::make_shared<OwnerWakeSignal>(wake);
  std::unique_ptr<Engine> engine(new Engine());
  engine->impl_ = std::make_unique<EngineImpl>(limits);
  EngineImpl &impl = *engine->impl_;
  // Install the wake state before any fallible construction so a partially
  // built engine destroys cleanly through request_shutdown.
  impl.wake = std::move(wake);
  impl.wake_signal = std::move(wake_signal);
  impl.clock = std::move(clock);
  impl.source = std::move(source);
  impl.ingress = std::move(ingress.value());
  impl.table = impl.ingress->table();
  // The scripted transport shares the one-command serial stream used by the
  // owner commit decision (it constructs an engine-local event identity).
  impl.commands = std::make_unique<execution::CommandStream>();
  impl.states.resize(limits.slots());
  impl.controls.resize(limits.slots());
  // Bind the wake handle before the owner starts so no completion or clock
  // advance can be missed.
  impl.clock->set_wake_signal(impl.wake_signal);
  impl.source->set_wake_signal(impl.wake_signal);
  impl.ingress->set_wake_signal(impl.wake_signal);
  impl.owner_thread =
      std::jthread([&impl](std::stop_token) { owner_main(impl); });
  return ok(std::move(engine));
}

Result<HostStorageBreakdown> host_storage_breakdown(const EngineLimits &limits,
                                                    std::uint32_t query_limit) {
  HostStorageBreakdown out;
  const std::uint64_t slots = static_cast<std::uint64_t>(limits.slots());
  const std::uint64_t history_tokens = static_cast<std::uint64_t>(
      detail::checked_add(limits.max_prompt_tokens(), limits.max_new_tokens(),
                          "host: retained history tokens")
          .value());
  auto ingress = detail::checked_mul(
      static_cast<std::uint64_t>(limits.ingress_count()),
      limits.max_prompt_bytes(), "host: ingress prompt bytes");
  if (!ingress) {
    return fail<HostStorageBreakdown>(ingress.error());
  }
  out.ingress_prompt_bytes = ingress.value();
  auto history = detail::checked_mul(slots, history_tokens,
                                     "host: retained history tokens");
  if (!history) {
    return fail<HostStorageBreakdown>(history.error());
  }
  history = detail::checked_mul(history.value(), sizeof(TokenId),
                                "host: retained history bytes");
  if (!history) {
    return fail<HostStorageBreakdown>(history.error());
  }
  out.retained_history_bytes = history.value();
  auto mailbox =
      detail::checked_mul(static_cast<std::uint64_t>(limits.mailbox_tokens()),
                          static_cast<std::uint64_t>(sizeof(TokenEvent)),
                          "host: mailbox token ring bytes");
  if (!mailbox) {
    return fail<HostStorageBreakdown>(mailbox.error());
  }
  mailbox = detail::checked_add(
      mailbox.value(), static_cast<std::uint64_t>(sizeof(TerminalEvent)),
      "host: mailbox terminal bytes");
  if (!mailbox) {
    return fail<HostStorageBreakdown>(mailbox.error());
  }
  mailbox = detail::checked_mul(slots, mailbox.value(), "host: mailbox bytes");
  if (!mailbox) {
    return fail<HostStorageBreakdown>(mailbox.error());
  }
  out.mailbox_bytes = mailbox.value();
  auto controls = detail::checked_mul(slots, kHostControlBlockBytes,
                                      "host: control blocks");
  if (!controls) {
    return fail<HostStorageBreakdown>(controls.error());
  }
  out.control_blocks_bytes = controls.value();
  auto plan = detail::checked_mul(
      static_cast<std::uint64_t>(query_limit),
      static_cast<std::uint64_t>(sizeof(TokenId) + sizeof(std::uint32_t)),
      "host: plan storage");
  if (!plan) {
    return fail<HostStorageBreakdown>(plan.error());
  }
  plan = detail::checked_add(plan.value(), kHostPlanOverheadBytes,
                             "host: plan overhead");
  if (!plan) {
    return fail<HostStorageBreakdown>(plan.error());
  }
  out.plan_storage_bytes = plan.value();
  const std::uint64_t ledger_rows =
      host_ledger_grants(slots) + host_ledger_records(slots) * 3;
  auto ledger_table = detail::checked_mul(ledger_rows, kHostLedgerRowBytes,
                                          "host: ledger table bytes");
  if (!ledger_table) {
    return fail<HostStorageBreakdown>(ledger_table.error());
  }
  out.ledger_table_bytes = ledger_table.value();
  out.report_table_bytes = kHostReportTableBytes;
  std::uint64_t total = 0;
  for (const std::uint64_t part :
       {out.ingress_prompt_bytes, out.retained_history_bytes, out.mailbox_bytes,
        out.control_blocks_bytes, out.plan_storage_bytes,
        out.ledger_table_bytes, out.report_table_bytes}) {
    auto sum = detail::checked_add(total, part, "host: storage total");
    if (!sum) {
      return fail<HostStorageBreakdown>(sum.error());
    }
    total = sum.value();
  }
  out.total = total;
  return ok(out);
}

namespace {

// The resources produced by one successful backend startup. The caller either
// installs the whole bundle into an engine or releases it through
// `release_started_backend`, which preserves the parking rule for a worker
// whose session closure cannot be proven.
struct StartedBackend {
  std::string backend_id;
  std::shared_ptr<Clock> clock;
  std::unique_ptr<execution::DeviceWorker> worker;
  std::shared_ptr<ReplayControl> replay;
  std::unique_ptr<Ingress> ingress;
  std::unique_ptr<Ledger> ledger;
  ChargeSet host_charge;
  ChargeSet weights_charge;
  std::unique_ptr<BudgetGovernor> governor;
  std::uint32_t query_limit = 0;
  std::optional<TokenId> eos;
  std::uint64_t host_storage = 0;
  NegotiatedProfile negotiated_profile{};
  std::uint32_t negotiated_features = 0;
};

// Releases a started but uninstalled bundle. A worker whose model/device
// closure cannot be confirmed is abandoned with the grant, charges and ledger
// parked for the process lifetime; nothing is released without proof.
void release_started_backend(StartedBackend &started) {
  if (!started.worker) {
    return;
  }
  if (!close_startup_session(*started.worker)) {
    execution::AbandonPackage package;
    if (!started.host_charge.empty()) {
      package.charges.push_back(std::move(started.host_charge));
    }
    if (!started.weights_charge.empty()) {
      package.charges.push_back(std::move(started.weights_charge));
    }
    package.ledger = std::move(started.ledger);
    started.worker->abandon(std::move(package));
  }
}

// Installs one started backend into an engine implementation whose wake state
// is already attached and whose owner thread has not started yet. The engine
// implementation address is the one the owner thread captures, so the same
// call serves both legacy construction and embedding into an unloaded engine.
void install_started_backend(EngineImpl &impl, const EngineLimits &limits,
                             StartedBackend &&started) {
  impl.clock = std::move(started.clock);
  impl.worker = std::move(started.worker);
  impl.replay = std::move(started.replay);
  impl.ingress = std::move(started.ingress);
  impl.backend_id = std::move(started.backend_id);
  impl.table = impl.ingress->table();
  impl.ledger = std::move(started.ledger);
  impl.host_charge = std::move(started.host_charge);
  impl.weights_charge = std::move(started.weights_charge);
  impl.writer = std::make_unique<execution::WriterSlot>();
  impl.commands = std::make_unique<execution::CommandStream>();
  impl.query_limit = started.query_limit;
  impl.eos = started.eos;
  impl.host_storage = started.host_storage;
  if (started.governor) {
    impl.governor = std::move(started.governor);
    impl.pressure_info.configured = true;
  }
  impl.negotiated_profile = started.negotiated_profile;
  impl.negotiated_features = started.negotiated_features;
  impl.has_negotiated_profile = true;
  impl.limits = limits;
  impl.states.resize(limits.slots());
  impl.controls.resize(limits.slots());
  impl.clock->set_wake_signal(impl.wake_signal);
  impl.worker->set_wake_signal(impl.wake_signal);
  impl.ingress->set_wake_signal(impl.wake_signal);
  impl.lifecycle.store(EngineImpl::Lifecycle::loaded,
                       std::memory_order_release);
  impl.owner_thread =
      std::jthread([&impl](std::stop_token) { owner_main(impl); });
}

// The single backend startup path shared by EngineAccess::start_backend and
// the public engine's load_model. It opens and quotes, reserves the host
// baseline, obtains the owner's load grant before any weight payload, starts
// the worker, reconciles the load report and prepares the ingress and
// governor; the caller installs the returned bundle.
Result<StartedBackend>
start_backend_resources(EngineLimits limits, std::shared_ptr<Clock> clock,
                        execution::BackendConfig config) {
  const std::uint64_t application_bytes = config.application_bytes();
  const std::uint32_t query_limit = config.query_limit();
  const std::optional<TokenId> eos = config.eos();
  const std::optional<PressureLimits> pressure_limits =
      config.pressure_limits();

  // 1. Size and reserve the static host baseline on the ledger before any
  // bounded pool or worker is constructed.
  auto host = host_storage_breakdown(limits, query_limit);
  if (!host) {
    return fail<StartedBackend>(host.error());
  }
  const std::uint64_t slots = static_cast<std::uint64_t>(limits.slots());
  Ledger::Limits ledger_limits;
  ledger_limits.byte_limit = application_bytes;
  // Retained roots occupy up to `slots` occupied slots; every step reserves
  // one additional private candidate slot. Grant and record tables are sized
  // for the same live roots plus transient candidates.
  ledger_limits.slot_limit = slots + 1;
  ledger_limits.max_grants = host_ledger_grants(slots);
  ledger_limits.max_records = host_ledger_records(slots);
  auto created_ledger = Ledger::create(ledger_limits);
  if (!created_ledger) {
    return fail<StartedBackend>(created_ledger.error());
  }
  std::unique_ptr<Ledger> ledger = std::move(created_ledger).value();
  auto host_reservation =
      ledger->try_reserve(MemoryEstimate{host.value().total, 0, 0, 0});
  if (!host_reservation) {
    return fail<StartedBackend>(host_reservation.error());
  }
  const AllocationFact host_fact{AllocationId{1, 0, 0, 1},
                                 AllocationClass::host, host.value().total};
  auto host_prepared = ledger->prepare(
      host_reservation.value(), std::span<const AllocationFact>(&host_fact, 1));
  if (!host_prepared) {
    return fail<StartedBackend>(host_prepared.error());
  }
  ChargeSet host_charge = host_prepared.value().publish();

  // 2. Start the worker; it probes and quotes the load without materializing
  // any weight payload.
  std::string backend_id = config.backend_id();
  std::shared_ptr<ReplayControl> replay = config.replay();
  auto started = execution::DeviceWorker::start(std::move(config));
  if (!started) {
    return fail<StartedBackend>(started.error());
  }
  std::unique_ptr<execution::DeviceWorker> worker = std::move(started).value();
  const MemoryEstimate quote = worker->load_quote();
  // Preserve every requirement the backend quoted; the engine only raises
  // the confidence margin to its own minimum and never reduces a quoted term.
  MemoryEstimate load_estimate;
  load_estimate.extra_resident_bytes = quote.extra_resident_bytes;
  load_estimate.extra_peak_temp_bytes = quote.extra_peak_temp_bytes;
  load_estimate.required_free_slots = quote.required_free_slots;
  load_estimate.confidence_margin =
      std::max(quote.confidence_margin, kLoadMarginBytes);
  auto reserved = ledger->try_reserve(load_estimate);
  if (!reserved) {
    // Reject the quote before any weight payload is read.
    worker->reject_load(StatusCode::resource_exhausted);
    return fail<StartedBackend>(reserved.error());
  }
  std::optional<LedgerReservation> load_reservation =
      std::move(reserved).value();
  ChargeSet weights_charge;

  // Failed startup must not destroy a loaded session without a confirmed
  // closure. Retry the confirmed model/device release; if it stays refused,
  // park the grant, charges, ledger and handles for the process lifetime so
  // nothing is released without proof.
  const auto fail_startup = [&](Error error) -> Result<StartedBackend> {
    if (!close_startup_session(*worker)) {
      execution::AbandonPackage package;
      if (!host_charge.empty()) {
        package.charges.push_back(std::move(host_charge));
      }
      if (!weights_charge.empty()) {
        package.charges.push_back(std::move(weights_charge));
      }
      if (load_reservation && load_reservation->active()) {
        package.reservations.push_back(std::move(*load_reservation));
      }
      package.ledger = std::move(ledger);
      worker->abandon(std::move(package));
    }
    return fail<StartedBackend>(std::move(error));
  };

  if (auto approved = worker->approve_load(); !approved) {
    return fail_startup(approved.error());
  }

  // 3. Reconcile the backend's reported load allocations against the grant.
  const ellm_handle model = worker->model_handle();
  std::vector<AllocationFact> facts;
  for (const ellm_memory_change &change : worker->load_changes()) {
    if (change.kind != ELLM_MEMORY_CHANGE_ALLOCATION) {
      continue;
    }
    if (change.subject != model) {
      return fail_startup(Error(
          StatusCode::internal_invariant,
          "engine: load allocation is not attributed to the loaded model"));
    }
    if (change.class_id >
        static_cast<std::uint32_t>(AllocationClass::allocator_retained)) {
      return fail_startup(Error(StatusCode::internal_invariant,
                                "engine: load allocation class"));
    }
    facts.push_back(AllocationFact{
        AllocationId{change.domain, change.arena, change.index,
                     change.generation},
        static_cast<AllocationClass>(change.class_id), change.capacity_bytes});
  }
  if (facts.empty()) {
    return fail_startup(
        Error(StatusCode::internal_invariant,
              "engine: load report has no model allocation record"));
  }
  auto load_prepared = ledger->prepare(
      *load_reservation,
      std::span<const AllocationFact>(facts.data(), facts.size()));
  if (!load_prepared) {
    return fail_startup(load_prepared.error());
  }
  weights_charge = load_prepared.value().publish();
  if (replay) {
    for (const ellm_memory_change &change : worker->load_changes()) {
      if (change.kind != ELLM_MEMORY_CHANGE_ALLOCATION) {
        continue;
      }
      ReplayObservation observation;
      observation.kind = ReplayObservationKind::allocation_acquired;
      observation.device = change.domain;
      observation.allocation = change.index;
      observation.allocation_generation = change.generation;
      observation.capacity_bytes = change.capacity_bytes;
      observation.allocation_class =
          static_cast<std::uint16_t>(change.class_id);
      observation.epoch = change.subject_serial;
      replay->observe(observation);
    }
  }

  auto ingress = Ingress::create(limits);
  if (!ingress) {
    return fail_startup(ingress.error());
  }
  const LedgerSnapshot startup = ledger->snapshot();
  if (startup.resident > application_bytes) {
    return fail_startup(Error(StatusCode::resource_exhausted,
                              "engine: startup charges exceed limit"));
  }
  std::optional<BudgetGovernor> governor;
  if (pressure_limits) {
    auto built = BudgetGovernor::from(*pressure_limits);
    if (!built) {
      return fail_startup(built.error());
    }
    governor.emplace(std::move(built).value());
  }

  // The worker publishes the negotiated profile before approve_load returns;
  // copy it into the bundle so the installing owner can validate and expose it.
  StartedBackend started_backend;
  started_backend.backend_id = std::move(backend_id);
  started_backend.clock = std::move(clock);
  started_backend.replay = std::move(replay);
  started_backend.negotiated_profile = worker->profile();
  started_backend.negotiated_features = worker->negotiated_features();
  started_backend.worker = std::move(worker);
  started_backend.ingress = std::move(ingress.value());
  started_backend.ledger = std::move(ledger);
  started_backend.host_charge = std::move(host_charge);
  started_backend.weights_charge = std::move(weights_charge);
  if (governor) {
    started_backend.governor =
        std::make_unique<BudgetGovernor>(std::move(*governor));
  }
  started_backend.query_limit = query_limit;
  started_backend.eos = eos;
  started_backend.host_storage = host.value().total;
  return ok(std::move(started_backend));
}

} // namespace

Result<std::unique_ptr<Engine>>
EngineAccess::create_unloaded(EngineConfig config, BackendRegistry registry) {
  std::unique_ptr<Engine> engine(new Engine());
  engine->impl_ = std::make_unique<EngineImpl>();
  EngineImpl &impl = *engine->impl_;
  impl.lifecycle.store(EngineImpl::Lifecycle::unloaded,
                       std::memory_order_release);
  impl.engine_config = std::move(config);
  impl.registry = std::move(registry);
  return ok(std::move(engine));
}

const EngineConfig *
EngineAccess::embedding_config(const Engine &engine) noexcept {
  if (!engine.impl_ || !engine.impl_->engine_config) {
    return nullptr;
  }
  return &*engine.impl_->engine_config;
}

bool EngineAccess::is_unloaded(const Engine &engine) noexcept {
  if (!engine.impl_ || !engine.impl_->engine_config) {
    return false;
  }
  return engine.impl_->lifecycle.load(std::memory_order_acquire) ==
         EngineImpl::Lifecycle::unloaded;
}

const BackendRegistry *
EngineAccess::embedding_registry(const Engine &engine) noexcept {
  if (!engine.impl_ || !engine.impl_->registry) {
    return nullptr;
  }
  return &*engine.impl_->registry;
}

Result<ModelHandle> EngineAccess::start_model(
    Engine &engine, EngineLimits limits, std::shared_ptr<Clock> clock,
    execution::BackendConfig config, std::string lock_id, KvPrecision kv,
    bool retain_eos, std::uint32_t model_layers) {
  if (!engine.impl_ || !engine.impl_->engine_config) {
    return fail<ModelHandle>(Error(StatusCode::invalid_argument,
                                   "engine: not created by Engine::create"));
  }
  EngineImpl &impl = *engine.impl_;
  if (impl.lifecycle.load(std::memory_order_acquire) !=
      EngineImpl::Lifecycle::unloaded) {
    return fail<ModelHandle>(
        Error(StatusCode::invalid_argument,
              "engine: model already loaded or engine is closing"));
  }
  const std::string backend_id(impl.engine_config->backend_id());
  auto started =
      start_backend_resources(limits, std::move(clock), std::move(config));
  if (!started) {
    return fail<ModelHandle>(started.error());
  }
  StartedBackend &resources = started.value();
  // Validate the worker-published negotiation against the verified limits the
  // owner sized before publishing any binding.
  const ellm_profile_row &row = resources.negotiated_profile.actual;
  constexpr std::uint32_t kRequiredFeatures = ELLM_FEATURE_DENSE |
                                              ELLM_FEATURE_TRANSACTION |
                                              ELLM_FEATURE_MEMORY_REPORT;
  if ((row.caps.feature_flags & kRequiredFeatures) != kRequiredFeatures ||
      row.caps.state_mode != ELLM_STATE_MODE_DENSE ||
      row.caps.layout_id != ELLM_LAYOUT_DENSE ||
      row.vocab_size != limits.vocab_size() ||
      row.caps.max_context < limits.context() ||
      row.caps.max_query < limits.context() || row.caps.max_batch < 1) {
    release_started_backend(resources);
    return fail<ModelHandle>(
        Error(StatusCode::unsupported_capability,
              "engine: negotiated profile does not match the verified model"));
  }
  ModelHandle handle(backend_id, std::move(lock_id), kv, row.caps.max_context,
                     row.caps.max_query, row.caps.max_batch);
  auto wake = std::make_shared<OwnerWake>();
  auto wake_signal = std::make_shared<OwnerWakeSignal>(wake);
  impl.wake = std::move(wake);
  impl.wake_signal = std::move(wake_signal);
  impl.eos_policy = retain_eos ? execution::EosPolicy::emit_id_then_terminate
                               : execution::EosPolicy::terminate_without_emit;
  impl.model_layers = model_layers;
  impl.negotiated_dtype = row.caps.dtype;
  install_started_backend(impl, limits, std::move(resources));
  impl.binding = handle;
  return ok(std::move(handle));
}

std::optional<NegotiatedProfile>
EngineAccess::negotiated_profile(const Engine &engine) noexcept {
  if (!engine.impl_ || !engine.impl_->has_negotiated_profile) {
    return std::nullopt;
  }
  return engine.impl_->negotiated_profile;
}

Result<RequestHandle> EngineAccess::submit_stream(Engine &engine,
                                                  RequestSpec request) {
  if (!engine.impl_) {
    return fail<RequestHandle>(
        Error(StatusCode::invalid_argument, "engine: no instance"));
  }
  return submit_internal(engine, std::move(request), true);
}

Result<void> EngineAccess::acknowledge(Engine &engine, RequestHandle &handle,
                                       std::uint64_t epoch, bool stop) {
  if (!engine.impl_ || !handle || !handle.control_) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "stream: invalid acknowledgment handle"));
  }
  EngineImpl &impl = *engine.impl_;
  const auto &control = handle.control_;
  {
    {
      auto phase = impl.table->phase_of(control->key);
      if (!phase || is_terminal(phase.value())) {
        return fail<void>(Error(StatusCode::invalid_argument,
                                "stream: no pending token for acknowledgment"));
      }
    }
    std::lock_guard<std::mutex> lock(impl.stream_mutex);
    EngineImpl::StreamPark &park = impl.stream;
    if (!park.active || park.key != control->key || park.id != control->id) {
      return fail<void>(Error(StatusCode::invalid_argument,
                              "stream: no pending token for acknowledgment"));
    }
    if (park.epoch != epoch) {
      return fail<void>(Error(StatusCode::invalid_argument,
                              "stream: stale acknowledgment epoch"));
    }
    if (park.acknowledged) {
      return fail<void>(Error(StatusCode::invalid_argument,
                              "stream: duplicate acknowledgment"));
    }
    park.acknowledged = true;
    park.stop = stop;
  }
  wake_owner(impl);
  return ok();
}

EngineAccess::ExecutionSummary
EngineAccess::execution_summary(const Engine &engine) {
  ExecutionSummary out;
  if (!engine.impl_) {
    return out;
  }
  const EngineImpl &impl = *engine.impl_;
  out.backend_id = impl.backend_id;
  if (impl.binding) {
    out.lock_id = std::string(impl.binding->lock_id());
    out.kv = impl.binding->kv();
  }
  out.dispatches = impl.summary_dispatches.load(std::memory_order_acquire);
  out.fenced_epochs = impl.summary_fenced.load(std::memory_order_acquire);
  out.committed_epochs = impl.summary_committed.load(std::memory_order_acquire);
  out.terminal_count = impl.summary_terminals.load(std::memory_order_acquire);
  out.has_terminal = out.terminal_count > 0;
  out.terminal_reason = static_cast<EndReason>(
      impl.summary_terminal_reason.load(std::memory_order_acquire));
  out.terminal_status = static_cast<StatusCode>(
      impl.summary_terminal_status.load(std::memory_order_acquire));
  out.dispatches_while_unacknowledged =
      impl.summary_dispatches_while_unacknowledged.load(
          std::memory_order_acquire);
  out.layers = impl.model_layers;
  out.negotiated_dtype = impl.negotiated_dtype;
  if (impl.worker) {
    if (auto telemetry = impl.worker->final_telemetry(); telemetry) {
      out.has_final_telemetry = true;
      out.live_handles = telemetry->live_plans + telemetry->live_events +
                         telemetry->live_results +
                         telemetry->live_reservations +
                         telemetry->live_sequences;
    }
  }
  return out;
}

std::optional<TokenId> EngineAccess::eos_token(const Engine &engine) noexcept {
  if (!engine.impl_) {
    return std::nullopt;
  }
  return engine.impl_->eos;
}

void EngineAccess::set_eos_policy_for_test(Engine &engine,
                                           bool retain_eos_id) noexcept {
  if (!engine.impl_) {
    return;
  }
  engine.impl_->eos_policy = retain_eos_id
                                 ? execution::EosPolicy::emit_id_then_terminate
                                 : execution::EosPolicy::terminate_without_emit;
}

void EngineAccess::set_application_limit_for_test(
    Engine &engine, std::uint64_t limit) noexcept {
  if (engine.impl_ && engine.impl_->ledger) {
    engine.impl_->ledger->set_byte_limit_for_test(limit);
  }
}

namespace {

std::atomic<EngineAccess::BuiltinRegistrar> g_builtin_registrar{nullptr};

} // namespace

void EngineAccess::set_builtin_registrar_for_test(
    BuiltinRegistrar registrar) noexcept {
  g_builtin_registrar.store(registrar, std::memory_order_release);
}

EngineAccess::BuiltinRegistrar
EngineAccess::builtin_registrar_for_test() noexcept {
  return g_builtin_registrar.load(std::memory_order_acquire);
}

Result<std::unique_ptr<Engine>>
EngineAccess::start_backend(EngineLimits limits, std::shared_ptr<Clock> clock,
                            execution::BackendConfig config) {
  auto started = start_backend_resources(limits, clock, std::move(config));
  if (!started) {
    return fail<std::unique_ptr<Engine>>(started.error());
  }
  auto wake = std::make_shared<OwnerWake>();
  auto wake_signal = std::make_shared<OwnerWakeSignal>(wake);
  std::unique_ptr<Engine> engine(new Engine());
  engine->impl_ = std::make_unique<EngineImpl>(limits);
  EngineImpl &impl = *engine->impl_;
  // Install the wake state before any fallible construction so an engine that
  // fails here is destroyed cleanly through request_shutdown.
  impl.wake = std::move(wake);
  impl.wake_signal = std::move(wake_signal);
  install_started_backend(impl, limits, std::move(started).value());
  return ok(std::move(engine));
}

EngineAccess::Residency EngineAccess::residency(Engine &engine) {
  Residency residency;
  if (!engine.impl_) {
    return residency;
  }
  residency.live_slots = engine.impl_->ingress->cancel_cells();
  residency.outstanding_clients = engine.impl_->ingress->outstanding_handles();
  residency.outstanding_leases = engine.impl_->table->outstanding_leases();
  residency.queued_count = engine.impl_->ingress->queued_count();
  residency.queued_bytes = engine.impl_->ingress->queued_bytes();
  // `retained_charge` and `quarantine_charge` are the only owner-mutated state
  // this seam reads. Every write to them (publish commit, close/teardown
  // release, quarantine retain and the RequestState reset in recycle_terminals)
  // holds `charge_mutex`, so the scan is synchronized on both the scripted and
  // device owner paths. The ingress and table accessors above run first and are
  // never nested inside this lock, keeping it a leaf.
  {
    std::lock_guard<std::mutex> lock(engine.impl_->charge_mutex);
    const auto capacity = [&](const ChargeSet &set) -> std::uint64_t {
      std::uint64_t total = 0;
      if (!engine.impl_->ledger) {
        return 0;
      }
      for (const ChargeSet::Entry &entry : set.entries()) {
        const auto state = engine.impl_->ledger->allocation(entry.id);
        if (state) {
          total += state->capacity_bytes;
        }
      }
      return total;
    };
    for (const auto &state : engine.impl_->states) {
      if (state.retained_charge) {
        residency.retained_bytes += capacity(*state.retained_charge);
      }
      for (const ChargeSet &set : state.quarantine_charges) {
        residency.retained_bytes += capacity(set);
      }
    }
    if (engine.impl_->quarantined_step &&
        engine.impl_->quarantined_step->reservation) {
      residency.retained_bytes +=
          engine.impl_->quarantined_step->reservation->estimate()
              .extra_resident_bytes;
    }
  }
  return residency;
}

LedgerSnapshot EngineAccess::ledger_snapshot(const Engine &engine) {
  if (!engine.impl_ || !engine.impl_->ledger) {
    return LedgerSnapshot{};
  }
  return engine.impl_->ledger->snapshot();
}

std::uint64_t EngineAccess::budget_resident_bytes(Engine &engine) noexcept {
  if (!engine.impl_) {
    return 0;
  }
  // Compatibility diagnostic: the active step grant's resident component.
  // Materialized resident charges live in the ledger snapshot directly.
  return engine.impl_->inflight_resident_part.load(std::memory_order_acquire);
}

std::uint64_t
EngineAccess::budget_reserved_peak_bytes(Engine &engine) noexcept {
  if (!engine.impl_) {
    return 0;
  }
  // Compatibility diagnostic: the active grant's held temporary and margin.
  return engine.impl_->inflight_peak_part.load(std::memory_order_acquire);
}

EngineAccess::RequestTraceIdentity
EngineAccess::request_trace_identity(const RequestHandle &handle) {
  RequestTraceIdentity identity;
  if (!handle.control_) {
    return identity;
  }
  identity.slot = handle.control_->key.slot;
  identity.generation = handle.control_->key.generation;
  std::lock_guard<std::mutex> lock(handle.control_->dispatch_mutex);
  identity.dispatch_epoch = handle.control_->dispatch_identity.epoch;
  identity.dispatch_cursor_before =
      handle.control_->dispatch_identity.cursor_before;
  identity.dispatch_cursor_after =
      handle.control_->dispatch_identity.cursor_after;
  return identity;
}

EngineAccess::Diagnostics EngineAccess::diagnostics(Engine &engine) {
  Diagnostics diagnostics;
  if (!engine.impl_) {
    return diagnostics;
  }
  diagnostics.dispatches_while_busy =
      engine.impl_->dispatches_while_busy.load(std::memory_order_acquire);
  diagnostics.duplicate_terminals =
      engine.impl_->duplicate_terminals.load(std::memory_order_acquire);
  diagnostics.successful_restarts =
      engine.impl_->successful_restarts.load(std::memory_order_acquire);
  diagnostics.quarantined =
      engine.impl_->quarantined.load(std::memory_order_acquire);
  diagnostics.quarantine_status =
      engine.impl_->quarantine_status.load(std::memory_order_acquire);
  diagnostics.ledger_violations =
      engine.impl_->ledger_violations.load(std::memory_order_acquire);
  diagnostics.recorded_exposure_bytes =
      engine.impl_->recorded_exposure_bytes.load(std::memory_order_acquire);
  diagnostics.admission_open =
      !engine.impl_->quarantined.load(std::memory_order_acquire) &&
      !engine.impl_->ingress->closed();
  return diagnostics;
}

Result<void> EngineAccess::inject_pressure_sample(Engine &engine,
                                                  PressureSample sample) {
  if (!engine.impl_ || !engine.impl_->governor) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "engine: pressure policy is not configured"));
  }
  {
    std::lock_guard<std::mutex> lock(engine.impl_->pressure_mutex);
    engine.impl_->injected_pressure = sample;
  }
  wake_owner(*engine.impl_);
  return ok();
}

void EngineAccess::set_pressure_sample_source(
    Engine &engine, std::function<PressureSample()> source) {
  if (!engine.impl_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(engine.impl_->pressure_mutex);
    engine.impl_->pressure_source = std::move(source);
  }
  wake_owner(*engine.impl_);
}

EngineAccess::PressureDiagnostics
EngineAccess::pressure_diagnostics(Engine &engine) {
  PressureDiagnostics out;
  if (!engine.impl_) {
    return out;
  }
  std::lock_guard<std::mutex> lock(engine.impl_->pressure_mutex);
  out = engine.impl_->pressure_info;
  out.configured = engine.impl_->governor != nullptr;
  return out;
}

Result<void> EngineAccess::designate_low_priority(Engine &engine, RequestId id,
                                                  std::uint32_t priority) {
  if (!engine.impl_ || id == 0) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "engine: invalid request designation"));
  }
  std::lock_guard<std::mutex> lock(engine.impl_->controls_mutex);
  for (auto &control : engine.impl_->controls) {
    if (control && control->id == id) {
      control->pressure_priority.store(priority, std::memory_order_release);
      control->low_priority.store(true, std::memory_order_release);
      return ok();
    }
  }
  return fail<void>(Error(StatusCode::invalid_argument,
                          "engine: no live request with that id"));
}

Result<bool> EngineAccess::plain_drain(Engine &engine) {
  if (!engine.impl_ || !engine.impl_->worker) {
    return ok(false);
  }
  EngineImpl &impl = *engine.impl_;
  // The seam is used while the owner is idle; the command cell rejects a
  // concurrent post rather than stealing an owner command.
  const std::uint32_t leases_before = impl.table->outstanding_leases();
  auto posted = impl.worker->post_plain_drain();
  if (!posted) {
    return fail<bool>(posted.error());
  }
  auto reply = impl.worker->try_take_reply(std::chrono::seconds(2));
  if (!reply || reply->kind != execution::WorkerReply::Kind::teardown) {
    return fail<bool>(
        Error(StatusCode::timeout, "engine: plain drain did not answer"));
  }
  // An ordinary drain carries no destruction proof; observe whether it
  // actually released a retained device lease.
  const std::uint32_t leases_after = impl.table->outstanding_leases();
  return ok(leases_after < leases_before);
}

Result<ellm_telemetry> EngineAccess::backend_telemetry(Engine &engine) {
  if (!engine.impl_ || !engine.impl_->worker) {
    return fail<ellm_telemetry>(
        Error(StatusCode::unsupported_capability,
              "engine: no device worker for telemetry"));
  }
  EngineImpl &impl = *engine.impl_;
  auto posted = impl.worker->post_telemetry();
  if (!posted) {
    return fail<ellm_telemetry>(posted.error());
  }
  auto reply = impl.worker->try_take_reply(std::chrono::seconds(2));
  if (!reply || reply->kind != execution::WorkerReply::Kind::telemetry) {
    return fail<ellm_telemetry>(
        Error(StatusCode::timeout, "engine: telemetry did not answer"));
  }
  if (reply->status != StatusCode::ok) {
    return fail<ellm_telemetry>(
        Error(reply->status, "engine: backend telemetry failed"));
  }
  return ok(reply->telemetry);
}

Result<ellm_memory_sample> EngineAccess::backend_memory_sample(Engine &engine) {
  if (!engine.impl_ || !engine.impl_->worker) {
    return fail<ellm_memory_sample>(
        Error(StatusCode::unsupported_capability,
              "engine: no device worker for memory sample"));
  }
  EngineImpl &impl = *engine.impl_;
  auto posted = impl.worker->post_memory_sample();
  if (!posted) {
    return fail<ellm_memory_sample>(posted.error());
  }
  auto reply = impl.worker->try_take_reply(std::chrono::seconds(2));
  if (!reply || reply->kind != execution::WorkerReply::Kind::memory_sample) {
    return fail<ellm_memory_sample>(
        Error(StatusCode::timeout, "engine: memory sample did not answer"));
  }
  if (reply->status != StatusCode::ok) {
    return fail<ellm_memory_sample>(
        Error(reply->status, "engine: backend memory sample failed"));
  }
  return ok(reply->memory_sample);
}

Result<ellm_telemetry> EngineAccess::final_backend_telemetry(Engine &engine) {
  if (!engine.impl_ || !engine.impl_->worker) {
    return fail<ellm_telemetry>(
        Error(StatusCode::unsupported_capability,
              "engine: no device worker for final telemetry"));
  }
  auto telemetry = engine.impl_->worker->final_telemetry();
  if (!telemetry) {
    return fail<ellm_telemetry>(
        Error(StatusCode::timeout, "engine: worker has not stopped"));
  }
  return ok(*telemetry);
}

void EngineAccess::set_terminal_observer_for_test(Engine &engine,
                                                  TerminalObserver observer,
                                                  void *context) noexcept {
  if (!engine.impl_) {
    return;
  }
  std::lock_guard<std::mutex> lock(engine.impl_->terminal_observer_mutex);
  engine.impl_->terminal_observer = observer;
  engine.impl_->terminal_observer_context = context;
}

void EngineAccess::set_admission_hook_for_test(Engine &engine,
                                               AdmissionObserver observer,
                                               void *context) noexcept {
  if (engine.impl_ && engine.impl_->ingress) {
    engine.impl_->ingress->set_admission_hook_for_test(observer, context);
  }
}

void EngineAccess::set_record_transitions(Engine &engine, bool enabled) {
  if (engine.impl_) {
    engine.impl_->table->set_record_transitions_for_test(enabled);
  }
}

std::vector<TransitionRecord> EngineAccess::take_transitions(Engine &engine) {
  if (!engine.impl_) {
    return {};
  }
  return engine.impl_->table->take_transitions_for_test();
}

bool EngineAccess::wait_owner_idle(Engine &engine,
                                   std::chrono::milliseconds timeout) {
  if (!engine.impl_) {
    return false;
  }
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (engine.impl_->wake->idle.load(std::memory_order_acquire)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

Result<RequestHandle> Engine::submit(RequestSpec request) {
  return EngineAccess::submit_internal(*this, std::move(request), false);
}

Result<Event> Engine::poll(RequestHandle &handle,
                           std::chrono::milliseconds timeout) {
  if (!handle) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: moved-from handle"));
  }
  if (!handle.control_ || !handle.control_->mailbox) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: no reader attached"));
  }
  if (timeout.count() < 0) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: negative timeout"));
  }
  auto &mailbox = handle.control_->mailbox;
  std::unique_lock<std::mutex> lock(mailbox->mutex);
  if (mailbox->mailbox.consumed()) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: stream exhausted"));
  }
  const bool ready = mailbox->cv.wait_for(
      lock, timeout, [&mailbox] { return mailbox->mailbox.has_event(); });
  if (!ready) {
    return fail<Event>(Error(StatusCode::timeout, "engine: poll timeout"));
  }
  auto event = mailbox->mailbox.try_pop();
  if (event) {
    return event;
  }
  return fail<Event>(
      Error(StatusCode::invalid_argument, "engine: stream exhausted"));
}

void Engine::cancel(RequestId id) noexcept {
  std::shared_ptr<RequestControl> matched;
  {
    std::lock_guard<std::mutex> lock(impl_->controls_mutex);
    for (auto &control : impl_->controls) {
      if (control && control->id == id) {
        matched = control;
        break;
      }
    }
  }
  if (matched) {
    if (matched->gate) {
      std::lock_guard<std::mutex> lock(matched->gate->mutex);
      matched->gate->cancelled = true;
    }
    matched->cancel_requested.store(true, std::memory_order_release);
    wake_owner(*impl_);
  }
}

Result<void> Engine::shutdown(std::chrono::milliseconds timeout) {
  using Lifecycle = EngineImpl::Lifecycle;
  const Lifecycle state = impl_->lifecycle.load(std::memory_order_acquire);
  if (state == Lifecycle::unloaded) {
    // No worker or owner exists; closing an unloaded engine is immediate.
    impl_->lifecycle.store(Lifecycle::drained, std::memory_order_release);
    return ok();
  }
  if (state == Lifecycle::loaded) {
    impl_->lifecycle.store(Lifecycle::closing, std::memory_order_release);
  }
  request_shutdown(*impl_);
  // Serialize join across retries. Once owner_done is set the owner has
  // released done_mutex for the last time.
  std::unique_lock<std::mutex> lock(impl_->done_mutex);
  const bool finished = impl_->done_cv.wait_for(
      lock, timeout, [&impl = *impl_] { return impl.owner_done; });
  if (!finished)
    return fail<void>(Error(StatusCode::timeout, "engine: drain timed out"));
  impl_->owner_thread.request_stop();
  if (impl_->owner_thread.joinable()) {
    impl_->owner_thread.join();
  }
  impl_->lifecycle.store(Lifecycle::drained, std::memory_order_release);
  return ok();
}

} // namespace edgellm

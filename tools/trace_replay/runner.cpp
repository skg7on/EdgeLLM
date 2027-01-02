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

#include "trace_replay/runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "execution/device_worker.hpp"
#include "mock/executor.hpp"
#include "mock/memory.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/replay_control.hpp"
#include "trace_replay/trace.hpp"

#ifndef EDGELLM_SOURCE_DIR
#error "EDGELLM_SOURCE_DIR must be defined for the replay runner"
#endif

namespace edgellm::replay {
namespace {

using namespace std::chrono_literals;
using mock::Action;
using mock::ArrivalAction;
using mock::CancelAction;
using mock::DeadlineAction;
using mock::DeviceReadyAction;
using mock::EventQueue;
using mock::FaultRule;
using mock::FaultScript;
using mock::PressureAction;
using mock::ReaderPollAction;
using mock::ScheduledAction;
using mock::ShutdownAction;
using mock::Tick;

constexpr std::size_t kMaxObservations = 1U << 18;
constexpr auto kWatchdog = 30s;

TerminalReason to_terminal_reason(EndReason reason) noexcept {
  switch (reason) {
  case EndReason::max_tokens:
    return TerminalReason::max_tokens;
  case EndReason::eos:
    return TerminalReason::eos;
  case EndReason::stop:
    return TerminalReason::stop;
  case EndReason::cancelled:
    return TerminalReason::cancelled;
  case EndReason::deadline:
    return TerminalReason::deadline;
  case EndReason::slow_reader:
    return TerminalReason::slow_reader;
  case EndReason::shutdown:
    return TerminalReason::shutdown;
  case EndReason::failed:
    return TerminalReason::failed;
  }
  return TerminalReason::failed;
}

class ReplayController final : public ReplayControl {
public:
  explicit ReplayController(std::shared_ptr<mock::Simulation> simulation)
      : simulation_(std::move(simulation)) {}

  void worker_start() noexcept override {
    mock::detail::bind_thread_simulation(simulation_);
  }

  void checkpoint(ReplayPhase phase, ReplayCommandKey key) noexcept override {
    (void)key;
    std::unique_lock<std::mutex> lock(mutex_);
    switch (phase) {
    case ReplayPhase::owner_idle_park:
      owner_ = GateOwner::idle_parked;
      notify_change_locked();
      cv_.wait(lock,
               [&] { return free_run_ || aborted_ || idle_permits_ > 0; });
      if (aborted_) {
        owner_ = GateOwner::running;
        break;
      }
      if (!free_run_ && idle_permits_ > 0) {
        --idle_permits_;
      }
      owner_ = GateOwner::running;
      break;
    case ReplayPhase::owner_waiting_worker:
      owner_ = GateOwner::waiting_worker;
      notify_change_locked();
      cv_.wait(lock,
               [&] { return free_run_ || aborted_ || step_permits_ > 0; });
      if (aborted_) {
        owner_ = GateOwner::running;
        break;
      }
      if (!free_run_ && step_permits_ > 0) {
        --step_permits_;
      }
      owner_ = GateOwner::running;
      break;
    case ReplayPhase::worker_poll_pending:
      worker_ = GateWorker::poll_pending;
      reply_ready_ = false;
      pending_active_ = true;
      pending_key_ = key;
      ++pending_wait_seq_;
      notify_change_locked();
      cv_.wait(lock, [&] { return abort_poll_ || ready_permits_ > 0; });
      if (!abort_poll_ && ready_permits_ > 0) {
        --ready_permits_;
      }
      pending_active_ = false;
      worker_ = GateWorker::running;
      break;
    case ReplayPhase::worker_idle:
      worker_ = GateWorker::idle;
      notify_change_locked();
      break;
    case ReplayPhase::worker_command_begin:
      worker_ = GateWorker::busy;
      reply_ready_ = false;
      notify_change_locked();
      break;
    case ReplayPhase::worker_command_end:
      reply_ready_ = true;
      notify_change_locked();
      break;
    }
  }

  void observe(const ReplayObservation &observation) noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (observations_.size() >= kMaxObservations) {
      dropped_ = true;
      return;
    }
    observations_.push_back(observation);
  }

  bool abort_pending_poll() const noexcept override {
    return abort_poll_flag_.load(std::memory_order_acquire);
  }

  void reply_consumed() noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    reply_ready_ = false;
    notify_change_locked();
  }

  void release_owner_idle() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++idle_permits_;
    owner_ = GateOwner::running;
    notify_change_locked();
  }

  void release_owner_step() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++step_permits_;
    owner_ = GateOwner::running;
    notify_change_locked();
  }

  void release_device_ready() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    ++ready_permits_;
    pending_active_ = false;
    if (worker_ == GateWorker::poll_pending) {
      worker_ = GateWorker::running;
    }
    notify_change_locked();
  }

  void begin_free_run() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    free_run_ = true;
    notify_change_locked();
  }

  void begin_abort_poll() noexcept {
    abort_poll_flag_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    abort_poll_ = true;
    notify_change_locked();
  }

  void abort() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    aborted_ = true;
    notify_change_locked();
  }

  [[nodiscard]] bool aborted() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return aborted_;
  }

  [[nodiscard]] GateState state() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    GateState state;
    state.owner = owner_;
    state.worker = worker_;
    state.reply_ready = reply_ready_;
    state.free_run = free_run_;
    state.pending_active = pending_active_;
    state.pending_wait_seq = pending_wait_seq_;
    state.pending_slot = pending_key_.slot;
    state.pending_generation = pending_key_.generation;
    state.pending_epoch = pending_key_.epoch;
    state.pending_serial = pending_key_.serial;
    return state;
  }

  [[nodiscard]] std::pair<GateState, std::uint64_t> snapshot() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    GateState state;
    state.owner = owner_;
    state.worker = worker_;
    state.reply_ready = reply_ready_;
    state.free_run = free_run_;
    state.pending_active = pending_active_;
    state.pending_wait_seq = pending_wait_seq_;
    state.pending_slot = pending_key_.slot;
    state.pending_generation = pending_key_.generation;
    state.pending_epoch = pending_key_.epoch;
    state.pending_serial = pending_key_.serial;
    return {state, change_seq_};
  }

  bool wait_change_after(std::uint64_t sequence,
                         std::chrono::milliseconds timeout) noexcept {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] { return change_seq_ != sequence; });
    return true;
  }

  [[nodiscard]] std::vector<ReplayObservation> take_observations() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<ReplayObservation> out;
    out.swap(observations_);
    return out;
  }

  [[nodiscard]] bool dropped_observations() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
  }

  [[nodiscard]] const std::shared_ptr<mock::Simulation> &
  simulation() const noexcept {
    return simulation_;
  }

private:
  void notify_change_locked() noexcept {
    ++change_seq_;
    cv_.notify_all();
  }

  std::shared_ptr<mock::Simulation> simulation_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  GateOwner owner_ = GateOwner::starting;
  GateWorker worker_ = GateWorker::starting;
  bool reply_ready_ = false;
  std::uint64_t change_seq_ = 0;
  bool free_run_ = false;
  bool aborted_ = false;
  bool abort_poll_ = false;
  std::atomic<bool> abort_poll_flag_{false};
  std::uint64_t idle_permits_ = 0;
  std::uint64_t step_permits_ = 0;
  std::uint64_t ready_permits_ = 0;
  bool pending_active_ = false;
  std::uint64_t pending_wait_seq_ = 0;
  ReplayCommandKey pending_key_{};
  std::vector<ReplayObservation> observations_;
  bool dropped_ = false;
};

struct RequestRecord {
  std::uint64_t ordinal = 0;
  std::uint64_t arrival_id = 0;
  RequestId id = 0;
  std::uint64_t slot = 0;
  std::uint64_t generation = 0;
  RequestHandle handle;
  bool detached = false;
  bool terminal = false;
  std::uint64_t prompt_len = 0;
};

struct AllocKey {
  std::uint64_t device = 0;
  std::uint64_t allocation = 0;
  std::uint64_t generation = 0;

  [[nodiscard]] bool operator<(const AllocKey &other) const noexcept {
    if (device != other.device) {
      return device < other.device;
    }
    if (allocation != other.allocation) {
      return allocation < other.allocation;
    }
    return generation < other.generation;
  }
};

enum class ActionOutcome : std::uint8_t {
  none,
  executed,
  rejected,
  skipped,
  empty_poll,
};

constexpr std::uint64_t kMaxPendingReleases = 8;

struct CommandInfo {
  std::uint64_t ordinal = 0;
  std::uint64_t epoch = 0;
  std::uint64_t serial = 0;
  std::uint64_t step = 0;
  bool accepted = false;
  bool fenced = false;
  bool resolved = false;
  std::uint64_t accept_tick = 0;
  std::uint64_t predicted_ns = 0;
  std::uint64_t ready_tick = 0;
  std::uint64_t actual_ready_tick = 0;
  std::uint64_t handled_wait_seq = 0;
  std::uint64_t last_scheduled_wait_seq = 0;
  std::uint64_t releases = 0;
  std::uint64_t allocation = 0; // opaque allocation id bound at the fence
  std::uint64_t allocation_generation = 0;
  std::uint64_t device = 0; // opaque device id
};

class Runner {
public:
  Runner(const Profile &profile, TraceSink &sink, const RunOptions &options)
      : profile_(profile), sink_(sink), options_(options),
        checker_(
            Checker::Limits{profile.application_bytes, profile.slot_limit}) {}

  Result<RunSummary> execute(std::span<const mock::ScheduledAction> actions) {
    setup_base();
    EventQueue queue;
    input_action_count_ = actions.size();
    for (const ScheduledAction &action : actions) {
      if (auto pushed = queue.push(action.tick, action.action); !pushed) {
        return fail<RunSummary>(pushed.error());
      }
    }
    if (auto started = start_engine(); !started) {
      return fail<RunSummary>(started.error());
    }
    if (!settle()) {
      return fail_summary("initial settle failed");
    }
    if (!drain_observations()) {
      return fail_summary(error_.empty() ? "observation drain failed" : error_);
    }
    if (!emit_snapshot()) {
      return fail_summary("initial snapshot failed");
    }
    active_queue_ = &queue;
    while (!queue.empty()) {
      const ScheduledAction next = *queue.pop();
      current_tick_ = next.tick;
      current_action_ = next.insertion_serial;
      total_scheduled_ = std::max(total_scheduled_, current_action_);
      if (next.insertion_serial < highest_serial_popped_) {
        ++reordered_events_;
      }
      highest_serial_popped_ =
          std::max(highest_serial_popped_, next.insertion_serial);
      advance_clock(current_tick_);
      current_outcome_ = ActionOutcome::none;
      if (next.insertion_serial <= input_action_count_) {
        dispatched_input_serials_.push_back(next.insertion_serial);
      }
      if (!dispatch(next, queue, actions)) {
        return fail_summary(error_.empty() ? "action failed" : error_);
      }
      if (next.insertion_serial <= input_action_count_) {
        switch (current_outcome_) {
        case ActionOutcome::executed:
          ++input_executed_;
          break;
        case ActionOutcome::rejected:
          ++input_rejected_;
          break;
        case ActionOutcome::empty_poll:
          ++input_empty_polls_;
          break;
        case ActionOutcome::skipped:
        case ActionOutcome::none:
          ++input_skipped_;
          break;
        }
      } else {
        ++generated_events_;
      }
      ++summary_.actions;
    }
    active_queue_ = nullptr;
    if (!finalize()) {
      return fail_summary(error_.empty() ? "finalization failed" : error_);
    }
    if (engine_done_ && !teardown_emitted_) {
      if (!drain_observations()) {
        return fail_summary(error_.empty() ? "observation drain failed"
                                           : error_);
      }
      if (!emit_teardown_row()) {
        return fail_summary("teardown row failed");
      }
    }
    if (!drain_observations()) {
      return fail_summary(error_.empty() ? "observation drain failed" : error_);
    }
    if (!emit_snapshot(true)) {
      return fail_summary("final snapshot failed");
    }
    if (auto finished = simulation_->finish_fault_script(); !finished) {
      error_ = std::string(finished.error().context());
      return fail_summary(error_);
    }
    finish_checker();
    summary_.rows = rows_;
    summary_.scheduled = total_scheduled_;
    summary_.admissions = next_ordinal_ - 1;
    summary_.terminals = terminals_seen_;
    summary_.emitted = emitted_seen_;
    summary_.ready_releases = ready_releases_;
    summary_.stale_timers = stale_timers_;
    summary_.dropped =
        (controller_->dropped_observations() ? 1U : 0U) + sink_.dropped();
    summary_.input_executed = input_executed_;
    summary_.input_rejected = input_rejected_;
    summary_.input_skipped = input_skipped_;
    summary_.input_empty_polls = input_empty_polls_;
    summary_.input_attempts =
        input_executed_ + input_rejected_ + input_skipped_ + input_empty_polls_;
    summary_.generated_events = generated_events_;
    summary_.reordered_events = reordered_events_;
    summary_.fault_hits = simulation_->snapshot().fault_hits;
    summary_.submits = submits_;
    summary_.reserves = reserves_;
    summary_.preempts = preempts_;
    summary_.completes = completes_;
    summary_.failures = failures_;
    summary_.reclaims = reclaims_;
    summary_.cancels = cancels_;
    summary_.stops = stops_;
    for (const auto &[arrival, ordinal] : arrival_ordinals_) {
      summary_.arrival_ordinals.emplace_back(arrival, ordinal);
    }
    summary_.dispatched_input_serials = dispatched_input_serials_;
    summary_.row_input_prefix = row_input_prefix_;
    summary_.emitted_tokens = emitted_tokens_;
    summary_.digest = sink_.digest();
    summary_.invariants_ok = !violation_.has_value();
    summary_.ok = summary_.invariants_ok && summary_.dropped == 0 &&
                  summary_.violations == 0;
    return ok(std::move(summary_));
  }

private:
  void setup_base() {
    registry_ = std::make_unique<BackendRegistry>();
    if (auto registered = register_builtins(*registry_); !registered) {
      std::terminate();
    }
    auto script = FaultScript::from(std::span<const FaultRule>(
        options_.faults.data(), options_.faults.size()));
    if (!script) {
      std::terminate();
    }
    auto simulation =
        mock::Simulation::from(mock::SimulationLimits{profile_.device_bytes},
                               std::move(script).value());
    if (!simulation) {
      std::terminate();
    }
    simulation_ = simulation.value();
    controller_ = std::make_shared<ReplayController>(simulation_);
    clock_ = std::make_shared<ManualClock>();
  }

  Result<void> start_engine() {
    RawLimits raw;
    raw.slots = profile_.slots;
    raw.ingress_count = profile_.ingress_count;
    raw.ingress_bytes = profile_.ingress_bytes;
    raw.mailbox_tokens = profile_.mailbox_tokens;
    raw.max_prompt_tokens = profile_.max_prompt_tokens;
    raw.max_prompt_bytes = profile_.max_prompt_bytes;
    raw.max_new_tokens = profile_.max_new_tokens;
    raw.context = profile_.context;
    raw.vocab_size = profile_.vocab_size;
    raw.seed = profile_.seed;
    auto limits = EngineLimits::from(raw);
    if (!limits) {
      return fail<void>(limits.error());
    }
    std::string root = EDGELLM_SOURCE_DIR;
    auto source = ModelSource::from_paths(
        root + "/fixtures/tiny-gqa/manifest.json", root + "/fixtures/tiny-gqa");
    if (!source) {
      return fail<void>(source.error());
    }
    ProfileRequest request;
    request.state_mode = ELLM_STATE_MODE_DENSE;
    request.layout_id = ELLM_LAYOUT_DENSE;
    request.dtype = ELLM_DTYPE_F32;
    request.page_span = 0;
    request.batch = 1;
    request.query = profile_.query_limit;
    request.context = profile_.context;
    request.required_features = ELLM_FEATURE_DENSE;
    std::optional<PressureLimits> pressure = PressureLimits{90, 70};
    auto config = execution::BackendConfig::make(
        std::move(*registry_), "mock", std::move(source).value(), request,
        profile_.application_bytes, profile_.query_limit, options_.eos,
        pressure, controller_);
    if (!config) {
      return fail<void>(config.error());
    }
    if (options_.id_start != 0) {
      // Seed the global request-ID source to perturb identity allocation
      // between independent runs without changing the ordered stream.
      IdSource source;
      source.set_for_test(options_.id_start);
    }
    auto started = EngineAccess::start_backend(limits.value(), clock_,
                                               std::move(config).value());
    if (!started) {
      return fail<void>(started.error());
    }
    engine_ = std::move(started).value();
    return ok();
  }

  void advance_clock(Tick tick) {
    if (tick <= clock_tick_) {
      return;
    }
    clock_tick_ = tick;
    clock_->set(
        Deadline(std::chrono::nanoseconds(static_cast<std::int64_t>(tick))));
  }

  bool settle() {
    const auto watchdog = std::chrono::steady_clock::now() + kWatchdog;
    while (true) {
      if (controller_->aborted()) {
        return false;
      }
      const auto snapshot = controller_->snapshot();
      const GateState &state = snapshot.first;
      if (state.free_run) {
        return settle_shutdown(true);
      }
      if (state.owner == GateOwner::idle_parked &&
          state.worker == GateWorker::idle) {
        return true;
      }
      if (state.owner == GateOwner::waiting_worker &&
          state.worker == GateWorker::poll_pending) {
        return true;
      }
      if (state.owner == GateOwner::waiting_worker && state.reply_ready) {
        controller_->release_owner_step();
        continue;
      }
      if (std::chrono::steady_clock::now() > watchdog) {
        error_ = "replay: settle watchdog expired";
        return false;
      }
      if (options_.perturb_scheduling) {
        std::this_thread::sleep_for(
            std::chrono::microseconds(17 + (options_.perturb_seed % 29)));
      }
      controller_->wait_change_after(snapshot.second, 1ms);
    }
  }

  bool settle_shutdown(bool allow_pending_stable) {
    const auto watchdog = std::chrono::steady_clock::now() + kWatchdog;
    while (true) {
      if (engine_ && engine_->shutdown(0ms).has_value()) {
        engine_done_ = true;
        return true;
      }
      const auto snapshot = controller_->snapshot();
      const GateState &state = snapshot.first;
      if (allow_pending_stable && state.worker == GateWorker::poll_pending &&
          !state.reply_ready) {
        return true;
      }
      if (std::chrono::steady_clock::now() > watchdog) {
        error_ = "replay: shutdown watchdog expired";
        return false;
      }
      controller_->wait_change_after(snapshot.second, 1ms);
    }
  }

  bool finalize() {
    if (engine_ && engine_done_) {
      return true;
    }
    if (!shutdown_requested_) {
      if (engine_ && !engine_->shutdown(0ms).has_value()) {
        shutdown_requested_ = true;
        controller_->begin_free_run();
      } else if (engine_) {
        shutdown_requested_ = true;
        engine_done_ = true;
        controller_->begin_free_run();
        return true;
      }
    }
    if (!engine_done_) {
      // A pending poll with no remaining scheduled readiness cannot complete;
      // resolve it as a device loss so verified teardown can retire owners.
      const GateState state = controller_->state();
      if (state.worker == GateWorker::poll_pending ||
          state.worker == GateWorker::running ||
          state.worker == GateWorker::busy) {
        controller_->begin_abort_poll();
      }
      if (!settle_shutdown(false)) {
        return false;
      }
    }
    return true;
  }

  bool dispatch(const ScheduledAction &scheduled, EventQueue &queue,
                std::span<const mock::ScheduledAction> original) {
    (void)original;
    switch (scheduled.event_class) {
    case mock::EventClass::shutdown:
      return handle_shutdown();
    case mock::EventClass::cancel_detach:
      return handle_cancel(std::get<CancelAction>(scheduled.action));
    case mock::EventClass::deadline:
      return handle_deadline(std::get<DeadlineAction>(scheduled.action));
    case mock::EventClass::pressure:
      return handle_pressure(std::get<PressureAction>(scheduled.action));
    case mock::EventClass::device_ready:
      return handle_device_ready(std::get<DeviceReadyAction>(scheduled.action));
    case mock::EventClass::arrival:
      return handle_arrival(std::get<ArrivalAction>(scheduled.action), queue,
                            scheduled);
    case mock::EventClass::reader_poll:
      return handle_reader_poll(std::get<ReaderPollAction>(scheduled.action));
    }
    return false;
  }

  bool handle_arrival(const ArrivalAction &action, EventQueue &queue,
                      const ScheduledAction &scheduled_action) {
    (void)scheduled_action;
    std::vector<TokenId> prompt;
    const std::uint32_t count = action.prompt_len;
    prompt.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
      prompt.push_back(static_cast<TokenId>((action.arrival_id * 13U + index) %
                                            mock::kVocabSize));
    }
    std::uint32_t max_new = action.max_new_tokens;
    if (max_new == 0) {
      max_new = profile_.max_new_tokens;
    }
    Deadline deadline = Deadline::max();
    if (action.deadline_delay_ns != 0) {
      auto end = mock::add_ticks(current_tick_, action.deadline_delay_ns);
      if (!end) {
        error_ = "replay: arrival deadline overflow";
        return false;
      }
      deadline = Deadline(
          std::chrono::nanoseconds(static_cast<std::int64_t>(end.value())));
    }
    auto spec =
        RequestSpec::from(std::move(prompt), max_new, SamplingOptions::greedy(),
                          0, deadline, profile_.seed + action.arrival_id);
    if (!spec) {
      Transition row;
      row.kind = TransitionKind::arrival_rejected;
      row.reason = TerminalReason::none;
      row.status = spec.error().code();
      ++summary_.rejected;
      current_outcome_ = ActionOutcome::rejected;
      if (!append_row(row)) {
        return false;
      }
      return after_action();
    }
    auto submitted = engine_->submit(std::move(spec).value());
    if (!submitted) {
      Transition row;
      row.kind = TransitionKind::arrival_rejected;
      row.status = submitted.error().code();
      ++summary_.rejected;
      current_outcome_ = ActionOutcome::rejected;
      if (!append_row(row)) {
        return false;
      }
      return after_action();
    }
    RequestHandle handle = std::move(submitted).value();
    const auto identity = EngineAccess::request_trace_identity(handle);
    RequestRecord record;
    record.ordinal = next_ordinal_++;
    record.arrival_id = action.arrival_id;
    record.id = handle.id();
    record.slot = identity.slot;
    record.generation = identity.generation;
    record.prompt_len = action.prompt_len;
    record.handle = std::move(handle);
    requests_.emplace(record.ordinal, std::move(record));
    RequestRecord &stored = requests_.at(next_ordinal_ - 1);
    slot_ordinals_[{stored.slot, stored.generation}] = stored.ordinal;
    id_ordinals_[stored.id] = stored.ordinal;
    arrival_ordinals_[stored.arrival_id] = stored.ordinal;
    simulation_->bind_request(stored.slot, stored.generation,
                              stored.arrival_id);
    if (action.low_priority) {
      (void)EngineAccess::designate_low_priority(*engine_, stored.id, 1);
    }
    mutated_ = true;
    {
      Transition row;
      row.kind = TransitionKind::admit;
      row.request = stored.ordinal;
      row.slot = stored.slot;
      row.generation = stored.generation;
      row.cursor_after.prompt_len = stored.prompt_len;
      row.cursor_after.history_len = stored.prompt_len;
      if (!append_row(row)) {
        return false;
      }
    }
    if (action.deadline_delay_ns != 0) {
      auto end = mock::add_ticks(current_tick_, action.deadline_delay_ns);
      if (!end) {
        error_ = "replay: arrival deadline overflow";
        return false;
      }
      auto pushed = queue.push(
          end.value(), DeadlineAction{stored.ordinal, stored.generation});
      if (!pushed) {
        error_ = "replay: deadline scheduling failed";
        return false;
      }
      total_scheduled_ =
          std::max(total_scheduled_, queue.size() + current_action_);
    }
    wake_owner_for_action();
    if (!settle()) {
      return false;
    }
    current_outcome_ = ActionOutcome::executed;
    if (!drain_observations()) {
      return false;
    }
    return after_action();
  }

  bool handle_cancel(const CancelAction &action) {
    auto found = requests_.end();
    if (action.arrival_id != 0) {
      const auto mapped = arrival_ordinals_.find(action.arrival_id);
      if (mapped != arrival_ordinals_.end()) {
        found = requests_.find(mapped->second);
      }
    } else {
      found = requests_.find(action.request);
      if (found != requests_.end() &&
          found->second.generation != action.generation) {
        found = requests_.end();
      }
    }
    if (found == requests_.end()) {
      ++stale_timers_;
      current_outcome_ = ActionOutcome::skipped;
      return ok_after_noop();
    }
    RequestRecord &record = found->second;
    if (record.terminal) {
      ++stale_timers_;
      current_outcome_ = ActionOutcome::skipped;
      return ok_after_noop();
    }
    current_outcome_ = ActionOutcome::executed;
    mutated_ = true;
    if (action.detach) {
      Transition row;
      row.kind = TransitionKind::detach;
      row.request = record.ordinal;
      row.slot = record.slot;
      row.generation = record.generation;
      if (!append_row(row)) {
        return false;
      }
      record.detached = true;
      record.handle.reset();
    } else {
      Transition row;
      row.kind = TransitionKind::cancel;
      row.request = record.ordinal;
      row.slot = record.slot;
      row.generation = record.generation;
      if (!append_row(row)) {
        return false;
      }
      engine_->cancel(record.id);
    }
    wake_owner_for_action();
    if (!settle()) {
      return false;
    }
    if (!drain_observations()) {
      return false;
    }
    return after_action();
  }

  bool handle_deadline(const DeadlineAction &action) {
    auto found = requests_.end();
    if (action.arrival_id != 0) {
      const auto mapped = arrival_ordinals_.find(action.arrival_id);
      if (mapped != arrival_ordinals_.end()) {
        found = requests_.find(mapped->second);
      }
    } else {
      found = requests_.find(action.request);
      if (found != requests_.end() &&
          found->second.generation != action.generation) {
        found = requests_.end();
      }
    }
    if (found == requests_.end() || found->second.terminal) {
      // Expired stale timer: consumed without touching a reused slot.
      ++stale_timers_;
      current_outcome_ = ActionOutcome::skipped;
      return ok_after_noop();
    }
    current_outcome_ = ActionOutcome::executed;
    mutated_ = true;
    Transition row;
    row.kind = TransitionKind::deadline;
    row.request = found->second.ordinal;
    row.slot = found->second.slot;
    row.generation = found->second.generation;
    if (!append_row(row)) {
      return false;
    }
    wake_owner_for_action();
    if (!settle()) {
      return false;
    }
    if (!drain_observations()) {
      return false;
    }
    return after_action();
  }

  bool handle_pressure(const PressureAction &action) {
    current_outcome_ = ActionOutcome::executed;
    mutated_ = true;
    Transition row;
    row.kind = TransitionKind::pressure;
    if (!append_row(row)) {
      return false;
    }
    const auto before = EngineAccess::pressure_diagnostics(*engine_).preempted;
    PressureSample sample;
    sample.fresh = true;
    sample.footprint_available = true;
    sample.footprint_bytes = action.footprint_bytes;
    sample.pressure_available = false;
    sample.pressure = PressureLevel::normal;
    sample.safety_blocked = false;
    if (auto injected = EngineAccess::inject_pressure_sample(*engine_, sample);
        !injected) {
      error_ = "replay: pressure injection failed";
      return false;
    }
    wake_owner_for_action();
    if (!settle()) {
      return false;
    }
    current_outcome_ = ActionOutcome::executed;
    if (!drain_observations()) {
      return false;
    }
    (void)before;
    return after_action();
  }

  bool handle_device_ready(const DeviceReadyAction &action) {
    const GateState state = controller_->state();
    if (!state.pending_active) {
      current_outcome_ = ActionOutcome::skipped;
      return after_action();
    }
    const auto mapped =
        slot_ordinals_.find({state.pending_slot, state.pending_generation});
    if (mapped == slot_ordinals_.end()) {
      current_outcome_ = ActionOutcome::skipped;
      return after_action();
    }
    const std::uint64_t ordinal = mapped->second;
    auto command_it = commands_.find({ordinal, state.pending_serial});
    if (command_it == commands_.end() ||
        command_it->second.epoch != state.pending_epoch ||
        command_it->second.resolved || command_it->second.fenced ||
        !command_it->second.accepted) {
      current_outcome_ = ActionOutcome::skipped;
      return after_action();
    }
    CommandInfo &command = command_it->second;
    const RequestRecord &record = requests_.at(ordinal);
    if (action.request != record.arrival_id || action.step != command.step ||
        action.command != command.serial) {
      // Stale or foreign readiness identity is ignored.
      current_outcome_ = ActionOutcome::skipped;
      return after_action();
    }
    if (current_tick_ < command.ready_tick) {
      // Readiness cannot precede the accepted command's checked virtual cost.
      current_outcome_ = ActionOutcome::skipped;
      return after_action();
    }
    ++ready_releases_;
    ++command.releases;
    command.handled_wait_seq = state.pending_wait_seq;
    command.actual_ready_tick = current_tick_;
    mutated_ = true;
    controller_->release_device_ready();
    if (!settle()) {
      return false;
    }
    Transition row;
    row.kind = TransitionKind::device_ready;
    row.request = ordinal;
    row.slot = state.pending_slot;
    row.generation = state.pending_generation;
    row.epoch = state.pending_epoch;
    row.command = state.pending_serial;
    row.predicted_ns = command.predicted_ns;
    row.actual_ns = current_tick_ >= command.accept_tick
                        ? current_tick_ - command.accept_tick
                        : 0;
    if (!append_row(row)) {
      return false;
    }
    current_outcome_ = ActionOutcome::executed;
    if (!drain_observations()) {
      return false;
    }
    return after_action();
  }

  bool handle_reader_poll(const ReaderPollAction &action) {
    auto found = requests_.end();
    if (action.arrival_id != 0) {
      const auto mapped = arrival_ordinals_.find(action.arrival_id);
      if (mapped != arrival_ordinals_.end()) {
        found = requests_.find(mapped->second);
      }
    } else {
      found = requests_.find(action.request);
    }
    if (found == requests_.end() || found->second.detached ||
        !found->second.handle) {
      current_outcome_ = ActionOutcome::skipped;
      return after_action();
    }
    RequestRecord &record = found->second;
    auto event = engine_->poll(record.handle, 0ms);
    if (event) {
      current_outcome_ = ActionOutcome::executed;
      Transition row;
      row.kind = TransitionKind::deliver;
      row.request = record.ordinal;
      row.slot = record.slot;
      row.generation = record.generation;
      bool terminal_delivered = false;
      if (const auto *token = std::get_if<TokenEvent>(&event.value())) {
        row.position = token->position;
        row.token = -1;
      } else {
        const auto &terminal = std::get<TerminalEvent>(event.value());
        row.reason = to_terminal_reason(terminal.reason());
        row.status = terminal.status();
        terminal_delivered = true;
      }
      if (!append_row(row)) {
        return false;
      }
      if (terminal_delivered) {
        // The reader observed its single terminal and releases the client
        // handle so the owner can recycle the terminal slot.
        record.terminal = true;
        record.handle.reset();
        wake_owner_for_action();
        if (!settle()) {
          return false;
        }
        if (!drain_observations()) {
          return false;
        }
      }
    } else if (event.error().code() == StatusCode::timeout &&
               !record.terminal) {
      // A live pending request returned no event: this is waiting at the API
      // boundary, reported separately and never counted as an operation.
      current_outcome_ = ActionOutcome::empty_poll;
    } else {
      current_outcome_ = ActionOutcome::skipped;
      if (event.error().code() == StatusCode::invalid_argument) {
        record.handle.reset();
      }
    }
    return after_action();
  }

  bool handle_shutdown() {
    current_outcome_ = ActionOutcome::executed;
    mutated_ = true;
    Transition row;
    row.kind = TransitionKind::stop;
    row.reason = TerminalReason::shutdown;
    if (!append_row(row)) {
      return false;
    }
    shutdown_requested_ = true;
    if (engine_ && !engine_done_) {
      if (engine_->shutdown(0ms).has_value()) {
        engine_done_ = true;
      }
    }
    controller_->begin_free_run();
    if (!engine_done_ && !settle_shutdown(true)) {
      return false;
    }
    if (!drain_observations()) {
      return false;
    }
    if (engine_done_ && !teardown_emitted_) {
      if (!emit_teardown_row()) {
        return false;
      }
    }
    return after_action();
  }

  bool ok_after_noop() {
    if (!drain_observations()) {
      return false;
    }
    return after_action();
  }

  bool after_action() {
    if (!ensure_pending_readiness()) {
      return false;
    }
    if (!check_preempted()) {
      return false;
    }
    if (engine_done_ && !teardown_emitted_) {
      if (!emit_teardown_row()) {
        return false;
      }
      if (!drain_observations()) {
        return false;
      }
    }
    if (mutated_) {
      mutated_ = false;
      return emit_snapshot();
    }
    return true;
  }

  bool ensure_pending_readiness() {
    const GateState state = controller_->state();
    if (!state.pending_active || active_queue_ == nullptr) {
      return true;
    }
    const auto mapped =
        slot_ordinals_.find({state.pending_slot, state.pending_generation});
    if (mapped == slot_ordinals_.end()) {
      return true;
    }
    auto command_it = commands_.find({mapped->second, state.pending_serial});
    if (command_it == commands_.end() ||
        command_it->second.epoch != state.pending_epoch ||
        command_it->second.resolved || command_it->second.fenced ||
        !command_it->second.accepted) {
      return true;
    }
    CommandInfo &command = command_it->second;
    if (state.pending_wait_seq <= command.handled_wait_seq ||
        state.pending_wait_seq <= command.last_scheduled_wait_seq ||
        command.releases >= kMaxPendingReleases) {
      return true;
    }
    Tick next_tick = current_tick_ + 1;
    if (next_tick <= current_tick_) {
      error_ = "replay: readiness tick overflow";
      return false;
    }
    const RequestRecord &record = requests_.at(mapped->second);
    auto pushed = active_queue_->push(
        next_tick,
        DeviceReadyAction{record.arrival_id, command.step, command.serial});
    if (!pushed) {
      error_ = "replay: repeated readiness scheduling failed";
      return false;
    }
    command.last_scheduled_wait_seq = state.pending_wait_seq;
    return true;
  }

  bool check_preempted() {
    if (!engine_ || engine_done_) {
      return true;
    }
    const auto diagnostics = EngineAccess::pressure_diagnostics(*engine_);
    if (diagnostics.preempted <= reported_preempted_) {
      return true;
    }
    reported_preempted_ = diagnostics.preempted;
    Transition preempt;
    preempt.kind = TransitionKind::preempt;
    if (diagnostics.last_victim) {
      const auto mapped = id_ordinals_.find(*diagnostics.last_victim);
      if (mapped != id_ordinals_.end()) {
        preempt.request = mapped->second;
        const auto &record = requests_.at(mapped->second);
        preempt.slot = record.slot;
        preempt.generation = record.generation;
      }
    }
    return append_row(preempt);
  }

  void wake_owner_for_action() {
    const GateState state = controller_->state();
    if (state.owner == GateOwner::idle_parked) {
      controller_->release_owner_idle();
    } else if (state.owner == GateOwner::waiting_worker) {
      controller_->release_owner_step();
    }
  }

  bool append_row(Transition row) {
    if (row.action == 0) {
      row.action = current_action_;
    }
    row_input_prefix_.push_back(
        static_cast<std::uint32_t>(dispatched_input_serials_.size()));
    row.seq = ++rows_;
    row.time_ns = current_tick_;
    row.session = 1;
    if (!violation_) {
      if (auto failed = checker_.observe(row)) {
        violation_ = failed;
        ++summary_.violations;
        if (!summary_.first_violation) {
          summary_.first_violation = failed;
        }
      }
    }
    if (row.kind == TransitionKind::publish_terminal) {
      ++terminals_seen_;
    }
    if (row.kind == TransitionKind::emit) {
      ++emitted_seen_;
    }
    switch (row.kind) {
    case TransitionKind::admit:
      ++submits_;
      break;
    case TransitionKind::lease_acquire:
      ++reserves_;
      break;
    case TransitionKind::preempt:
      ++preempts_;
      break;
    case TransitionKind::complete:
      if (row.committed) {
        ++completes_;
      } else {
        ++failures_;
      }
      break;
    case TransitionKind::physical_close:
      ++reclaims_;
      break;
    case TransitionKind::cancel:
      ++cancels_;
      break;
    case TransitionKind::stop:
      ++stops_;
      break;
    default:
      break;
    }
    if (auto written = sink_.append(row); !written) {
      error_ = "replay: trace sink append failed";
      return false;
    }
    return true;
  }

  bool emit_snapshot(bool final_snapshot = false) {
    const LedgerSnapshot ledger = EngineAccess::ledger_snapshot(*engine_);
    const auto residency = EngineAccess::residency(*engine_);
    const mock::DeviceSnapshot physical = simulation_->snapshot();
    Transition row;
    row.kind = TransitionKind::snapshot;
    row.resident_balance = ledger.resident;
    row.pending_balance = ledger.pending;
    row.retiring_balance = ledger.retiring;
    row.slot_balance = ledger.slots;
    row.lease_balance = residency.outstanding_leases;
    row.resident_delta = static_cast<std::int64_t>(row.resident_balance) -
                         static_cast<std::int64_t>(previous_resident_);
    row.pending_delta = static_cast<std::int64_t>(row.pending_balance) -
                        static_cast<std::int64_t>(previous_pending_);
    row.retiring_delta = static_cast<std::int64_t>(row.retiring_balance) -
                         static_cast<std::int64_t>(previous_retiring_);
    row.slot_delta = static_cast<std::int64_t>(row.slot_balance) -
                     static_cast<std::int64_t>(previous_slots_);
    row.lease_delta = static_cast<std::int64_t>(row.lease_balance) -
                      static_cast<std::int64_t>(previous_leases_);
    previous_resident_ = row.resident_balance;
    previous_pending_ = row.pending_balance;
    previous_retiring_ = row.retiring_balance;
    previous_slots_ = row.slot_balance;
    previous_leases_ = row.lease_balance;
    row.ledger_peak = ledger.peak;
    row.active_grants = ledger.active_grants;
    if (final_snapshot && options_.synthetic_drain_leak) {
      row.active_grants = 5;
    }
    row.class_resident = ledger.class_resident_bytes;
    row.cap_bytes = ledger.byte_limit;
    row.slot_limit_bytes = ledger.slot_limit;
    row.physical_live = physical.live_bytes;
    row.physical_peak = physical.peak_bytes;
    row.physical_limit = physical.limit_bytes;
    row.handles = physical.handles_by_kind;
    return append_row(row);
  }

  bool emit_teardown_row() {
    if (teardown_emitted_) {
      return true;
    }
    teardown_emitted_ = true;
    Transition row;
    row.kind = TransitionKind::teardown_destroyed;
    row.proof = proof_context_destroyed;
    row.proof_device = device_domain_;
    return append_row(row);
  }

  bool drain_observations() {
    const std::vector<ReplayObservation> observations =
        controller_->take_observations();
    for (const ReplayObservation &observation : observations) {
      if (!convert_observation(observation)) {
        return false;
      }
    }
    return true;
  }

  bool attach_observation_identity(const ReplayObservation &observation,
                                   Transition &row) {
    const bool tagged = observation.slot != 0 || observation.generation != 0 ||
                        observation.serial != 0;
    if (!tagged) {
      return true;
    }
    const auto mapped =
        slot_ordinals_.find({observation.slot, observation.generation});
    if (mapped == slot_ordinals_.end() || observation.serial == 0 ||
        observation.epoch == 0) {
      error_ = "replay: allocation for unknown request identity";
      return false;
    }
    row.request = mapped->second;
    row.slot = observation.slot;
    row.generation = observation.generation;
    row.epoch = observation.epoch;
    row.command = observation.serial;
    return true;
  }

  bool convert_observation(const ReplayObservation &observation) {
    switch (observation.kind) {
    case ReplayObservationKind::allocation_acquired: {
      const auto device_found = device_ids_.find(observation.device);
      if (device_found == device_ids_.end()) {
        device_ids_[observation.device] = next_device_++;
      }
      device_domain_ = device_ids_[observation.device];
      const AllocKey key{observation.device, observation.allocation,
                         observation.allocation_generation};
      if (alloc_ids_.count(key) == 0) {
        alloc_ids_[key] = next_allocation_++;
      }
      Transition row;
      row.kind = TransitionKind::allocate;
      row.device = device_ids_[observation.device];
      row.allocation = alloc_ids_[key];
      row.allocation_generation = observation.allocation_generation;
      row.capacity_bytes = observation.capacity_bytes;
      row.allocation_class = observation.allocation_class;
      row.epoch = observation.epoch;
      if (!attach_observation_identity(observation, row)) {
        return false;
      }
      return append_row(row);
    }
    case ReplayObservationKind::physical_release: {
      const AllocKey key{observation.device, observation.allocation,
                         observation.allocation_generation};
      const auto found = alloc_ids_.find(key);
      if (found == alloc_ids_.end()) {
        error_ = "replay: physical release of unknown allocation";
        return false;
      }
      Transition row;
      row.kind = TransitionKind::physical_close;
      const auto device_found = device_ids_.find(observation.device);
      row.device = device_found == device_ids_.end() ? 0 : device_found->second;
      row.allocation = found->second;
      row.allocation_generation = observation.allocation_generation;
      row.proof = proof_physical_release;
      if (!attach_observation_identity(observation, row)) {
        return false;
      }
      return append_row(row);
    }
    case ReplayObservationKind::command_leased: {
      const auto mapped =
          slot_ordinals_.find({observation.slot, observation.generation});
      if (mapped == slot_ordinals_.end() || observation.serial == 0 ||
          observation.epoch == 0) {
        error_ = "replay: lease for unknown request identity";
        return false;
      }
      const std::uint64_t ordinal = mapped->second;
      const auto key = std::make_pair(ordinal, observation.serial);
      if (commands_.count(key) != 0) {
        error_ = "replay: duplicate command identity";
        return false;
      }
      CommandInfo command;
      command.ordinal = ordinal;
      command.epoch = observation.epoch;
      command.serial = observation.serial;
      command.step = ++request_commands_[ordinal];
      commands_.emplace(key, command);
      Transition row;
      row.kind = TransitionKind::lease_acquire;
      row.request = ordinal;
      row.slot = observation.slot;
      row.generation = observation.generation;
      row.epoch = observation.epoch;
      row.command = observation.serial;
      return append_row(row);
    }
    case ReplayObservationKind::command_accepted: {
      const auto mapped =
          slot_ordinals_.find({observation.slot, observation.generation});
      if (mapped == slot_ordinals_.end()) {
        error_ = "replay: acceptance for unknown request identity";
        return false;
      }
      const std::uint64_t ordinal = mapped->second;
      auto command_it = commands_.find({ordinal, observation.serial});
      if (command_it == commands_.end() ||
          command_it->second.epoch != observation.epoch ||
          command_it->second.accepted) {
        error_ = "replay: acceptance for unknown command identity";
        return false;
      }
      CommandInfo &command = command_it->second;
      command.accepted = true;
      command.accept_tick = current_tick_;
      auto cost =
          mock::cost_ns(profile_.costs, mock::Shape{observation.query_count,
                                                    observation.prior_kv, 1});
      if (!cost) {
        error_ = "replay: checked step cost rejected: " +
                 std::string(cost.error().context());
        return false;
      }
      command.predicted_ns = cost.value();
      auto ready = mock::add_ticks(current_tick_, cost.value());
      if (!ready) {
        error_ = "replay: readiness time overflow";
        return false;
      }
      command.ready_tick = ready.value();
      const RequestRecord &record = requests_.at(ordinal);
      if (active_queue_ != nullptr) {
        auto pushed = active_queue_->push(
            command.ready_tick,
            DeviceReadyAction{record.arrival_id, command.step, command.serial});
        if (!pushed) {
          error_ = "replay: readiness scheduling failed";
          return false;
        }
      }
      const GateState state = controller_->state();
      if (state.pending_active && state.pending_slot == observation.slot &&
          state.pending_generation == observation.generation &&
          state.pending_epoch == observation.epoch &&
          state.pending_serial == observation.serial) {
        command.last_scheduled_wait_seq = state.pending_wait_seq;
      }
      Transition row;
      row.kind = TransitionKind::submit_proof;
      row.request = ordinal;
      row.slot = observation.slot;
      row.generation = observation.generation;
      row.epoch = observation.epoch;
      row.command = observation.serial;
      row.status = StatusCode::ok;
      return append_row(row);
    }
    case ReplayObservationKind::command_no_work: {
      const auto mapped =
          slot_ordinals_.find({observation.slot, observation.generation});
      if (mapped == slot_ordinals_.end()) {
        error_ = "replay: no-work for unknown request identity";
        return false;
      }
      const std::uint64_t ordinal = mapped->second;
      auto command_it = commands_.find({ordinal, observation.serial});
      if (command_it == commands_.end() ||
          command_it->second.epoch != observation.epoch) {
        error_ = "replay: no-work for unknown command identity";
        return false;
      }
      if (command_it->second.fenced || command_it->second.resolved) {
        error_ = "replay: duplicate command resolution";
        return false;
      }
      command_it->second.resolved = true;
      Transition row;
      row.kind = TransitionKind::rollback_no_work;
      row.request = ordinal;
      row.slot = observation.slot;
      row.generation = observation.generation;
      row.epoch = observation.epoch;
      row.command = observation.serial;
      row.proof = proof_proven_no_work;
      row.status = StatusCode::ok;
      return append_row(row);
    }
    case ReplayObservationKind::command_fenced: {
      const auto mapped =
          slot_ordinals_.find({observation.slot, observation.generation});
      if (mapped == slot_ordinals_.end()) {
        error_ = "replay: fence for unknown request identity";
        return false;
      }
      const std::uint64_t ordinal = mapped->second;
      auto command_it = commands_.find({ordinal, observation.serial});
      if (command_it == commands_.end() ||
          command_it->second.epoch != observation.epoch ||
          !command_it->second.accepted || command_it->second.fenced ||
          command_it->second.resolved) {
        error_ = "replay: fence for unknown or resolved command";
        return false;
      }
      const AllocKey key{observation.device, observation.allocation,
                         observation.allocation_generation};
      const auto allocation = alloc_ids_.find(key);
      const auto device = device_ids_.find(observation.device);
      if (observation.allocation == 0 || allocation == alloc_ids_.end() ||
          device == device_ids_.end()) {
        error_ = "replay: fence for unknown allocation identity";
        return false;
      }
      CommandInfo &command = command_it->second;
      command.fenced = true;
      command.allocation = allocation->second;
      command.allocation_generation = observation.allocation_generation;
      command.device = device->second;
      command.actual_ready_tick = current_tick_;
      Transition row;
      row.kind = TransitionKind::fence;
      row.request = ordinal;
      row.slot = observation.slot;
      row.generation = observation.generation;
      row.epoch = observation.epoch;
      row.command = observation.serial;
      row.device = device->second;
      row.allocation = allocation->second;
      row.allocation_generation = observation.allocation_generation;
      row.proof = proof_fenced;
      row.proof_device = device->second;
      row.proof_allocation = allocation->second;
      row.proof_generation = observation.allocation_generation;
      row.status = StatusCode::ok;
      return append_row(row);
    }
    case ReplayObservationKind::step_decision: {
      const auto mapped =
          slot_ordinals_.find({observation.slot, observation.generation});
      if (mapped == slot_ordinals_.end()) {
        error_ = "replay: decision for unknown request";
        return false;
      }
      const std::uint64_t ordinal = mapped->second;
      auto command_it = commands_.find({ordinal, observation.serial});
      if (command_it == commands_.end() ||
          command_it->second.epoch != observation.epoch ||
          !command_it->second.fenced) {
        error_ = "replay: decision without a matching fence";
        return false;
      }
      const CommandInfo &command = command_it->second;
      Transition complete;
      complete.kind = TransitionKind::complete;
      complete.request = ordinal;
      complete.slot = observation.slot;
      complete.generation = observation.generation;
      complete.epoch = observation.epoch;
      complete.command = observation.serial;
      complete.committed = observation.committed;
      complete.status = StatusCode::ok;
      if (!append_row(complete)) {
        return false;
      }
      const bool emitted =
          observation.committed &&
          observation.emitted_after > observation.emitted_before;
      Transition progress;
      progress.request = ordinal;
      progress.slot = observation.slot;
      progress.generation = observation.generation;
      progress.epoch = observation.epoch;
      progress.command = observation.serial;
      progress.cursor_before =
          CursorState{observation.prompt_before, observation.history_before,
                      observation.committed_before, observation.emitted_before};
      progress.cursor_after =
          CursorState{observation.prompt_after, observation.history_after,
                      observation.committed_after, observation.emitted_after};
      progress.query_len = observation.query_count;
      progress.context_len = observation.prior_kv + observation.query_count;
      progress.batch = 1;
      progress.predicted_ns = command.predicted_ns;
      progress.actual_ns = command.actual_ready_tick >= command.accept_tick
                               ? command.actual_ready_tick - command.accept_tick
                               : command.predicted_ns;
      if (emitted) {
        progress.kind = TransitionKind::emit;
        progress.position = observation.position;
        progress.token = -1;
        emitted_tokens_.push_back(
            EmittedTokenRecord{ordinal, observation.position,
                               static_cast<TokenId>(observation.token)});
      } else {
        progress.kind = TransitionKind::progress;
      }
      if (!append_row(progress)) {
        return false;
      }
      if (observation.terminal) {
        Transition terminal;
        terminal.kind = TransitionKind::publish_terminal;
        terminal.request = ordinal;
        terminal.slot = observation.slot;
        terminal.generation = observation.generation;
        terminal.epoch = observation.epoch;
        terminal.reason = to_terminal_reason(observation.reason);
        terminal.status = StatusCode::ok;
        if (!append_row(terminal)) {
          return false;
        }
        auto &record = requests_.at(ordinal);
        record.terminal = true;
      }
      return true;
    }
    case ReplayObservationKind::teardown_verified: {
      if (teardown_emitted_) {
        return true;
      }
      return emit_teardown_row();
    }
    case ReplayObservationKind::terminal_published: {
      const auto mapped =
          slot_ordinals_.find({observation.slot, observation.generation});
      if (mapped == slot_ordinals_.end()) {
        error_ = "replay: terminal publication for unknown request";
        return false;
      }
      const std::uint64_t ordinal = mapped->second;
      Transition row;
      row.kind = TransitionKind::publish_terminal;
      row.request = ordinal;
      row.slot = observation.slot;
      row.generation = observation.generation;
      row.epoch = observation.epoch;
      row.reason = to_terminal_reason(observation.reason);
      row.status = observation.status;
      if (!append_row(row)) {
        return false;
      }
      requests_.at(ordinal).terminal = true;
      return true;
    }
    }
    return false;
  }

  void finish_checker() {
    if (violation_) {
      return;
    }
    if (auto residual = checker_.finish()) {
      violation_ = residual;
      ++summary_.violations;
      if (!summary_.first_violation) {
        summary_.first_violation = residual;
      }
    }
  }

  Result<RunSummary> fail_summary(const std::string &reason) {
    if (controller_) {
      controller_->begin_abort_poll();
      controller_->begin_free_run();
      controller_->abort();
    }
    engine_.reset();
    return fail<RunSummary>(
        Error(StatusCode::internal_invariant, "replay: " + reason));
  }

  const Profile &profile_;
  TraceSink &sink_;
  RunOptions options_;
  Checker checker_;
  RunSummary summary_;
  std::optional<Violation> violation_;
  std::unique_ptr<BackendRegistry> registry_;
  std::shared_ptr<mock::Simulation> simulation_;
  std::shared_ptr<ReplayController> controller_;
  std::shared_ptr<ManualClock> clock_;
  std::unique_ptr<Engine> engine_;
  std::map<std::uint64_t, RequestRecord> requests_;
  std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t>
      slot_ordinals_;
  std::map<RequestId, std::uint64_t> id_ordinals_;
  std::map<std::uint64_t, std::uint64_t> arrival_ordinals_;
  std::map<AllocKey, std::uint64_t> alloc_ids_;
  std::map<std::uint64_t, std::uint64_t> device_ids_;
  std::map<std::pair<std::uint64_t, std::uint64_t>, CommandInfo> commands_;
  std::map<std::uint64_t, std::uint64_t> request_commands_;
  EventQueue *active_queue_ = nullptr;
  ActionOutcome current_outcome_ = ActionOutcome::none;
  bool mutated_ = false;
  std::uint64_t next_ordinal_ = 1;
  std::uint64_t next_allocation_ = 1;
  std::uint64_t next_device_ = 1;
  std::uint64_t rows_ = 0;
  std::uint64_t current_action_ = 0;
  std::uint64_t current_tick_ = 0;
  std::uint64_t clock_tick_ = 0;
  std::uint64_t total_scheduled_ = 0;
  std::uint64_t device_domain_ = 0;
  std::uint64_t terminals_seen_ = 0;
  std::uint64_t emitted_seen_ = 0;
  std::uint64_t ready_releases_ = 0;
  std::uint64_t stale_timers_ = 0;
  std::uint64_t reported_preempted_ = 0;
  std::uint64_t input_action_count_ = 0;
  std::vector<std::uint64_t> dispatched_input_serials_;
  std::vector<std::uint32_t> row_input_prefix_;
  std::vector<EmittedTokenRecord> emitted_tokens_;
  std::uint64_t input_executed_ = 0;
  std::uint64_t input_rejected_ = 0;
  std::uint64_t input_skipped_ = 0;
  std::uint64_t input_empty_polls_ = 0;
  std::uint64_t generated_events_ = 0;
  std::uint64_t reordered_events_ = 0;
  std::uint64_t highest_serial_popped_ = 0;
  std::uint64_t submits_ = 0;
  std::uint64_t reserves_ = 0;
  std::uint64_t preempts_ = 0;
  std::uint64_t completes_ = 0;
  std::uint64_t failures_ = 0;
  std::uint64_t reclaims_ = 0;
  std::uint64_t cancels_ = 0;
  std::uint64_t stops_ = 0;
  std::uint64_t previous_resident_ = 0;
  std::uint64_t previous_pending_ = 0;
  std::uint64_t previous_retiring_ = 0;
  std::uint64_t previous_slots_ = 0;
  std::uint64_t previous_leases_ = 0;
  bool shutdown_requested_ = false;
  bool engine_done_ = false;
  bool teardown_emitted_ = false;
  std::string error_;
};

} // namespace

Result<RunSummary> run(const Profile &profile,
                       std::span<const mock::ScheduledAction> actions,
                       TraceSink &sink, const RunOptions &options) {
  Runner runner(profile, sink, options);
  return runner.execute(actions);
}

} // namespace edgellm::replay

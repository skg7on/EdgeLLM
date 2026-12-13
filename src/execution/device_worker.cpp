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

#include "execution/device_worker.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <new>
#include <span>
#include <string>
#include <thread>
#include <utility>

#include <common/abi_guard.hpp>

namespace edgellm::execution {
namespace {

HostFaultHook g_host_fault_hook = nullptr;

} // namespace

void set_host_fault_hook_for_test(HostFaultHook hook) noexcept {
  g_host_fault_hook = hook;
}

namespace {

constexpr std::uint32_t kPollAttempts = 2000;
constexpr std::chrono::milliseconds kPollSlice{1};

[[nodiscard]] MemoryEstimate memory_estimate(const ellm_memory_estimate &abi) {
  MemoryEstimate out;
  out.extra_resident_bytes = abi.resident_delta;
  out.extra_peak_temp_bytes = abi.temporary_peak;
  out.required_free_slots = abi.slots;
  out.confidence_margin = abi.margin;
  return out;
}

// A child must be released before its parent. The caller orders these; a
// refused release is retried once by the owning handle's destructor, which
// stays on the worker thread.
template <typename Owner>
void close_handle(std::optional<Owner> &handle) noexcept {
  if (!handle) {
    return;
  }
  (void)handle->close();
  handle.reset();
}

} // namespace

Result<BackendConfig>
BackendConfig::make(BackendRegistry registry, std::string backend_id,
                    ModelSource model, ProfileRequest profile,
                    std::uint64_t application_bytes, std::uint32_t query_limit,
                    std::optional<TokenId> eos) {
  if (backend_id.empty()) {
    return fail<BackendConfig>(
        Error(StatusCode::invalid_argument, "backend config: empty id"));
  }
  if (application_bytes == 0) {
    return fail<BackendConfig>(
        Error(StatusCode::invalid_argument, "backend config: zero byte limit"));
  }
  if (query_limit == 0) {
    return fail<BackendConfig>(Error(StatusCode::invalid_argument,
                                     "backend config: zero query limit"));
  }
  return ok(BackendConfig(std::move(registry), std::move(backend_id),
                          std::move(model), profile, application_bytes,
                          query_limit, eos));
}

BackendConfig::BackendConfig(BackendRegistry registry, std::string backend_id,
                             ModelSource model, ProfileRequest profile,
                             std::uint64_t application_bytes,
                             std::uint32_t query_limit,
                             std::optional<TokenId> eos)
    : registry_(std::move(registry)), backend_id_(std::move(backend_id)),
      model_(std::move(model)), profile_(profile),
      application_bytes_(application_bytes), query_limit_(query_limit),
      eos_(eos) {}

Result<std::unique_ptr<DeviceWorker>> DeviceWorker::open(BackendConfig config) {
  const std::array<ProfileRequest, 1> choices{config.profile()};
  auto session = config.registry().open(
      config.backend_id(), config.model(),
      std::span<const ProfileRequest>(choices.data(), choices.size()));
  if (!session) {
    return fail<std::unique_ptr<DeviceWorker>>(session.error());
  }
  auto domain = BackendDomain::create(session.value().domain().api(),
                                      session.value().domain().owner());
  if (!domain) {
    return fail<std::unique_ptr<DeviceWorker>>(domain.error());
  }
  std::unique_ptr<DeviceWorker> worker(
      new DeviceWorker(std::move(config), std::move(session).value()));
  worker->domain_ = std::move(domain).value();
  worker->negotiated_features_ =
      worker->session_.profile().actual.caps.feature_flags;
  worker->thread_ = std::jthread(
      [raw = worker.get()](std::stop_token token) { raw->loop(token); });
  return ok(std::move(worker));
}

DeviceWorker::DeviceWorker(BackendConfig config, BackendSession session)
    : session_(std::move(session)) {
  (void)config;
}

DeviceWorker::~DeviceWorker() { shutdown(); }

void DeviceWorker::set_wake_signal(
    std::shared_ptr<WakeSignal> signal) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  wake_ = std::move(signal);
}

Result<SequenceHandle> DeviceWorker::create_sequence() {
  ellm_create_sequence_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_create_sequence_desc));
  desc.model = session_.model();
  ellm_profile_row profile = session_.profile().actual;
  desc.profile = &profile;
  ellm_handle raw = ELLM_HANDLE_INVALID;
  desc.sequence_out = &raw;
  const ellm_status status = guard_thunk([&]() -> ellm_status {
    return session_.domain().api().create_sequence(&desc);
  });
  if (status != ELLM_STATUS_OK) {
    return fail<SequenceHandle>(
        Error(to_status_code(status), "create sequence"));
  }
  auto adopted = SequenceHandle::adopt(domain_, raw);
  if (!adopted) {
    return fail<SequenceHandle>(adopted.error());
  }
  return ok(std::move(adopted).value());
}

Result<void> DeviceWorker::post_create_source(std::uint64_t step_id) {
  Command command;
  command.kind = CommandKind::create_source;
  command.step_id = step_id;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

Result<void> DeviceWorker::post_stage(StageRequest request) {
  Command command;
  command.kind = CommandKind::stage;
  command.step_id = request.step_id;
  command.stage = std::move(request);
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

Result<void> DeviceWorker::post_advance(AdvanceRequest request) {
  Command command;
  command.kind = CommandKind::advance;
  command.step_id = request.step_id;
  command.advance = request;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

void DeviceWorker::post_abort(std::uint64_t step_id) {
  Command command;
  command.kind = CommandKind::abort_step;
  command.step_id = step_id;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return;
  }
  command_ = std::move(command);
  command_cv_.notify_one();
}

void DeviceWorker::post_decide(std::uint64_t step_id, bool commit) {
  Command command;
  command.kind = CommandKind::decide;
  command.step_id = step_id;
  command.commit = commit;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return;
  }
  command_ = std::move(command);
  command_cv_.notify_one();
}

void DeviceWorker::post_teardown() {
  Command command;
  command.kind = CommandKind::teardown;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || stop_) {
    return;
  }
  command_ = std::move(command);
  command_cv_.notify_one();
}

Result<void> DeviceWorker::post_plain_drain() {
  Command command;
  command.kind = CommandKind::plain_drain;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

Result<void> DeviceWorker::post_telemetry() {
  Command command;
  command.kind = CommandKind::telemetry;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

bool DeviceWorker::post_close(SequenceHandle &sequence) {
  if (!sequence) {
    return true;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || stop_) {
    // The caller keeps ownership; never move a live handle before the command
    // cell accepts it, or a backpressure failure destroys it on the owner
    // thread and hands back a moved-from handle.
    return false;
  }
  Command command;
  command.kind = CommandKind::close_sequence;
  command.sequence = std::move(sequence);
  command_ = std::move(command);
  command_cv_.notify_one();
  return true;
}

std::optional<WorkerReply>
DeviceWorker::try_take_reply(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!reply_) {
    reply_cv_.wait_for(lock, timeout, [&] { return reply_.has_value(); });
  }
  if (!reply_) {
    return std::nullopt;
  }
  WorkerReply value = std::move(*reply_);
  reply_.reset();
  return value;
}

bool DeviceWorker::busy() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return command_.has_value() || reply_.has_value();
}

void DeviceWorker::set_control(WorkerControl control,
                               std::uint64_t serial) noexcept {
  // Publish the binding before the control so a reader that observes a
  // non-none control also observes its serial.
  control_serial_.store(serial, std::memory_order_relaxed);
  control_.store(control, std::memory_order_release);
}

void DeviceWorker::clear_control() noexcept {
  control_.store(WorkerControl::none, std::memory_order_release);
  control_serial_.store(0, std::memory_order_release);
}

WorkerControl
DeviceWorker::control_snapshot(std::uint64_t serial) const noexcept {
  const WorkerControl control = control_.load(std::memory_order_acquire);
  if (control == WorkerControl::none) {
    return WorkerControl::none;
  }
  const std::uint64_t bound = control_serial_.load(std::memory_order_acquire);
  // Zero is a global shutdown; any other binding must name this command.
  if (bound != 0 && bound != serial) {
    return WorkerControl::none;
  }
  return control;
}

void DeviceWorker::shutdown() noexcept {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (stopping_) {
      lock.unlock();
      if (thread_.joinable()) {
        thread_.join();
      }
      return;
    }
    stopping_ = true;
    // Wait for any in-flight command and its unpublished reply to clear, then
    // hand the worker one explicit stop command so every retained handle is
    // released on the worker thread.
    command_cv_.wait(lock, [&] { return !command_ && !reply_; });
    Command stop;
    stop.kind = CommandKind::stop;
    command_ = std::move(stop);
    command_cv_.notify_all();
    reply_cv_.wait(lock, [&] {
      return reply_.has_value() && reply_->kind == WorkerReply::Kind::stopped;
    });
    reply_.reset();
    stop_ = true;
    command_cv_.notify_all();
  }
  if (thread_.joinable()) {
    thread_.join();
  }
}

void DeviceWorker::loop(std::stop_token token) {
  std::unique_lock<std::mutex> lock(mutex_);
  while (true) {
    command_cv_.wait(lock, [&] {
      return stop_ || token.stop_requested() || command_.has_value();
    });
    if (!command_.has_value()) {
      if (stop_ || token.stop_requested()) {
        break;
      }
      continue;
    }
    Command command = std::move(*command_);
    command_.reset();
    lock.unlock();
    WorkerReply result;
    try {
      result = execute(std::move(command));
    } catch (const std::bad_alloc &) {
      result.kind = WorkerReply::Kind::error;
      result.status = StatusCode::resource_exhausted;
    } catch (...) {
      result.kind = WorkerReply::Kind::error;
      result.status = StatusCode::internal_invariant;
    }
    lock.lock();
    reply_ = std::move(result);
    lock.unlock();
    // Publish the reply before the wake signal, and never while holding the
    // worker lock, so an idle owner cannot observe the signal first.
    if (wake_) {
      wake_->signal();
    }
    reply_cv_.notify_all();
    lock.lock();
    if (stop_ || token.stop_requested()) {
      // Drain exactly the stop command that requested termination.
      if (!command_.has_value()) {
        break;
      }
    }
  }
  // Every retained handle is closed here, on the worker thread.
}

WorkerReply DeviceWorker::execute(Command command) {
  WorkerReply reply;
  reply.step_id = command.step_id;
  switch (command.kind) {
  case CommandKind::create_source: {
    auto source = create_sequence();
    if (!source) {
      reply.kind = WorkerReply::Kind::error;
      reply.status = source.error().code();
      return reply;
    }
    reply.kind = WorkerReply::Kind::source;
    reply.source = std::move(source).value();
    return reply;
  }
  case CommandKind::stage:
    return execute_stage(command.stage);
  case CommandKind::advance:
    return execute_advance(command.advance);
  case CommandKind::abort_step:
  case CommandKind::decide: {
    // Release the pinned physical command in child-first order.
    close_handle(live_event_);
    close_handle(live_plan_);
    close_handle(live_reservation_);
    // A candidate that was not returned to the owner (a completed error with
    // no usable result) is closed here, after the plan and event that pin it.
    close_handle(live_candidate_);
    staged_.reset();
    reply.kind = WorkerReply::Kind::retired;
    return reply;
  }
  case CommandKind::close_sequence: {
    bool refused = false;
    if (command.sequence) {
      auto closed = command.sequence->close();
      if (!closed) {
        refused = closed.error().code() == StatusCode::resource_exhausted;
        if (refused) {
          reply.refused = std::move(*command.sequence);
        }
      }
    }
    // Retry deferred closes now that a child may have gone.
    for (auto it = deferred_closes_.begin(); it != deferred_closes_.end();) {
      auto closed = it->close();
      if (!closed && closed.error().code() == StatusCode::resource_exhausted) {
        ++it;
      } else {
        it = deferred_closes_.erase(it);
      }
    }
    reply.kind =
        refused ? WorkerReply::Kind::close_refused : WorkerReply::Kind::closed;
    return reply;
  }
  case CommandKind::teardown: {
    ellm_tx_teardown_desc desc{};
    desc.base.header.abi_version = ELLM_ABI_VERSION;
    desc.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc));
    desc.base.device = session_.device();
    desc.base.timeout_ns = 0;
    desc.tag = ELLM_TX_TEARDOWN;
    desc.reserved = 0;
    std::uint32_t destroyed = 0;
    desc.destroyed_out = &destroyed;
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_.domain().api().drain(
          reinterpret_cast<const ellm_drain_desc *>(&desc));
    });
    reply.kind = WorkerReply::Kind::teardown;
    reply.teardown.drained = status == ELLM_STATUS_OK;
    // Destruction proof is the backend's evidence for this device generation;
    // the worker must not manufacture it from its own pinned handles, because
    // those are released only after the proof arrives.
    reply.teardown.destroyed = status == ELLM_STATUS_OK && destroyed != 0;
    return reply;
  }
  case CommandKind::plain_drain: {
    ellm_drain_desc desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_drain_desc));
    desc.device = session_.device();
    desc.timeout_ns = 0;
    const ellm_status status = guard_thunk(
        [&]() -> ellm_status { return session_.domain().api().drain(&desc); });
    reply.kind = WorkerReply::Kind::teardown;
    reply.teardown.drained = status == ELLM_STATUS_OK;
    // A plain drain never proves destruction.
    reply.teardown.destroyed = false;
    return reply;
  }
  case CommandKind::telemetry: {
    ellm_telemetry out{};
    out.header.abi_version = ELLM_ABI_VERSION;
    out.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_telemetry));
    ellm_telemetry_desc desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_telemetry_desc));
    desc.device = session_.device();
    desc.telemetry_out = &out;
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_.domain().api().telemetry(&desc);
    });
    reply.kind = WorkerReply::Kind::telemetry;
    reply.status = to_status_code(status);
    if (status == ELLM_STATUS_OK) {
      reply.telemetry = out;
    }
    return reply;
  }
  case CommandKind::stop: {
    // Close every retained handle before the thread exits.
    close_handle(live_event_);
    close_handle(live_plan_);
    close_handle(live_reservation_);
    close_handle(live_candidate_);
    for (auto &sequence : deferred_closes_) {
      (void)sequence.close();
    }
    deferred_closes_.clear();
    staged_.reset();
    reply.kind = WorkerReply::Kind::stopped;
    return reply;
  }
  }
  reply.kind = WorkerReply::Kind::error;
  reply.status = StatusCode::internal_invariant;
  return reply;
}

WorkerReply DeviceWorker::execute_stage(StageRequest &request) {
  WorkerReply reply;
  reply.step_id = request.step_id;
  auto plan = ExecutionPlan::from(session_, request.intent, request.cursor,
                                  request.source, request.tokens);
  if (!plan) {
    reply.kind = WorkerReply::Kind::error;
    reply.status = plan.error().code();
    return reply;
  }
  const ellm_batch_desc batch = plan.value().view();
  ellm_memory_estimate estimate{};
  estimate.header.abi_version = ELLM_ABI_VERSION;
  estimate.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  ellm_estimate_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_estimate_desc));
  desc.model = session_.model();
  desc.batch = &batch;
  desc.estimate_out = &estimate;
  const ellm_status status = guard_thunk(
      [&]() -> ellm_status { return session_.domain().api().estimate(&desc); });
  if (status != ELLM_STATUS_OK) {
    reply.kind = WorkerReply::Kind::error;
    reply.status = to_status_code(status);
    return reply;
  }
  staged_ = Staged{request.step_id, std::move(plan).value(), request.cursor};
  reply.kind = WorkerReply::Kind::staged;
  reply.estimate = memory_estimate(estimate);
  return reply;
}

WorkerReply DeviceWorker::execute_advance(AdvanceRequest &request) {
  WorkerReply reply;
  reply.step_id = request.step_id;
  reply.fenced.submission = SubmissionKind::none;
  if (!staged_ || staged_->step_id != request.step_id) {
    reply.kind = WorkerReply::Kind::error;
    reply.status = StatusCode::internal_invariant;
    reply.fenced.status = StatusCode::internal_invariant;
    return reply;
  }

  auto candidate = create_sequence();
  if (!candidate) {
    staged_.reset();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = candidate.error().code();
    return reply;
  }
  live_candidate_ = std::move(candidate).value();

  const ellm_batch_desc batch = staged_->plan.view();
  // The estimate is re-requested so the physical reservation sees the exact
  // record the owner charged; the mock and MLX estimate calls are pure.
  ellm_memory_estimate estimate{};
  estimate.header.abi_version = ELLM_ABI_VERSION;
  estimate.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  ellm_estimate_desc estimate_desc{};
  estimate_desc.header.abi_version = ELLM_ABI_VERSION;
  estimate_desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_estimate_desc));
  estimate_desc.model = session_.model();
  estimate_desc.batch = &batch;
  estimate_desc.estimate_out = &estimate;
  if (session_.domain().api().estimate(&estimate_desc) != ELLM_STATUS_OK) {
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = StatusCode::internal_invariant;
    return reply;
  }
  ellm_reserve_desc reserve{};
  reserve.header.abi_version = ELLM_ABI_VERSION;
  reserve.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_reserve_desc));
  reserve.model = session_.model();
  reserve.batch = &batch;
  reserve.estimate = &estimate;
  ellm_handle raw_reservation = ELLM_HANDLE_INVALID;
  reserve.reservation_out = &raw_reservation;
  if (session_.domain().api().reserve(&reserve) != ELLM_STATUS_OK) {
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = StatusCode::resource_exhausted;
    return reply;
  }
  auto reservation = Reservation::adopt(domain_, raw_reservation);
  if (!reservation) {
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = reservation.error().code();
    return reply;
  }
  live_reservation_ = std::move(reservation).value();

  ellm_prepare_desc prepare{};
  prepare.header.abi_version = ELLM_ABI_VERSION;
  prepare.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_prepare_desc));
  prepare.model = session_.model();
  prepare.reservation = live_reservation_->get();
  prepare.batch = &batch;
  prepare.epoch = staged_->plan.intent().epoch;
  ellm_handle raw_plan = ELLM_HANDLE_INVALID;
  prepare.plan_out = &raw_plan;
  if (session_.domain().api().prepare(&prepare) != ELLM_STATUS_OK) {
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = StatusCode::internal_invariant;
    return reply;
  }
  auto plan = Plan::adopt(domain_, raw_plan);
  if (!plan) {
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = plan.error().code();
    return reply;
  }
  live_plan_ = std::move(plan).value();

  // Serialized prepared-to-submit decision. No backend call runs while this
  // snapshot is taken; a control that won before the decision rolls back
  // without ever transferring the command.
  const WorkerControl control = control_snapshot(request.serial);
  if (control != WorkerControl::none) {
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::aborted;
    reply.fenced.control = control;
    reply.fenced.status = StatusCode::cancelled;
    return reply;
  }

  auto outcome = submit_transaction(domain_, request.negotiated_features,
                                    live_plan_->get(), live_candidate_->get());
  if (auto *rejected = std::get_if<RejectedNoWork>(&outcome)) {
    (void)rejected;
    cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.submission = SubmissionKind::rejected;
    reply.fenced.status = StatusCode::unsupported_capability;
    return reply;
  }
  if (std::holds_alternative<Unproven>(outcome)) {
    // Nothing proves the write did not transfer: keep every root, the plan and
    // the destination pinned for verified teardown.
    staged_.reset();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.submission = SubmissionKind::unproven;
    reply.fenced.status = StatusCode::internal_invariant;
    reply.fenced.control = control_snapshot(request.serial);
    return reply;
  }

  AcceptedEvent accepted = std::move(std::get<AcceptedEvent>(outcome));
  live_event_ = std::move(accepted.event());
  live_step_ = request.step_id;
  const execution::EventHandle bound{live_event_->get()};
  reply.kind = WorkerReply::Kind::fenced;
  reply.fenced.submission = SubmissionKind::accepted;
  reply.fenced.event = bound;

  // Test-only: a host-side failure after acceptance must reach the owner as an
  // unclassified worker error so the command is quarantined, not released.
  if (g_host_fault_hook != nullptr) {
    g_host_fault_hook();
  }

  // Drive pending polls to the next observation here, without relying on new
  // ingress. Every outcome leaves the event pinned for the owner decision.
  for (std::uint32_t attempt = 0; attempt < kPollAttempts; ++attempt) {
    auto polled = session_.poll(*live_event_, 0);
    if (!polled) {
      const StatusCode code = polled.error().code();
      if (code == StatusCode::device_lost) {
        reply.fenced.submission = SubmissionKind::device_lost;
        reply.fenced.status = StatusCode::device_lost;
      } else {
        reply.fenced.submission = SubmissionKind::unproven;
        reply.fenced.status = code;
      }
      staged_.reset();
      return reply;
    }
    const ellm_completion completion = polled.value();
    if (completion.completion_state == ELLM_COMPLETION_PENDING) {
      std::this_thread::sleep_for(kPollSlice);
      continue;
    }
    if (completion.completion_state == ELLM_COMPLETION_ERROR) {
      reply.fenced.status = to_status_code(completion.operation_status);
      reply.fenced.has_result = false;
      reply.fenced.read_status = StatusCode::ok;
      staged_.reset();
      return reply;
    }
    auto adopted = session_.adopt_result(*live_event_, completion);
    if (!adopted) {
      reply.fenced.status = adopted.error().code();
      reply.fenced.has_result = false;
      reply.fenced.read_status = adopted.error().code();
      staged_.reset();
      return reply;
    }
    ResultHandle result = std::move(adopted).value();
    auto read = session_.read_result(result, staged_->plan.batch());
    if (!read) {
      reply.fenced.read_status = read.error().code();
      reply.fenced.has_result = false;
    } else {
      reply.fenced.result = std::move(read).value();
      reply.fenced.has_result = true;
    }
    // Release the borrowed result record on the worker thread; the transfer
    // record keeps the operation status.
    (void)result.close();
    reply.fenced.plan = std::move(staged_->plan);
    staged_.reset();
    reply.fenced.candidate = std::move(live_candidate_);
    reply.kind = WorkerReply::Kind::fenced;
    return reply;
  }

  // A bounded poll never proved completion. Keep the roots pinned; this is the
  // ambiguous case the owner must quarantine.
  staged_.reset();
  reply.kind = WorkerReply::Kind::fenced;
  reply.fenced.submission = SubmissionKind::unproven;
  reply.fenced.status = StatusCode::timeout;
  return reply;
}

void DeviceWorker::cleanup_unsubmitted() noexcept {
  // Child-first: the plan names the reservation and source; the reservation is
  // released before the destination.
  close_handle(live_event_);
  close_handle(live_plan_);
  close_handle(live_reservation_);
  close_handle(live_candidate_);
  staged_.reset();
}

} // namespace edgellm::execution

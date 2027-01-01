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
#include <atomic>
#include <cstddef>
#include <new>
#include <span>
#include <string>
#include <thread>
#include <utility>

#include <common/abi_guard.hpp>

#include "execution/memory_report.hpp"
#include "model/checked_arith.hpp"

namespace edgellm::execution {
namespace {

HostFaultHook g_host_fault_hook = nullptr;
std::atomic<ReplyHook> g_reply_hook{nullptr};

constexpr std::chrono::milliseconds kPollSlice{1};

[[nodiscard]] MemoryEstimate memory_estimate(const ellm_memory_estimate &abi) {
  MemoryEstimate out;
  out.extra_resident_bytes = abi.resident_delta;
  out.extra_peak_temp_bytes = abi.temporary_peak;
  out.required_free_slots = abi.slots;
  out.confidence_margin = abi.margin;
  return out;
}

[[nodiscard]] ellm_memory_estimate abi_estimate(const MemoryEstimate &value) {
  ellm_memory_estimate abi{};
  abi.header.abi_version = ELLM_ABI_VERSION;
  abi.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  abi.resident_delta = value.extra_resident_bytes;
  abi.temporary_peak = value.extra_peak_temp_bytes;
  abi.slots = value.required_free_slots;
  abi.margin = value.confidence_margin;
  return abi;
}

[[nodiscard]] bool same_estimate(const MemoryEstimate &left,
                                 const MemoryEstimate &right) noexcept {
  return left.extra_resident_bytes == right.extra_resident_bytes &&
         left.extra_peak_temp_bytes == right.extra_peak_temp_bytes &&
         left.required_free_slots == right.required_free_slots &&
         left.confidence_margin == right.confidence_margin;
}

[[nodiscard]] bool estimate_grew(const MemoryEstimate &fresh,
                                 const MemoryEstimate &approved) noexcept {
  return fresh.extra_resident_bytes > approved.extra_resident_bytes ||
         fresh.extra_peak_temp_bytes > approved.extra_peak_temp_bytes ||
         fresh.required_free_slots > approved.required_free_slots ||
         fresh.confidence_margin > approved.confidence_margin;
}

[[nodiscard]] bool transient_clean(const ellm_telemetry &telemetry) noexcept {
  return telemetry.live_plans == 0 && telemetry.live_events == 0 &&
         telemetry.live_results == 0 && telemetry.live_reservations == 0 &&
         telemetry.live_sequences == 0;
}

} // namespace

void set_host_fault_hook_for_test(HostFaultHook hook) noexcept {
  g_host_fault_hook = hook;
}

void set_reply_hook_for_test(ReplyHook hook) noexcept {
  g_reply_hook.store(hook, std::memory_order_release);
}

namespace {

// Child-first release. A transient refusal (resource_exhausted) retains the
// handle so a later retry can close it; an invalid handle was already cleared
// by OwnedHandle::close and is treated as reclaimed.
template <typename Owner>
[[nodiscard]] bool close_owned(std::optional<Owner> &handle) noexcept {
  if (!handle) {
    return true;
  }
  (void)handle->close();
  if (*handle) {
    return false;
  }
  handle.reset();
  return true;
}

// Sequence close must require physical proof: a backend refusal reported as
// IO_ERROR or INVALID_ARGUMENT still leaves the handle owned for a later retry
// instead of treating the close as successful.
[[nodiscard]] bool
close_sequence_owned(std::optional<SequenceHandle> &handle) noexcept {
  if (!handle) {
    return true;
  }
  (void)handle->close_requiring_proof();
  if (*handle) {
    return false;
  }
  handle.reset();
  return true;
}

// Storage parked for the process lifetime when forced destruction has no
// teardown proof. Its handles are deliberately never destroyed, so no backend
// release runs without proof.
// Storage parked for the process lifetime when forced destruction has no
// teardown proof. Its handles are deliberately never destroyed, so no backend
// release runs without proof. The extra handles, budget and writer are
// declared before the optional hold so the grant's dependencies outlive it.
struct ParkedWorkerState {
  std::vector<SequenceHandle> extra;
  std::unique_ptr<Ledger> ledger;
  std::vector<LedgerReservation> reservations;
  std::vector<ChargeSet> charges;
  std::vector<ChargeSet> held_charges;
  std::unique_ptr<WriterSlot> writer;
  std::optional<SequenceHandle> candidate;
  std::optional<Plan> plan;
  std::optional<Reservation> reservation;
  std::optional<edgellm::EventHandle> event;
  std::optional<ResultHandle> result;
  std::optional<BackendSession> session;
  std::optional<ExecutionPlan> metadata;
  std::optional<QuarantinedStep> hold;
};

void retain_parked_state(std::unique_ptr<ParkedWorkerState> state) noexcept {
  struct Registry {
    std::mutex mutex;
    std::vector<std::unique_ptr<ParkedWorkerState>> entries;
  };
  // Reachable from a static pointer for the process lifetime (never destroyed,
  // so intentional retention is not reported as an unreachable leak).
  static Registry *registry = [] {
    auto created = std::make_unique<Registry>();
    return created.release();
  }();
  std::lock_guard<std::mutex> lock(registry->mutex);
  registry->entries.push_back(std::move(state));
}

} // namespace

Result<BackendConfig>
BackendConfig::make(BackendRegistry registry, std::string backend_id,
                    ModelSource model, ProfileRequest profile,
                    std::uint64_t application_bytes, std::uint32_t query_limit,
                    std::optional<TokenId> eos,
                    std::optional<PressureLimits> pressure_limits,
                    std::shared_ptr<ReplayControl> replay,
                    std::shared_ptr<WorkerStartHook> worker_start) {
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
  if (pressure_limits) {
    if (auto valid = BudgetGovernor::from(*pressure_limits); !valid) {
      return fail<BackendConfig>(valid.error());
    }
  }
  return ok(BackendConfig(std::move(registry), std::move(backend_id),
                          std::move(model), profile, application_bytes,
                          query_limit, eos, pressure_limits, std::move(replay),
                          std::move(worker_start)));
}

BackendConfig::BackendConfig(BackendRegistry registry, std::string backend_id,
                             ModelSource model, ProfileRequest profile,
                             std::uint64_t application_bytes,
                             std::uint32_t query_limit,
                             std::optional<TokenId> eos,
                             std::optional<PressureLimits> pressure_limits,
                             std::shared_ptr<ReplayControl> replay,
                             std::shared_ptr<WorkerStartHook> worker_start)
    : registry_(std::move(registry)), backend_id_(std::move(backend_id)),
      model_(std::move(model)), profile_(profile),
      application_bytes_(application_bytes), query_limit_(query_limit),
      eos_(eos), pressure_limits_(pressure_limits), replay_(std::move(replay)),
      worker_start_(std::move(worker_start)) {}

Result<std::unique_ptr<DeviceWorker>>
DeviceWorker::start(BackendConfig config) {
  std::unique_ptr<DeviceWorker> worker(new DeviceWorker(std::move(config)));
  DeviceWorker *raw = worker.get();
  raw->thread_ =
      std::jthread([raw](std::stop_token token) { raw->loop(token); });
  Error init_error;
  bool quoted = false;
  {
    std::unique_lock<std::mutex> lock(raw->mutex_);
    raw->init_cv_.wait(lock,
                       [raw] { return raw->quote_done_ || raw->init_done_; });
    init_error = raw->init_error_;
    quoted = raw->quote_done_;
  }
  if (!init_error.ok() || !quoted) {
    if (raw->thread_.joinable()) {
      raw->thread_.join();
    }
    return fail<std::unique_ptr<DeviceWorker>>(std::move(init_error));
  }
  return ok(std::move(worker));
}

Result<void> DeviceWorker::approve_load() {
  {
    std::lock_guard<std::mutex> lock(decision_mutex_);
    if (decision_ != LoadDecision::pending) {
      return fail<void>(Error(StatusCode::internal_invariant,
                              "worker: load decision already made"));
    }
    decision_ = LoadDecision::approved;
  }
  decision_cv_.notify_all();
  std::unique_lock<std::mutex> lock(mutex_);
  init_cv_.wait(lock, [this] { return init_done_; });
  if (!init_error_.ok()) {
    return fail<void>(init_error_);
  }
  return ok();
}

void DeviceWorker::reject_load(StatusCode status) noexcept {
  {
    std::lock_guard<std::mutex> lock(decision_mutex_);
    if (decision_ != LoadDecision::pending) {
      return;
    }
    rejection_ = status;
    decision_ = LoadDecision::rejected;
  }
  decision_cv_.notify_all();
  std::unique_lock<std::mutex> lock(mutex_);
  init_cv_.wait(lock, [this] { return init_done_; });
}

DeviceWorker::DeviceWorker(BackendConfig config)
    : replay_(config.replay()), worker_start_(config.worker_start()),
      config_(std::move(config)) {}

DeviceWorker::~DeviceWorker() { shutdown(); }

void DeviceWorker::set_wake_signal(
    std::shared_ptr<WakeSignal> signal) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  wake_ = std::move(signal);
}

// Fetches ordered memory-change records since the previous reply so the owner
// can reconcile them before publication. A bounded, incomplete or failed fetch
// is reported as an incomplete report and fails closed at the owner.
void DeviceWorker::attach_changes(WorkerReply &reply) {
  if (!session_) {
    return;
  }
  ellm_memory_report_desc changes{};
  changes.base.header.abi_version = ELLM_ABI_VERSION;
  changes.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  changes.base.device = session_->device();
  changes.base.telemetry_out = nullptr;
  changes.tag = ELLM_MEMORY_REPORT_CHANGES;
  changes.reserved = 0;
  changes.acknowledged_serial = change_serial_;
  std::array<ellm_memory_change, MemoryReport::kMaxChanges> records{};
  std::uint64_t count = 0;
  changes.changes = records.data();
  changes.change_capacity = records.size();
  changes.change_count_out = &count;
  const ellm_status status = guard_thunk([&]() -> ellm_status {
    return session_->domain().api().telemetry(&changes.base);
  });
  if (status != ELLM_STATUS_OK || count > records.size()) {
    reply.changes_complete = false;
    return;
  }
  auto parsed = MemoryReport::from(changes);
  if (!parsed) {
    // A malformed batch is never copied or acknowledged; the owner enters
    // containment instead of adopting forged records.
    reply.changes_complete = false;
    return;
  }
  reply.changes.assign(records.begin(),
                       records.begin() + static_cast<std::ptrdiff_t>(count));
  for (const ellm_memory_change &change : reply.changes) {
    if (change.serial > change_serial_) {
      change_serial_ = change.serial;
    }
  }
}

Result<SequenceHandle> DeviceWorker::create_sequence() {
  if (!session_) {
    return fail<SequenceHandle>(
        Error(StatusCode::internal_invariant, "worker: no backend session"));
  }
  ellm_create_sequence_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_create_sequence_desc));
  desc.model = session_->model();
  ellm_profile_row profile = session_->profile().actual;
  desc.profile = &profile;
  ellm_handle raw = ELLM_HANDLE_INVALID;
  desc.sequence_out = &raw;
  const ellm_status status = guard_thunk([&]() -> ellm_status {
    return session_->domain().api().create_sequence(&desc);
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
  command.advance = std::move(request);
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

bool DeviceWorker::post_abort(std::uint64_t step_id) {
  Command command;
  command.kind = CommandKind::abort_step;
  command.step_id = step_id;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return false;
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return true;
}

bool DeviceWorker::post_decide(std::uint64_t step_id, bool commit) {
  Command command;
  command.kind = CommandKind::decide;
  command.step_id = step_id;
  command.commit = commit;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return false;
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return true;
}

bool DeviceWorker::post_teardown() {
  Command command;
  command.kind = CommandKind::teardown;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return false;
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return true;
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

Result<void> DeviceWorker::post_memory_sample() {
  Command command;
  command.kind = CommandKind::memory_sample;
  std::lock_guard<std::mutex> lock(mutex_);
  if (command_ || reply_ || stop_) {
    return fail<void>(
        Error(StatusCode::backpressure, "worker: command cell busy"));
  }
  command_ = std::move(command);
  command_cv_.notify_one();
  return ok();
}

Result<void> DeviceWorker::post_close_session() {
  Command command;
  command.kind = CommandKind::close_session;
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
  if (command_ || reply_ || stop_) {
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

std::optional<ellm_telemetry> DeviceWorker::final_telemetry() const noexcept {
  return final_telemetry_;
}

void DeviceWorker::shutdown() noexcept { shutdown({}); }

void DeviceWorker::shutdown(
    std::vector<SequenceHandle> extra_handles) noexcept {
  AbandonPackage package;
  package.handles = std::move(extra_handles);
  stop_worker(std::move(package), false);
}

void DeviceWorker::abandon(AbandonPackage package) noexcept {
  stop_worker(std::move(package), true);
}

void DeviceWorker::stop_worker(AbandonPackage package, bool preserve) noexcept {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (stopping_) {
      lock.unlock();
      if (thread_.joinable()) {
        thread_.join();
      }
      return;
    }
    if (!thread_.joinable()) {
      return;
    }
    stopping_ = true;
    // A worker still waiting for the owner's load decision can never process
    // the stop command; reject the pending handshake so it reaches the command
    // loop instead of hanging destruction.
    {
      std::lock_guard<std::mutex> decision_lock(decision_mutex_);
      if (decision_ == LoadDecision::pending) {
        rejection_ = StatusCode::cancelled;
        decision_ = LoadDecision::rejected;
      }
    }
    decision_cv_.notify_all();
    // Wait for any in-flight command and its unpublished reply to clear, then
    // hand the worker one explicit stop command so every retained handle is
    // released on the worker thread.
    command_cv_.wait(lock, [&] { return !command_ && !reply_; });
    Command stop;
    stop.kind = CommandKind::stop;
    stop.preserve = preserve;
    stop.package = std::move(package);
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

void DeviceWorker::park_quarantined(AbandonPackage package) noexcept {
  auto parked = std::make_unique<ParkedWorkerState>();
  parked->extra = std::move(package.handles);
  parked->ledger = std::move(package.ledger);
  parked->reservations = std::move(package.reservations);
  parked->charges = std::move(package.charges);
  parked->held_charges = std::move(package.held_charges);
  parked->writer = std::move(package.writer);
  parked->hold = std::move(package.hold);
  parked->candidate = std::move(live_candidate_);
  parked->plan = std::move(live_plan_);
  parked->reservation = std::move(live_reservation_);
  parked->event = std::move(live_event_);
  parked->result = std::move(live_result_);
  if (staged_) {
    parked->metadata = std::move(staged_->plan);
    staged_.reset();
  }
  if (session_) {
    parked->session.emplace(std::move(*session_));
    session_.reset();
  }
  retain_parked_state(std::move(parked));
  preserve_on_exit_ = true;
}

void DeviceWorker::loop(std::stop_token token) {
  // The backend device is opened and probed on the worker thread, a load quote
  // is returned to the owner without materializing weights, and the weight
  // payload is read only after the bootstrap owner approves the grant.
  if (worker_start_) {
    worker_start_->run();
  }
  if (replay_) {
    replay_->worker_start();
  }
  Error init_error;
  {
    auto probed = config_->registry().open_device(config_->backend_id());
    if (!probed) {
      init_error = probed.error();
    } else {
      const ellm_backend_api &api = probed.value().api();
      constexpr std::uint32_t kGovernedFeatures =
          ELLM_FEATURE_TRANSACTION | ELLM_FEATURE_MEMORY_REPORT;
      if ((api.provided_features & kGovernedFeatures) != kGovernedFeatures) {
        init_error =
            Error(StatusCode::unsupported_capability,
                  "worker: backend table lacks governed memory report or "
                  "transaction feature");
      } else {
        ellm_model_source source = config_->model().to_abi();
        ellm_memory_estimate estimate{};
        estimate.header.abi_version = ELLM_ABI_VERSION;
        estimate.header.struct_size =
            static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
        ellm_memory_report_desc report{};
        report.base.header.abi_version = ELLM_ABI_VERSION;
        report.base.header.struct_size =
            static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
        report.base.device = probed.value().device();
        report.base.telemetry_out = nullptr;
        report.tag = ELLM_MEMORY_REPORT_QUOTE_LOAD;
        report.reserved = 0;
        report.source = &source;
        report.estimate_out = &estimate;
        const ellm_status status = guard_thunk(
            [&]() -> ellm_status { return api.telemetry(&report.base); });
        if (status != ELLM_STATUS_OK) {
          init_error = Error(to_status_code(status), "worker: load quote");
        } else {
          auto parsed = MemoryReport::from(report);
          if (!parsed) {
            init_error = parsed.error();
          } else if (parsed.value().manifest_path() !=
                         config_->model().manifest_path() ||
                     parsed.value().fixture_path() !=
                         config_->model().fixture_path()) {
            init_error = Error(StatusCode::internal_invariant,
                               "worker: quoted source mismatch");
          } else {
            const MemoryEstimate quoted = parsed.value().quote();
            auto sum = ::edgellm::detail::checked_add(
                quoted.extra_resident_bytes, quoted.extra_peak_temp_bytes,
                "worker: load quote");
            if (sum) {
              sum = ::edgellm::detail::checked_add(
                  sum.value(), quoted.confidence_margin, "worker: load quote");
            }
            if (!sum) {
              init_error = sum.error();
            } else {
              bool exceeds_ceiling = false;
              for (const ellm_model_caps &row : probed.value().device_rows()) {
                if (row.device_memory_limit != 0 &&
                    sum.value() > row.device_memory_limit) {
                  exceeds_ceiling = true;
                }
              }
              if (exceeds_ceiling) {
                init_error = Error(StatusCode::resource_exhausted,
                                   "worker: load quote exceeds device ceiling");
              } else {
                quote_ = quoted;
                probed_.emplace(std::move(probed).value());
              }
            }
          }
        }
      }
    }
  }
  if (!init_error.ok()) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      init_error_ = init_error;
      init_done_ = true;
    }
    init_cv_.notify_all();
    config_.reset();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    quote_done_ = true;
  }
  init_cv_.notify_all();

  // Wait for the owner's grant or rejection without holding a shared lock.
  {
    std::unique_lock<std::mutex> lock(decision_mutex_);
    decision_cv_.wait(lock, [&] { return decision_ != LoadDecision::pending; });
    if (decision_ == LoadDecision::rejected) {
      init_error =
          Error(rejection_ == StatusCode::ok ? StatusCode::resource_exhausted
                                             : rejection_,
                "worker: load rejected by owner");
      probed_.reset();
    }
  }
  if (init_error.ok()) {
    const std::array<ProfileRequest, 1> choices{config_->profile()};
    auto loaded =
        std::move(probed_.value())
            .load(config_->model(), std::span<const ProfileRequest>(
                                        choices.data(), choices.size()));
    probed_.reset();
    if (!loaded) {
      init_error = loaded.error();
    } else if ((loaded.value().profile().actual.caps.feature_flags &
                (ELLM_FEATURE_TRANSACTION | ELLM_FEATURE_MEMORY_REPORT)) !=
               (ELLM_FEATURE_TRANSACTION | ELLM_FEATURE_MEMORY_REPORT)) {
      // Reject a legacy profile at negotiation before any physical work.
      init_error =
          Error(StatusCode::unsupported_capability,
                "worker: negotiated profile lacks transaction or memory "
                "report feature");
    } else {
      auto domain = BackendDomain::create(loaded.value().domain().api(),
                                          loaded.value().domain().owner());
      if (!domain) {
        init_error = domain.error();
      } else {
        negotiated_profile_ = loaded.value().profile();
        negotiated_features_ = negotiated_profile_.actual.caps.feature_flags;
        domain_ = std::move(domain).value();
        session_.emplace(std::move(loaded).value());
        device_owner_.store(ellm_handle_owner(session_->device()),
                            std::memory_order_release);
        ellm_memory_report_desc changes{};
        changes.base.header.abi_version = ELLM_ABI_VERSION;
        changes.base.header.struct_size =
            static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
        changes.base.device = session_->device();
        changes.tag = ELLM_MEMORY_REPORT_CHANGES;
        changes.reserved = 0;
        changes.acknowledged_serial = 0;
        std::array<ellm_memory_change, MemoryReport::kMaxChanges> records{};
        std::uint64_t count = 0;
        changes.changes = records.data();
        changes.change_capacity = records.size();
        changes.change_count_out = &count;
        const ellm_status status = guard_thunk([&]() -> ellm_status {
          return session_->domain().api().telemetry(&changes.base);
        });
        if (status != ELLM_STATUS_OK) {
          init_error =
              Error(to_status_code(status), "worker: load changes query");
        } else if (count > records.size()) {
          init_error = Error(StatusCode::internal_invariant,
                             "worker: load change count overflow");
        } else if (auto parsed = MemoryReport::from(changes); !parsed) {
          init_error = parsed.error();
        } else {
          load_changes_.assign(records.begin(),
                               records.begin() +
                                   static_cast<std::ptrdiff_t>(count));
          for (const ellm_memory_change &change : load_changes_) {
            if (change.serial > change_serial_) {
              change_serial_ = change.serial;
            }
          }
        }
      }
    }
  }
  if (!init_error.ok()) {
    load_changes_.clear();
    // A session that was already materialized stays owned so the startup
    // failure path can drive the confirmed model/device closure and retry a
    // refused release instead of destroying handles on one failed attempt.
    if (!session_) {
      domain_.reset();
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    init_error_ = init_error;
    init_done_ = true;
  }
  init_cv_.notify_all();
  if (!init_error.ok()) {
    // A rejected or failed load leaves the worker alive only to receive the
    // stop command that releases it; the session, if any, was released above.
    config_.reset();
  }

  std::unique_lock<std::mutex> lock(mutex_);
  while (true) {
    if (replay_ && !command_.has_value() && !stop_ && !token.stop_requested()) {
      replay_->checkpoint(ReplayPhase::worker_idle, ReplayCommandKey{});
    }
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
    if (replay_) {
      replay_->checkpoint(ReplayPhase::worker_command_begin,
                          ReplayCommandKey{});
    }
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
    if (result.kind != WorkerReply::Kind::session_closed) {
      attach_changes(result);
    }
    lock.lock();
    reply_ = std::move(result);
    lock.unlock();
    // Publish the reply before the wake signal, and never while holding the
    // worker lock, so an idle owner cannot observe the signal first.
    if (replay_) {
      replay_->checkpoint(ReplayPhase::worker_command_end, ReplayCommandKey{});
    }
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
  lock.unlock();
  if (!preserve_on_exit_) {
    cleanup_before_exit();
    // Final session release runs on the worker thread. Retry a transiently
    // refused closure; a closure that is still refused is parked for the
    // process lifetime instead of destroying live handles without proof.
    if (session_) {
      bool closed = false;
      for (int attempt = 0; attempt < 64 && !closed; ++attempt) {
        closed = static_cast<bool>(session_->close());
      }
      if (closed) {
        session_.reset();
      } else {
        auto parked = std::make_unique<ParkedWorkerState>();
        parked->session.emplace(std::move(*session_));
        session_.reset();
        retain_parked_state(std::move(parked));
      }
    }
    domain_.reset();
  }
  config_.reset();
}

void DeviceWorker::cleanup_before_exit() noexcept {
  if (session_) {
    ellm_telemetry telemetry{};
    if (read_telemetry(telemetry)) {
      final_telemetry_ = telemetry;
    }
  }
  live_result_.reset();
  live_event_.reset();
  live_plan_.reset();
  live_reservation_.reset();
  live_candidate_.reset();
  deferred_closes_.clear();
  staged_.reset();
}

bool DeviceWorker::read_telemetry(ellm_telemetry &out) const noexcept {
  if (!session_ || session_->domain().api().telemetry == nullptr) {
    return false;
  }
  ellm_telemetry telemetry{};
  telemetry.header.abi_version = ELLM_ABI_VERSION;
  telemetry.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_telemetry));
  ellm_telemetry_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_telemetry_desc));
  desc.device = session_->device();
  desc.telemetry_out = &telemetry;
  const ellm_status status = guard_thunk([&]() -> ellm_status {
    return session_->domain().api().telemetry(&desc);
  });
  if (status != ELLM_STATUS_OK) {
    return false;
  }
  out = telemetry;
  return true;
}

bool DeviceWorker::has_pinned() const noexcept {
  return live_candidate_.has_value() || live_plan_.has_value() ||
         live_reservation_.has_value() || live_event_.has_value() ||
         live_result_.has_value();
}

bool DeviceWorker::cleanup_pinned() noexcept {
  // Child-first: result -> event -> plan -> reservation -> destination.
  if (!close_owned(live_result_)) {
    return false;
  }
  if (!close_owned(live_event_)) {
    return false;
  }
  if (!close_owned(live_plan_)) {
    return false;
  }
  if (!close_owned(live_reservation_)) {
    return false;
  }
  if (!close_sequence_owned(live_candidate_)) {
    return false;
  }
  return true;
}

bool DeviceWorker::cleanup_unsubmitted() noexcept {
  if (!cleanup_pinned()) {
    return false;
  }
  staged_.reset();
  return true;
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
    if (!cleanup_pinned()) {
      // Retain every refused owner for a later child-first retry.
      reply.kind = WorkerReply::Kind::retire_refused;
      reply.status = StatusCode::resource_exhausted;
      return reply;
    }
    staged_.reset();
    reply.kind = WorkerReply::Kind::retired;
    return reply;
  }
  case CommandKind::close_sequence: {
    bool refused = false;
    if (command.sequence && *command.sequence) {
      auto closed = command.sequence->close_requiring_proof();
      if (!closed) {
        refused = true;
        reply.refused = std::move(*command.sequence);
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
    desc.base.device = session_->device();
    desc.base.timeout_ns = 0;
    desc.tag = ELLM_TX_TEARDOWN;
    desc.reserved = 0;
    std::uint32_t destroyed = 0;
    desc.destroyed_out = &destroyed;
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_->domain().api().drain(
          reinterpret_cast<const ellm_drain_desc *>(&desc));
    });
    reply.kind = WorkerReply::Kind::teardown;
    reply.teardown.drained = status == ELLM_STATUS_OK;
    // Destruction proof is the backend's evidence for this device generation;
    // the worker must not manufacture it from its own pinned handles, because
    // those are released only after the proof arrives.
    reply.teardown.destroyed = status == ELLM_STATUS_OK && destroyed != 0;
    ellm_telemetry telemetry{};
    if (read_telemetry(telemetry)) {
      reply.teardown.telemetry = telemetry;
      reply.teardown.clean = transient_clean(telemetry);
    }
    return reply;
  }
  case CommandKind::plain_drain: {
    ellm_drain_desc desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_drain_desc));
    desc.device = session_->device();
    desc.timeout_ns = 0;
    const ellm_status status = guard_thunk(
        [&]() -> ellm_status { return session_->domain().api().drain(&desc); });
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
    desc.device = session_->device();
    desc.telemetry_out = &out;
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_->domain().api().telemetry(&desc);
    });
    reply.kind = WorkerReply::Kind::telemetry;
    reply.status = to_status_code(status);
    if (status == ELLM_STATUS_OK) {
      reply.telemetry = out;
    }
    return reply;
  }
  case CommandKind::memory_sample: {
    if (!session_) {
      reply.kind = WorkerReply::Kind::memory_sample;
      reply.status = StatusCode::internal_invariant;
      return reply;
    }
    ellm_memory_sample sample{};
    sample.header.abi_version = ELLM_ABI_VERSION;
    sample.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_memory_sample));
    ellm_memory_report_desc report{};
    report.base.header.abi_version = ELLM_ABI_VERSION;
    report.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
    report.base.device = session_->device();
    report.base.telemetry_out = nullptr;
    report.tag = ELLM_MEMORY_REPORT_SAMPLE;
    report.reserved = 0;
    report.sample_out = &sample;
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_->domain().api().telemetry(&report.base);
    });
    reply.kind = WorkerReply::Kind::memory_sample;
    reply.status = to_status_code(status);
    if (status == ELLM_STATUS_OK) {
      auto parsed = MemoryReport::from(report);
      if (!parsed) {
        reply.status = parsed.error().code();
      } else {
        reply.memory_sample = sample;
      }
    }
    return reply;
  }
  case CommandKind::close_session: {
    reply.kind = WorkerReply::Kind::session_closed;
    if (!session_) {
      reply.status = StatusCode::ok;
      return reply;
    }
    // Capture the last telemetry snapshot before the context is released.
    ellm_telemetry telemetry{};
    if (read_telemetry(telemetry)) {
      final_telemetry_ = telemetry;
    }
    auto closed = session_->close();
    if (!closed) {
      // A refused model or device release keeps the session and its remaining
      // handles owned so the owner can retry; the charge stays held until the
      // closure outcome is acknowledged.
      reply.status = closed.error().code();
      return reply;
    }
    session_.reset();
    domain_.reset();
    reply.status = StatusCode::ok;
    return reply;
  }
  case CommandKind::stop: {
    if (command.preserve) {
      // Forced destruction without teardown proof: keep every owner, the
      // backend session, the budget, writer and unresolved grant alive instead
      // of attempting release.
      park_quarantined(std::move(command.package));
      reply.kind = WorkerReply::Kind::stopped;
      return reply;
    }
    // Close every retained handle child-first on the worker thread. A refused
    // close is retained until the forced reset below, which also runs on this
    // thread, so no backend handle is ever destroyed on the owner thread.
    (void)cleanup_pinned();
    for (SequenceHandle &sequence : command.package.handles) {
      if (sequence) {
        (void)sequence.close_requiring_proof();
      }
    }
    command.package.handles.clear();
    staged_.reset();
    deferred_closes_.clear();
    // Capture the last telemetry snapshot before session destruction.
    live_result_.reset();
    live_event_.reset();
    live_plan_.reset();
    live_reservation_.reset();
    live_candidate_.reset();
    ellm_telemetry telemetry{};
    if (read_telemetry(telemetry)) {
      final_telemetry_ = telemetry;
    }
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
  if (has_pinned()) {
    reply.kind = WorkerReply::Kind::error;
    reply.status = StatusCode::resource_exhausted;
    return reply;
  }
  auto plan = ExecutionPlan::from(*session_, request.intent, request.cursor,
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
  desc.model = session_->model();
  desc.batch = &batch;
  desc.estimate_out = &estimate;
  const ellm_status status = guard_thunk([&]() -> ellm_status {
    return session_->domain().api().estimate(&desc);
  });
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
  if (has_pinned()) {
    reply.kind = WorkerReply::Kind::error;
    reply.status = StatusCode::resource_exhausted;
    reply.fenced.status = StatusCode::resource_exhausted;
    return reply;
  }

  const ellm_batch_desc batch = staged_->plan.view();
  // Re-estimate before any allocation and bind the physical reserve to the
  // estimate the owner actually approved. Any growth or drift is rejected
  // before reserve/prepare/submit.
  ellm_memory_estimate fresh{};
  fresh.header.abi_version = ELLM_ABI_VERSION;
  fresh.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  ellm_estimate_desc estimate_desc{};
  estimate_desc.header.abi_version = ELLM_ABI_VERSION;
  estimate_desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_estimate_desc));
  estimate_desc.model = session_->model();
  estimate_desc.batch = &batch;
  estimate_desc.estimate_out = &fresh;
  {
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_->domain().api().estimate(&estimate_desc);
    });
    if (status != ELLM_STATUS_OK) {
      staged_.reset();
      reply.kind = WorkerReply::Kind::fenced;
      reply.fenced.status = to_status_code(status);
      return reply;
    }
  }
  const MemoryEstimate fresh_estimate = memory_estimate(fresh);
  if (!same_estimate(fresh_estimate, request.approved_estimate)) {
    staged_.reset();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status =
        estimate_grew(fresh_estimate, request.approved_estimate)
            ? StatusCode::resource_exhausted
            : StatusCode::internal_invariant;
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

  const ellm_memory_estimate approved = abi_estimate(request.approved_estimate);
  ellm_reserve_desc reserve{};
  reserve.header.abi_version = ELLM_ABI_VERSION;
  reserve.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_reserve_desc));
  reserve.model = session_->model();
  reserve.batch = &batch;
  reserve.estimate = &approved;
  ellm_handle raw_reservation = ELLM_HANDLE_INVALID;
  reserve.reservation_out = &raw_reservation;
  {
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_->domain().api().reserve(&reserve);
    });
    if (status != ELLM_STATUS_OK) {
      const bool cleaned = cleanup_unsubmitted();
      reply.kind = WorkerReply::Kind::fenced;
      reply.fenced.status =
          cleaned ? to_status_code(status) : StatusCode::resource_exhausted;
      reply.fenced.pinned = has_pinned();
      return reply;
    }
  }
  auto reservation = Reservation::adopt(domain_, raw_reservation);
  if (!reservation) {
    (void)cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = reservation.error().code();
    reply.fenced.pinned = has_pinned();
    return reply;
  }
  live_reservation_ = std::move(reservation).value();

  ellm_prepare_desc prepare{};
  prepare.header.abi_version = ELLM_ABI_VERSION;
  prepare.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_prepare_desc));
  prepare.model = session_->model();
  prepare.reservation = live_reservation_->get();
  prepare.batch = &batch;
  prepare.epoch = staged_->plan.intent().epoch;
  ellm_handle raw_plan = ELLM_HANDLE_INVALID;
  prepare.plan_out = &raw_plan;
  {
    const ellm_status status = guard_thunk([&]() -> ellm_status {
      return session_->domain().api().prepare(&prepare);
    });
    if (status != ELLM_STATUS_OK) {
      const bool cleaned = cleanup_unsubmitted();
      reply.kind = WorkerReply::Kind::fenced;
      reply.fenced.status = cleaned ? StatusCode::internal_invariant
                                    : StatusCode::resource_exhausted;
      reply.fenced.pinned = has_pinned();
      return reply;
    }
  }
  auto plan = Plan::adopt(domain_, raw_plan);
  if (!plan) {
    (void)cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.status = plan.error().code();
    reply.fenced.pinned = has_pinned();
    return reply;
  }
  live_plan_ = std::move(plan).value();

  // Serialized prepared-to-submit decision. The live control gate is checked
  // under the same lock that records cancellation, so a control that wins
  // before transfer prevents submission regardless of scheduling.
  WorkerControl control = WorkerControl::none;
  if (request.control_gate) {
    std::lock_guard<std::mutex> gate_lock(request.control_gate->mutex);
    const bool shutdown =
        request.control_gate->shutdown ||
        (request.shutdown_flag != nullptr &&
         request.shutdown_flag->load(std::memory_order_acquire));
    if (request.control_gate->cancelled) {
      control = WorkerControl::cancel;
    } else if (shutdown) {
      control = WorkerControl::shutdown;
    } else if (request.clock != nullptr &&
               request.deadline <= request.clock->now()) {
      control = WorkerControl::deadline;
    }
  } else {
    control = control_snapshot(request.serial);
  }
  if (control != WorkerControl::none) {
    (void)cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::aborted;
    reply.fenced.control = control;
    reply.fenced.status = control == WorkerControl::deadline
                              ? StatusCode::deadline_exceeded
                              : StatusCode::cancelled;
    reply.fenced.pinned = has_pinned();
    return reply;
  }

  auto outcome = submit_transaction(domain_, request.negotiated_features,
                                    live_plan_->get(), live_candidate_->get());
  if (std::holds_alternative<RejectedNoWork>(outcome)) {
    (void)cleanup_unsubmitted();
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.submission = SubmissionKind::rejected;
    reply.fenced.status = StatusCode::unsupported_capability;
    reply.fenced.pinned = has_pinned();
    return reply;
  }
  if (std::holds_alternative<Unproven>(outcome)) {
    // Nothing proves the write did not transfer: keep every root, the plan,
    // its owned metadata and the destination pinned for verified teardown.
    reply.kind = WorkerReply::Kind::fenced;
    reply.fenced.submission = SubmissionKind::unproven;
    reply.fenced.status = StatusCode::internal_invariant;
    reply.fenced.control = control_snapshot(request.serial);
    reply.fenced.pinned = has_pinned();
    return reply;
  }

  AcceptedEvent accepted = std::move(std::get<AcceptedEvent>(outcome));
  live_event_ = std::move(accepted.event());
  live_step_ = request.step_id;
  const execution::EventHandle bound{live_event_->get()};
  reply.kind = WorkerReply::Kind::fenced;
  reply.fenced.submission = SubmissionKind::accepted;
  reply.fenced.event = bound;
  if (request.replay != nullptr) {
    const StepIntent &intent = staged_->plan.intent();
    ReplayObservation observation;
    observation.kind = ReplayObservationKind::command_accepted;
    observation.slot = intent.key.slot;
    observation.generation = intent.key.generation;
    observation.epoch = intent.epoch;
    observation.serial = request.serial;
    observation.prior_kv = intent.prior_kv;
    observation.query_count = intent.query_count;
    observation.status = StatusCode::ok;
    request.replay->observe(observation);
  }

  // Test-only: a host-side failure after acceptance must reach the owner as an
  // unclassified worker error so the command is quarantined, not released.
  if (g_host_fault_hook != nullptr) {
    g_host_fault_hook();
  }

  // Drive pending polls to the next observation here without relying on new
  // ingress. Polling continues for as long as the event is pending; a bounded
  // interval keeps cancellation and loss observable without a fixed attempt
  // limit turning a slow fence into a false quarantine.
  while (true) {
    auto polled = session_->poll(*live_event_, 0);
    if (!polled) {
      const StatusCode code = polled.error().code();
      if (code == StatusCode::device_lost) {
        reply.fenced.submission = SubmissionKind::device_lost;
        reply.fenced.status = StatusCode::device_lost;
      } else {
        reply.fenced.submission = SubmissionKind::unproven;
        reply.fenced.status = code;
      }
      return reply;
    }
    const ellm_completion completion = polled.value();
    if (completion.completion_state == ELLM_COMPLETION_PENDING) {
      if (request.replay != nullptr) {
        const StepIntent &intent = staged_->plan.intent();
        request.replay->checkpoint(
            ReplayPhase::worker_poll_pending,
            ReplayCommandKey{intent.key.slot, intent.key.generation,
                             intent.epoch, request.serial});
        if (request.replay->abort_pending_poll()) {
          reply.fenced.submission = SubmissionKind::device_lost;
          reply.fenced.status = StatusCode::device_lost;
          reply.fenced.read_status = StatusCode::device_lost;
          reply.fenced.pinned = has_pinned();
          return reply;
        }
        continue;
      }
      std::this_thread::sleep_for(kPollSlice);
      continue;
    }
    if (completion.completion_state == ELLM_COMPLETION_ERROR) {
      const StatusCode code = to_status_code(completion.operation_status);
      if (code == StatusCode::device_lost) {
        reply.fenced.submission = SubmissionKind::device_lost;
        reply.fenced.status = StatusCode::device_lost;
        reply.fenced.read_status = StatusCode::device_lost;
      } else {
        reply.fenced.status = code;
      }
      reply.fenced.has_result = false;
      reply.fenced.pinned = has_pinned();
      return reply;
    }
    if (completion.operation_status == ELLM_STATUS_DEVICE_LOST) {
      // Terminal device loss must not release the borrowed result or pin any
      // cleanup; keep every root and the batch metadata for verified teardown.
      reply.fenced.submission = SubmissionKind::device_lost;
      reply.fenced.status = StatusCode::device_lost;
      reply.fenced.read_status = StatusCode::device_lost;
      reply.fenced.has_result = false;
      reply.fenced.pinned = has_pinned();
      return reply;
    }
    auto adopted = session_->adopt_result(*live_event_, completion);
    if (!adopted) {
      reply.fenced.status = adopted.error().code();
      reply.fenced.has_result = false;
      reply.fenced.read_status = adopted.error().code();
      reply.fenced.pinned = has_pinned();
      return reply;
    }
    ResultHandle result = std::move(adopted).value();
    auto read = session_->read_result(result, staged_->plan.batch());
    if (!read) {
      const StatusCode read_code = read.error().code();
      reply.fenced.read_status = read_code;
      reply.fenced.has_result = false;
      if (read_code == StatusCode::device_lost) {
        // Preserve the fatal status from either result or selection readback
        // and close the command as device loss, keeping the borrowed result
        // and metadata owned for verified teardown.
        live_result_ = std::move(result);
        reply.fenced.submission = SubmissionKind::device_lost;
        reply.fenced.status = StatusCode::device_lost;
        reply.fenced.pinned = true;
        return reply;
      }
    } else {
      reply.fenced.result = std::move(read).value();
      reply.fenced.has_result = true;
    }
    // Release the borrowed result record on the worker thread; retain it if
    // the backend refuses so a later retire retries child-first.
    (void)result.close();
    if (result) {
      live_result_ = std::move(result);
    }
    // Successfully fenced and read back: transfer the owned batch metadata
    // and the private destination to the owner. Vector move preserves the
    // heap storage the backend observed at prepare; verify it before trusting
    // the reply.
    const ellm_batch_item *const items_before =
        staged_->plan.batch().items().data();
    const std::int32_t *const tokens_before =
        staged_->plan.batch().tokens().data();
    const std::uint32_t *const positions_before =
        staged_->plan.batch().positions().data();
    const std::size_t token_count_before =
        staged_->plan.batch().tokens().size();
    const std::size_t position_count_before =
        staged_->plan.batch().positions().size();
    reply.fenced.plan = std::move(staged_->plan);
    staged_.reset();
    const bool moved_identity_preserved =
        reply.fenced.plan &&
        reply.fenced.plan->batch().items().data() == items_before &&
        reply.fenced.plan->batch().tokens().data() == tokens_before &&
        reply.fenced.plan->batch().tokens().size() == token_count_before &&
        reply.fenced.plan->batch().positions().data() == positions_before &&
        reply.fenced.plan->batch().positions().size() == position_count_before;
    if (!moved_identity_preserved) {
      // The moved batch no longer addresses the storage presented at prepare.
      // Never publish on an unproven identity.
      reply.fenced.has_result = false;
      reply.fenced.read_status = StatusCode::internal_invariant;
      reply.fenced.status = StatusCode::internal_invariant;
    }
    reply.fenced.candidate = std::move(live_candidate_);
    reply.kind = WorkerReply::Kind::fenced;
    if (const ReplyHook hook = g_reply_hook.load(std::memory_order_acquire);
        hook != nullptr) {
      hook(reply.fenced);
    }
    return reply;
  }
}

} // namespace edgellm::execution

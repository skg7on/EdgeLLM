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

// T-M2-06.shutdown / T-M2-06.cycles: public embedding lifecycle shutdown and
// bounded mock lifetime qualification.
//
// The shutdown case holds an accepted command at the mock poll barrier, starts
// a blocked reader, takes an identity snapshot of the device, model, source,
// destination, plan, event and grant, and drives two timed-out shutdown
// attempts. Every identity and charge must remain live across both timeouts;
// only after the held fence is released and the consumed request handle is
// dropped may the retry drain to zero live handles. A timeline validator
// rejects a relocated early release even though its final release counts
// balance with the positive control.
//
// The cycles case runs 100 fresh public create/load/submit/poll/drain/destroy
// lifetimes against the explicit mock from the embedding test profile,
// alternating normal and in-flight cancelled work (the mock poll barrier orders
// each cancellation), and checks each cycle independently for one terminal,
// zero live backend handles, balanced grants and constant host baseline.

#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include <nlohmann/json.hpp>

#include "runtime/engine_internal.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;
using edgellm::BackendDescriptor;
using edgellm::BackendRegistry;
using edgellm::Deadline;
using edgellm::EndReason;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::EngineConfig;
using edgellm::EngineLimits;
using edgellm::KvPrecision;
using edgellm::LedgerSnapshot;
using edgellm::ModelConfig;
using edgellm::ModelHandle;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestId;
using edgellm::RequestSpec;
using edgellm::Result;
using edgellm::SamplingOptions;
using edgellm::StatusCode;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;

constexpr std::uint64_t kEmbeddingBudget = std::uint64_t{64} << 20;
constexpr std::uint32_t kTinyVocabSize = 260;
constexpr std::uint32_t kTinyContext = 64;

std::string tiny_root() {
  return edgellm::test::source_path("fixtures/tiny-gqa");
}

// ---------------------------------------------------------------------------
// Timeline recording and validation.
// ---------------------------------------------------------------------------

enum class TimelineKind : std::uint8_t {
  open_device,
  load_model,
  create_sequence,
  reserve,
  prepare,
  submit,
  poll_entered,
  poll_released,
  read_result,
  release,
};

struct TimelineEvent {
  TimelineKind kind = TimelineKind::open_device;
  ellm_handle handle = ELLM_HANDLE_INVALID;
  std::uint64_t seq = 0;
};

bool tracked_identity_kind(ellm_handle handle) noexcept {
  switch (ellm_handle_kind(handle)) {
  case ELLM_HANDLE_DEVICE:
  case ELLM_HANDLE_MODEL:
  case ELLM_HANDLE_SEQUENCE:
  case ELLM_HANDLE_RESERVATION:
  case ELLM_HANDLE_PLAN:
  case ELLM_HANDLE_EVENT:
    return true;
  default:
    return false;
  }
}

std::string handle_name(ellm_handle handle) {
  switch (ellm_handle_kind(handle)) {
  case ELLM_HANDLE_DEVICE:
    return "device";
  case ELLM_HANDLE_MODEL:
    return "model";
  case ELLM_HANDLE_SEQUENCE:
    return "sequence";
  case ELLM_HANDLE_RESERVATION:
    return "grant";
  case ELLM_HANDLE_PLAN:
    return "plan";
  case ELLM_HANDLE_EVENT:
    return "event";
  case ELLM_HANDLE_RESULT:
    return "result";
  default:
    return "other";
  }
}

struct IdentitySnapshot {
  ellm_handle device = ELLM_HANDLE_INVALID;
  ellm_handle model = ELLM_HANDLE_INVALID;
  std::vector<ellm_handle> sequences;
  ellm_handle grant = ELLM_HANDLE_INVALID;
  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_handle event = ELLM_HANDLE_INVALID;

  bool operator==(const IdentitySnapshot &) const = default;

  [[nodiscard]] std::uint32_t count() const noexcept {
    return static_cast<std::uint32_t>(
        (device != ELLM_HANDLE_INVALID) + (model != ELLM_HANDLE_INVALID) +
        sequences.size() + (grant != ELLM_HANDLE_INVALID) +
        (plan != ELLM_HANDLE_INVALID) + (event != ELLM_HANDLE_INVALID));
  }

  [[nodiscard]] std::vector<ellm_handle> all() const {
    std::vector<ellm_handle> out;
    if (device != ELLM_HANDLE_INVALID) {
      out.push_back(device);
    }
    if (model != ELLM_HANDLE_INVALID) {
      out.push_back(model);
    }
    for (ellm_handle sequence : sequences) {
      out.push_back(sequence);
    }
    if (grant != ELLM_HANDLE_INVALID) {
      out.push_back(grant);
    }
    if (plan != ELLM_HANDLE_INVALID) {
      out.push_back(plan);
    }
    if (event != ELLM_HANDLE_INVALID) {
      out.push_back(event);
    }
    return out;
  }
};

struct LiveSnapshot {
  std::uint32_t outstanding_leases = 0;
  std::uint64_t retained_bytes = 0;
  std::uint64_t ledger_resident = 0;
  std::uint64_t ledger_pending = 0;
  std::uint64_t ledger_retiring = 0;
  std::uint32_t backend_live = 0;
  IdentitySnapshot identities;

  bool operator==(const LiveSnapshot &) const = default;
};

struct TimelineVerdict {
  bool ok = false;
  std::string reason;
};

// Validates the shutdown lifecycle ordering of one observed timeline:
//   * a real fence (successful read_result) was observed;
//   * the device, model, every sequence (source and private destination), the
//     step grant, the plan and the event were all observed;
//   * none of those identities was released before the fence;
//   * every one was released exactly once after the fence, and the model was
//     released before the device;
//   * no tracked-kind handle was released twice or without being observed.
TimelineVerdict
validate_shutdown_timeline(const std::vector<TimelineEvent> &events) {
  std::size_t fence = events.size();
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind == TimelineKind::read_result) {
      fence = index;
      break;
    }
  }
  if (fence == events.size()) {
    return {false, "missing fence: no successful read_result observed"};
  }

  IdentitySnapshot expected;
  std::size_t sequence_count = 0;
  for (const TimelineEvent &event : events) {
    switch (event.kind) {
    case TimelineKind::open_device:
      expected.device = event.handle;
      break;
    case TimelineKind::load_model:
      expected.model = event.handle;
      break;
    case TimelineKind::create_sequence:
      expected.sequences.push_back(event.handle);
      ++sequence_count;
      break;
    case TimelineKind::reserve:
      expected.grant = event.handle;
      break;
    case TimelineKind::prepare:
      expected.plan = event.handle;
      break;
    case TimelineKind::submit:
      expected.event = event.handle;
      break;
    default:
      break;
    }
  }
  if (expected.device == ELLM_HANDLE_INVALID ||
      expected.model == ELLM_HANDLE_INVALID || sequence_count < 2 ||
      expected.grant == ELLM_HANDLE_INVALID ||
      expected.plan == ELLM_HANDLE_INVALID ||
      expected.event == ELLM_HANDLE_INVALID) {
    return {false, "incomplete identity set: expected device, model, source, "
                   "destination, grant, plan and event"};
  }

  const std::vector<ellm_handle> required = expected.all();
  const std::set<ellm_handle> required_set(required.begin(), required.end());

  for (std::size_t index = 0; index < fence; ++index) {
    const TimelineEvent &event = events[index];
    if (event.kind != TimelineKind::release) {
      continue;
    }
    if (tracked_identity_kind(event.handle) ||
        required_set.count(event.handle) != 0) {
      return {false,
              "premature release before fence: " + handle_name(event.handle)};
    }
  }

  std::map<ellm_handle, std::uint32_t> release_counts;
  std::map<ellm_handle, std::size_t> release_positions;
  for (std::size_t index = fence + 1; index < events.size(); ++index) {
    const TimelineEvent &event = events[index];
    if (event.kind != TimelineKind::release) {
      continue;
    }
    if (!tracked_identity_kind(event.handle)) {
      continue;
    }
    if (required_set.count(event.handle) == 0) {
      return {false,
              "unexpected tracked release: " + handle_name(event.handle)};
    }
    ++release_counts[event.handle];
    if (release_positions.count(event.handle) == 0) {
      release_positions[event.handle] = index;
    }
  }
  for (ellm_handle handle : required) {
    const std::uint32_t count = release_counts[handle];
    if (count == 0) {
      return {false, "unreleased handle after drain: " + handle_name(handle)};
    }
    if (count != 1) {
      return {false, "duplicate release after drain: " + handle_name(handle)};
    }
  }
  if (release_positions[expected.model] >= release_positions[expected.device]) {
    return {false, "device released before model"};
  }
  return {true, "ok"};
}

std::vector<TimelineEvent>
inject_early_release(std::vector<TimelineEvent> events) {
  auto target = events.end();
  for (auto it = events.begin(); it != events.end(); ++it) {
    if (it->kind == TimelineKind::release &&
        ellm_handle_kind(it->handle) == ELLM_HANDLE_PLAN) {
      target = it;
      break;
    }
  }
  if (target == events.end()) {
    return {};
  }
  const TimelineEvent moved = *target;
  events.erase(target);
  auto fence = events.end();
  for (auto it = events.begin(); it != events.end(); ++it) {
    if (it->kind == TimelineKind::read_result) {
      fence = it;
      break;
    }
  }
  events.insert(fence, moved);
  return events;
}

std::map<ellm_handle, std::uint32_t>
release_histogram(const std::vector<TimelineEvent> &events) {
  std::map<ellm_handle, std::uint32_t> counts;
  for (const TimelineEvent &event : events) {
    if (event.kind == TimelineKind::release) {
      ++counts[event.handle];
    }
  }
  return counts;
}

// ---------------------------------------------------------------------------
// Test-only mock poll barrier and handle recorder.
// ---------------------------------------------------------------------------

class ShutdownBarrier {
public:
  void reset() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pause_poll_ = false;
      poll_entered_ = false;
      poll_released_ = false;
    }
    std::lock_guard<std::mutex> lock(timeline_mutex_);
    events_.clear();
    next_seq_ = 1;
  }

  void arm_poll_pause() {
    std::lock_guard<std::mutex> lock(mutex_);
    pause_poll_ = true;
    poll_entered_ = false;
    poll_released_ = false;
  }

  bool wait_poll_entered(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] { return poll_entered_; });
  }

  void release_poll() {
    std::lock_guard<std::mutex> lock(mutex_);
    pause_poll_ = false;
    poll_released_ = true;
    cv_.notify_all();
  }

  void pause_at_poll() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!pause_poll_) {
      return;
    }
    poll_entered_ = true;
    cv_.notify_all();
    cv_.wait(lock, [&] { return poll_released_; });
  }

  void record(TimelineKind kind, ellm_handle handle) {
    std::lock_guard<std::mutex> lock(timeline_mutex_);
    events_.push_back(TimelineEvent{kind, handle, next_seq_++});
  }

  std::vector<TimelineEvent> events() {
    std::lock_guard<std::mutex> lock(timeline_mutex_);
    return events_;
  }

  IdentitySnapshot identities() {
    std::lock_guard<std::mutex> lock(timeline_mutex_);
    std::set<ellm_handle> released;
    for (const TimelineEvent &event : events_) {
      if (event.kind == TimelineKind::release &&
          event.handle != ELLM_HANDLE_INVALID) {
        released.insert(event.handle);
      }
    }
    IdentitySnapshot snapshot;
    for (const TimelineEvent &event : events_) {
      if (released.count(event.handle) != 0) {
        continue;
      }
      switch (event.kind) {
      case TimelineKind::open_device:
        snapshot.device = event.handle;
        break;
      case TimelineKind::load_model:
        snapshot.model = event.handle;
        break;
      case TimelineKind::create_sequence:
        snapshot.sequences.push_back(event.handle);
        break;
      case TimelineKind::reserve:
        snapshot.grant = event.handle;
        break;
      case TimelineKind::prepare:
        snapshot.plan = event.handle;
        break;
      case TimelineKind::submit:
        snapshot.event = event.handle;
        break;
      default:
        break;
      }
    }
    return snapshot;
  }

  std::uint32_t tracked_live() { return identities().count(); }

  std::uint32_t events_recorded() {
    std::lock_guard<std::mutex> lock(timeline_mutex_);
    return static_cast<std::uint32_t>(events_.size());
  }

private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool pause_poll_ = false;
  bool poll_entered_ = false;
  bool poll_released_ = false;

  std::mutex timeline_mutex_;
  std::vector<TimelineEvent> events_;
  std::uint64_t next_seq_ = 1;
};

ShutdownBarrier *g_barrier = nullptr;
ellm_backend_api g_original_api{};

ellm_status wrap_open_device(const ellm_open_device_desc *desc) noexcept {
  const ellm_status status = g_original_api.open_device(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr &&
      desc->device_out != nullptr && *desc->device_out != ELLM_HANDLE_INVALID) {
    g_barrier->record(TimelineKind::open_device, *desc->device_out);
  }
  return status;
}

ellm_status wrap_load_model(const ellm_load_model_desc *desc) noexcept {
  const ellm_status status = g_original_api.load_model(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr &&
      desc->model_out != nullptr && *desc->model_out != ELLM_HANDLE_INVALID) {
    g_barrier->record(TimelineKind::load_model, *desc->model_out);
  }
  return status;
}

ellm_status
wrap_create_sequence(const ellm_create_sequence_desc *desc) noexcept {
  const ellm_status status = g_original_api.create_sequence(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr &&
      desc->sequence_out != nullptr &&
      *desc->sequence_out != ELLM_HANDLE_INVALID) {
    g_barrier->record(TimelineKind::create_sequence, *desc->sequence_out);
  }
  return status;
}

ellm_status wrap_reserve(const ellm_reserve_desc *desc) noexcept {
  const ellm_status status = g_original_api.reserve(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr &&
      desc->reservation_out != nullptr &&
      *desc->reservation_out != ELLM_HANDLE_INVALID) {
    g_barrier->record(TimelineKind::reserve, *desc->reservation_out);
  }
  return status;
}

ellm_status wrap_prepare(const ellm_prepare_desc *desc) noexcept {
  const ellm_status status = g_original_api.prepare(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr &&
      desc->plan_out != nullptr && *desc->plan_out != ELLM_HANDLE_INVALID) {
    g_barrier->record(TimelineKind::prepare, *desc->plan_out);
  }
  return status;
}

ellm_status wrap_submit(const ellm_submit_desc *desc) noexcept {
  const ellm_status status = g_original_api.submit(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr &&
      desc->event_out != nullptr && *desc->event_out != ELLM_HANDLE_INVALID) {
    g_barrier->record(TimelineKind::submit, *desc->event_out);
  }
  return status;
}

ellm_status wrap_poll(const ellm_poll_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    g_barrier->record(TimelineKind::poll_entered, desc->event);
    g_barrier->pause_at_poll();
    g_barrier->record(TimelineKind::poll_released, desc->event);
  }
  return g_original_api.poll(desc);
}

ellm_status wrap_read_result(const ellm_read_result_desc *desc) noexcept {
  const ellm_status status = g_original_api.read_result(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr) {
    g_barrier->record(TimelineKind::read_result, desc->result);
  }
  return status;
}

ellm_status wrap_read_selection(const ellm_read_selection_desc *desc) noexcept {
  return g_original_api.read_selection(desc);
}

ellm_status wrap_release(const ellm_release_desc *desc) noexcept {
  const ellm_status status = g_original_api.release(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr && desc != nullptr) {
    g_barrier->record(TimelineKind::release, desc->handle);
  }
  return status;
}

ellm_status wrap_estimate(const ellm_estimate_desc *desc) noexcept {
  return g_original_api.estimate(desc);
}

ellm_status wrap_probe(const ellm_probe_desc *desc) noexcept {
  return g_original_api.probe(desc);
}

ellm_status wrap_model_caps(const ellm_model_caps_desc *desc) noexcept {
  return g_original_api.model_caps(desc);
}

ellm_status wrap_telemetry(const ellm_telemetry_desc *desc) noexcept {
  return g_original_api.telemetry(desc);
}

ellm_status wrap_drain(const ellm_drain_desc *desc) noexcept {
  return g_original_api.drain(desc);
}

// Installs the built-ins into a scratch registry to capture the mock table,
// then registers a copy of the mock table whose lifecycle entries pass through
// the test barrier. The production table is never modified.
Result<void> register_wrapped_shutdown_mock(BackendRegistry &registry) {
  BackendRegistry base;
  if (auto registered = edgellm::register_builtins(base); !registered) {
    return fail<void>(registered.error());
  }
  auto found = base.find("mock");
  if (!found) {
    return fail<void>(found.error());
  }
  g_original_api = found.value().api;
  ellm_backend_api api = g_original_api;
  api.open_device = &wrap_open_device;
  api.load_model = &wrap_load_model;
  api.probe = &wrap_probe;
  api.model_caps = &wrap_model_caps;
  api.create_sequence = &wrap_create_sequence;
  api.estimate = &wrap_estimate;
  api.reserve = &wrap_reserve;
  api.prepare = &wrap_prepare;
  api.submit = &wrap_submit;
  api.poll = &wrap_poll;
  api.read_result = &wrap_read_result;
  api.read_selection = &wrap_read_selection;
  api.release = &wrap_release;
  api.telemetry = &wrap_telemetry;
  api.drain = &wrap_drain;
  BackendDescriptor descriptor;
  descriptor.id = "mock";
  descriptor.device = found.value().device;
  descriptor.api = api;
  return registry.add(std::move(descriptor));
}

class RegistrarScope {
public:
  RegistrarScope() {
    EngineAccess::set_builtin_registrar_for_test(
        &register_wrapped_shutdown_mock);
  }
  RegistrarScope(const RegistrarScope &) = delete;
  RegistrarScope &operator=(const RegistrarScope &) = delete;
  ~RegistrarScope() { EngineAccess::set_builtin_registrar_for_test(nullptr); }
};

class BarrierScope {
public:
  explicit BarrierScope(ShutdownBarrier &barrier) { g_barrier = &barrier; }
  BarrierScope(const BarrierScope &) = delete;
  BarrierScope &operator=(const BarrierScope &) = delete;
  ~BarrierScope() { g_barrier = nullptr; }
};

// ---------------------------------------------------------------------------
// Engine construction and observations.
// ---------------------------------------------------------------------------

std::unique_ptr<Engine> create_public_engine(std::string_view backend,
                                             std::uint64_t budget) {
  auto config = EngineConfig::from(std::string(backend), budget);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return nullptr;
  }
  auto created = Engine::create(std::move(config).value());
  CHECK(created.has_value());
  if (!created.has_value()) {
    return nullptr;
  }
  return std::move(created).value();
}

std::optional<ModelHandle> load_tiny(Engine &engine) {
  auto config = ModelConfig::from(tiny_root(), KvPrecision::fp32);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return std::nullopt;
  }
  auto loaded = engine.load_model(std::move(config).value());
  CHECK(loaded.has_value());
  if (!loaded.has_value()) {
    return std::nullopt;
  }
  return std::move(loaded).value();
}

LiveSnapshot live_snapshot(Engine &engine, ShutdownBarrier &barrier) {
  LiveSnapshot snapshot;
  const auto residency = EngineAccess::residency(engine);
  const LedgerSnapshot ledger = EngineAccess::ledger_snapshot(engine);
  snapshot.outstanding_leases = residency.outstanding_leases;
  snapshot.retained_bytes = residency.retained_bytes;
  snapshot.ledger_resident = ledger.resident;
  snapshot.ledger_pending = ledger.pending;
  snapshot.ledger_retiring = ledger.retiring;
  snapshot.backend_live = barrier.tracked_live();
  snapshot.identities = barrier.identities();
  return snapshot;
}

bool telemetry_zero(const ellm_telemetry &telemetry) {
  return telemetry.live_plans == 0 && telemetry.live_events == 0 &&
         telemetry.live_results == 0 && telemetry.live_reservations == 0 &&
         telemetry.live_sequences == 0;
}

std::uint64_t expected_host_baseline() {
  RawLimits raw;
  raw.slots = 1;
  raw.ingress_count = 1;
  raw.ingress_bytes =
      static_cast<std::uint64_t>(kTinyContext) * sizeof(TokenId);
  raw.mailbox_tokens = kTinyContext;
  raw.max_prompt_tokens = kTinyContext;
  raw.max_prompt_bytes = raw.ingress_bytes;
  raw.max_new_tokens = kTinyContext;
  raw.context = kTinyContext;
  raw.vocab_size = kTinyVocabSize;
  raw.seed = 0;
  auto limits = EngineLimits::from(raw);
  if (!limits) {
    return 0;
  }
  auto host = edgellm::host_storage_breakdown(limits.value(), kTinyContext);
  if (!host) {
    return 0;
  }
  return host.value().total;
}

// ---------------------------------------------------------------------------
// T-M2-06.shutdown
// ---------------------------------------------------------------------------

struct ReaderResult {
  std::atomic<bool> ready{false};
  std::atomic<int> tokens{0};
  std::atomic<int> terminals{0};
  std::atomic<int> tokens_after_terminal{0};
  std::atomic<int> duplicate_terminals{0};
  std::atomic<bool> failed{false};
  std::atomic<EndReason> reason{EndReason::failed};
  std::atomic<StatusCode> status{StatusCode::ok};
};

void run_blocked_reader(Engine &engine, RequestHandle &handle,
                        ReaderResult &reader) {
  reader.ready.store(true, std::memory_order_release);
  while (true) {
    auto event = engine.poll(handle, 10s);
    if (!event) {
      if (event.error().code() != StatusCode::timeout) {
        reader.failed.store(true, std::memory_order_release);
      }
      break;
    }
    if (std::holds_alternative<TokenEvent>(event.value())) {
      if (reader.terminals.load(std::memory_order_acquire) > 0) {
        reader.tokens_after_terminal.fetch_add(1, std::memory_order_acq_rel);
      }
      reader.tokens.fetch_add(1, std::memory_order_acq_rel);
      continue;
    }
    const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
    if (reader.terminals.fetch_add(1, std::memory_order_acq_rel) > 0) {
      reader.duplicate_terminals.fetch_add(1, std::memory_order_acq_rel);
    }
    reader.reason.store(terminal.reason(), std::memory_order_release);
    reader.status.store(terminal.status(), std::memory_order_release);
    // A zero-timeout poll after the terminal must never surface another event.
    while (true) {
      auto after = engine.poll(handle, 0ms);
      if (!after) {
        break;
      }
      if (std::holds_alternative<TokenEvent>(after.value())) {
        reader.tokens_after_terminal.fetch_add(1, std::memory_order_acq_rel);
      } else {
        reader.terminals.fetch_add(1, std::memory_order_acq_rel);
        reader.duplicate_terminals.fetch_add(1, std::memory_order_acq_rel);
      }
    }
    break;
  }
}

void test_timeout_then_retry() {
  ShutdownBarrier barrier;
  BarrierScope barrier_scope(barrier);
  RegistrarScope registrar_scope;

  std::unique_ptr<Engine> engine =
      create_public_engine("mock", kEmbeddingBudget);
  if (!engine) {
    return;
  }
  auto binding = load_tiny(*engine);
  CHECK(binding.has_value());
  if (!binding.has_value()) {
    return;
  }
  CHECK(binding->backend_id() == "mock");
  CHECK(binding->max_context() == kTinyContext);

  barrier.arm_poll_pause();
  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max(), 2306);
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return;
  }
  auto submitted = engine->submit(std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    barrier.release_poll();
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  CHECK(barrier.wait_poll_entered(5s));

  // Snapshot of the accepted command's physical identities: device, model,
  // source, destination, plan, event and grant.
  const IdentitySnapshot expected_identities = barrier.identities();
  CHECK(expected_identities.device != ELLM_HANDLE_INVALID);
  CHECK(expected_identities.model != ELLM_HANDLE_INVALID);
  CHECK(expected_identities.sequences.size() == 2);
  CHECK(expected_identities.grant != ELLM_HANDLE_INVALID);
  CHECK(expected_identities.plan != ELLM_HANDLE_INVALID);
  CHECK(expected_identities.event != ELLM_HANDLE_INVALID);
  CHECK(expected_identities.count() == 7);
  const LiveSnapshot live_before = live_snapshot(*engine, barrier);
  CHECK(live_before.outstanding_leases == 1);
  CHECK(live_before.identities == expected_identities);

  // Start a blocked reader; the worker is held at the mock poll barrier so no
  // event can be published before shutdown closes admission.
  ReaderResult reader;
  std::thread reader_thread(
      [&] { run_blocked_reader(*engine, handle, reader); });
  while (!reader.ready.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(1ms);
  }
  std::this_thread::sleep_for(20ms);

  auto first_shutdown = engine->shutdown(0ms);
  CHECK(!first_shutdown.has_value());
  if (!first_shutdown.has_value()) {
    CHECK(first_shutdown.error().code() == StatusCode::timeout);
  }
  auto second_shutdown = engine->shutdown(1ms);
  CHECK(!second_shutdown.has_value());
  if (!second_shutdown.has_value()) {
    CHECK(second_shutdown.error().code() == StatusCode::timeout);
  }

  const bool admission_closed =
      !EngineAccess::diagnostics(*engine).admission_open;
  const LiveSnapshot live_during_timeout = live_snapshot(*engine, barrier);
  CHECK(admission_closed && live_before == live_during_timeout);
  CHECK(live_during_timeout.identities == expected_identities);
  CHECK(barrier.tracked_live() == 7);

  // A submit after closure is rejected without disturbing the held command.
  auto late_spec =
      RequestSpec::from({1}, 1, SamplingOptions::greedy(), 0, Deadline::max());
  CHECK(late_spec.has_value());
  if (late_spec.has_value()) {
    auto late = engine->submit(std::move(late_spec).value());
    CHECK(!late.has_value());
    if (!late.has_value()) {
      CHECK(late.error().code() == StatusCode::cancelled);
    }
  }
  CHECK(live_snapshot(*engine, barrier) == live_during_timeout);

  reader_thread.join();
  const int terminal_count = reader.terminals.load(std::memory_order_acquire);
  const int tokens_after_terminal =
      reader.tokens_after_terminal.load(std::memory_order_acquire);
  CHECK(!reader.failed.load(std::memory_order_acquire));
  CHECK(terminal_count == 1 && tokens_after_terminal == 0);
  CHECK(reader.duplicate_terminals.load(std::memory_order_acquire) == 0);
  CHECK(reader.reason.load(std::memory_order_acquire) == EndReason::shutdown);
  CHECK(reader.status.load(std::memory_order_acquire) == StatusCode::cancelled);

  // Release the held fence and drop the consumed request handle first.
  barrier.release_poll();
  handle.reset();
  const auto drained = engine->shutdown(5s);
  CHECK(drained.has_value());
  const auto retried = engine->shutdown(0ms);
  CHECK(retried.has_value());
  const auto repeated = engine->shutdown(0ms);
  CHECK(repeated.has_value());

  const auto final_residency = EngineAccess::residency(*engine);
  const LedgerSnapshot final_ledger = EngineAccess::ledger_snapshot(*engine);
  const std::uint32_t live_after = barrier.tracked_live();
  const std::uint32_t outstanding_leases = final_residency.outstanding_leases;
  const std::uint64_t pending_bytes = final_ledger.pending;
  CHECK(live_after == 0 && outstanding_leases == 0 && pending_bytes == 0);
  CHECK(final_residency.retained_bytes == 0);
  CHECK(final_ledger.retiring == 0 && final_ledger.active_grants == 0);
  CHECK(final_ledger.resident == expected_host_baseline());
  auto final_telemetry = EngineAccess::final_backend_telemetry(*engine);
  CHECK(final_telemetry.has_value());
  if (final_telemetry.has_value()) {
    CHECK(telemetry_zero(final_telemetry.value()));
  }

  // Timeline positive control, red control and matching final release counts.
  const std::vector<TimelineEvent> timeline = barrier.events();
  const TimelineVerdict positive = validate_shutdown_timeline(timeline);
  CHECK(positive.ok);
  if (!positive.ok) {
    std::fprintf(stderr, "positive timeline invalid: %s\n",
                 positive.reason.c_str());
  }
  const std::vector<TimelineEvent> red = inject_early_release(timeline);
  CHECK(!red.empty());
  const TimelineVerdict negative = validate_shutdown_timeline(red);
  CHECK(!negative.ok);
  CHECK(negative.reason.find("before fence") != std::string::npos);
  // The relocated release leaves the final counts identical: only the fence
  // ordering distinguishes the red timeline from the positive control.
  CHECK(release_histogram(timeline) == release_histogram(red));
  CHECK(positive.ok && release_histogram(timeline) == release_histogram(red));

  // Destruction after a completed drain performs no additional release.
  const auto releases_before_destruction = release_histogram(timeline);
  engine.reset();
  CHECK(release_histogram(barrier.events()) == releases_before_destruction);
  CHECK(barrier.tracked_live() == 0);
}

void test_cancel_wins_before_shutdown() {
  ShutdownBarrier barrier;
  BarrierScope barrier_scope(barrier);
  RegistrarScope registrar_scope;

  std::unique_ptr<Engine> engine =
      create_public_engine("mock", kEmbeddingBudget);
  if (!engine) {
    return;
  }
  auto binding = load_tiny(*engine);
  CHECK(binding.has_value());
  if (!binding.has_value()) {
    return;
  }

  barrier.arm_poll_pause();
  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max(), 2306);
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return;
  }
  auto submitted = engine->submit(std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    barrier.release_poll();
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  const RequestId request_id = handle.id();
  CHECK(barrier.wait_poll_entered(5s));

  // Cancel while the accepted command is held at poll; cancellation wins over
  // the later shutdown and publishes exactly one cancelled terminal.
  engine->cancel(request_id);
  barrier.release_poll();

  int terminals = 0;
  int tokens = 0;
  EndReason reason = EndReason::failed;
  StatusCode status = StatusCode::ok;
  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (std::chrono::steady_clock::now() < deadline) {
    auto event = engine->poll(handle, 2s);
    if (!event) {
      if (event.error().code() == StatusCode::timeout) {
        continue;
      }
      break;
    }
    if (std::holds_alternative<TokenEvent>(event.value())) {
      ++tokens;
      continue;
    }
    const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
    ++terminals;
    reason = terminal.reason();
    status = terminal.status();
    break;
  }
  CHECK(terminals == 1 && tokens == 0);
  CHECK(reason == EndReason::cancelled && status == StatusCode::cancelled);
  handle.reset();

  CHECK(engine->shutdown(5s).has_value());
  const auto residency = EngineAccess::residency(*engine);
  const LedgerSnapshot ledger = EngineAccess::ledger_snapshot(*engine);
  CHECK(residency.outstanding_leases == 0);
  CHECK(residency.retained_bytes == 0);
  CHECK(ledger.pending == 0 && ledger.retiring == 0 &&
        ledger.active_grants == 0);
  CHECK(ledger.resident == expected_host_baseline());
  CHECK(barrier.tracked_live() == 0);
  auto final_telemetry = EngineAccess::final_backend_telemetry(*engine);
  CHECK(final_telemetry.has_value());
  if (final_telemetry.has_value()) {
    CHECK(telemetry_zero(final_telemetry.value()));
  }
  const TimelineVerdict verdict = validate_shutdown_timeline(barrier.events());
  CHECK(verdict.ok);
  if (!verdict.ok) {
    std::fprintf(stderr, "cancel timeline invalid: %s\n",
                 verdict.reason.c_str());
  }
}

// ---------------------------------------------------------------------------
// T-M2-06.cycles
// ---------------------------------------------------------------------------

struct CycleStats {
  int attempted = 0;
  int completed = 0;
  int failures = 0;
  int normal_cycles = 0;
  int cancelled_cycles = 0;
  double total_drain_ms = 0.0;
  double max_drain_ms = 0.0;
  std::uint64_t baseline_bytes = 0;
  std::uint64_t max_loaded_resident_bytes = 0;
  std::uint64_t max_loaded_peak_bytes = 0;
  std::uint32_t max_live_handles_during_cycle = 0;
};

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

void test_cycles() {
  const std::string text =
      edgellm::test::read_file("configs/test_profiles/embedding.json");
  CHECK(!text.empty());
  if (text.empty()) {
    return;
  }
  const nlohmann::json profile = nlohmann::json::parse(text);
  const std::string backend =
      profile.at("engine").at("backend").get<std::string>();
  const std::uint64_t application_bytes =
      profile.at("engine").at("application_bytes").get<std::uint64_t>();
  const std::uint32_t profile_context =
      profile.at("engine").at("context").get<std::uint32_t>();
  const std::uint64_t seed =
      profile.at("engine").at("seed").get<std::uint64_t>();
  const int count = profile.at("cycles").at("count").get<int>();
  const std::vector<TokenId> prompt =
      profile.at("cycles").at("prompt").get<std::vector<TokenId>>();
  const std::uint32_t output_cap =
      profile.at("cycles").at("output_cap").get<std::uint32_t>();
  CHECK(backend == "mock");
  CHECK(application_bytes == kEmbeddingBudget);
  CHECK(profile_context == kTinyContext);
  CHECK(seed == 2306);
  CHECK(count == 100);
  CHECK((prompt == std::vector<TokenId>{1, 2, 3}));
  CHECK(output_cap == 2);

  const std::uint64_t expected_baseline = expected_host_baseline();
  CHECK(expected_baseline > 0);

  ShutdownBarrier barrier;
  BarrierScope barrier_scope(barrier);
  RegistrarScope registrar_scope;

  CycleStats stats;
  for (int cycle = 0; cycle < count; ++cycle) {
    stats.attempted += 1;
    barrier.reset();
    const bool cancelled_cycle = (cycle % 2) == 1;
    bool cycle_ok = true;

    std::unique_ptr<Engine> engine =
        create_public_engine(backend, application_bytes);
    if (!engine) {
      stats.failures += 1;
      continue;
    }

    auto model_config = ModelConfig::from(tiny_root(), KvPrecision::fp32);
    CHECK(model_config.has_value());
    auto loaded = model_config.has_value()
                      ? engine->load_model(std::move(model_config).value())
                      : edgellm::Result<ModelHandle>(
                            edgellm::Error(StatusCode::internal_invariant));
    if (!loaded.has_value()) {
      stats.failures += 1;
      continue;
    }
    const ModelHandle binding = std::move(loaded).value();
    if (binding.backend_id() != backend ||
        binding.max_context() != profile_context ||
        binding.kv() != KvPrecision::fp32) {
      cycle_ok = false;
    }

    const LedgerSnapshot loaded_ledger = EngineAccess::ledger_snapshot(*engine);
    stats.max_loaded_resident_bytes =
        std::max(stats.max_loaded_resident_bytes, loaded_ledger.resident);
    stats.max_loaded_peak_bytes =
        std::max(stats.max_loaded_peak_bytes, loaded_ledger.peak);

    if (cancelled_cycle) {
      barrier.arm_poll_pause();
    }
    auto spec = RequestSpec::from(prompt, output_cap, SamplingOptions::greedy(),
                                  0, Deadline::max(), seed);
    CHECK(spec.has_value());
    if (!spec.has_value()) {
      stats.failures += 1;
      continue;
    }
    auto submitted = engine->submit(std::move(spec).value());
    if (!submitted.has_value()) {
      cycle_ok = false;
      if (cancelled_cycle) {
        barrier.release_poll();
      }
      stats.failures += 1;
      continue;
    }
    RequestHandle handle = std::move(submitted).value();

    if (cancelled_cycle) {
      if (!barrier.wait_poll_entered(5s)) {
        cycle_ok = false;
      }
      engine->cancel(handle.id());
      barrier.release_poll();
    }

    std::vector<TokenId> ids;
    int terminal_count = 0;
    int duplicate_terminals = 0;
    EndReason reason = EndReason::failed;
    StatusCode status = StatusCode::ok;
    const auto poll_deadline = std::chrono::steady_clock::now() + 10s;
    bool poll_failed = false;
    while (std::chrono::steady_clock::now() < poll_deadline) {
      auto event = engine->poll(handle, 2s);
      if (!event) {
        if (event.error().code() == StatusCode::timeout) {
          continue;
        }
        poll_failed = true;
        break;
      }
      if (std::holds_alternative<TokenEvent>(event.value())) {
        if (terminal_count > 0) {
          duplicate_terminals += 1;
        }
        ids.push_back(std::get<TokenEvent>(event.value()).token);
        continue;
      }
      const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
      ++terminal_count;
      reason = terminal.reason();
      status = terminal.status();
      break;
    }
    if (poll_failed || terminal_count != 1 || duplicate_terminals != 0) {
      cycle_ok = false;
    }
    if (cancelled_cycle) {
      if (reason != EndReason::cancelled || status != StatusCode::cancelled ||
          !ids.empty()) {
        cycle_ok = false;
      }
    } else if (reason != EndReason::max_tokens || status != StatusCode::ok ||
               ids != std::vector<TokenId>{4, 5}) {
      cycle_ok = false;
    }
    const std::uint32_t live_during = barrier.tracked_live();
    stats.max_live_handles_during_cycle =
        std::max(stats.max_live_handles_during_cycle, live_during);
    handle.reset();

    const auto drain_start = std::chrono::steady_clock::now();
    const auto drained = engine->shutdown(10s);
    const double drain_ms = elapsed_ms(drain_start);
    stats.total_drain_ms += drain_ms;
    stats.max_drain_ms = std::max(stats.max_drain_ms, drain_ms);
    if (!drained.has_value()) {
      cycle_ok = false;
    }

    const auto residency = EngineAccess::residency(*engine);
    const LedgerSnapshot ledger = EngineAccess::ledger_snapshot(*engine);
    if (cycle == 0) {
      stats.baseline_bytes = ledger.resident;
    }
    if (residency.outstanding_leases != 0 || residency.retained_bytes != 0 ||
        ledger.pending != 0 || ledger.retiring != 0 ||
        ledger.active_grants != 0 || ledger.resident != expected_baseline ||
        ledger.resident != stats.baseline_bytes ||
        barrier.tracked_live() != 0) {
      cycle_ok = false;
    }
    auto final_telemetry = EngineAccess::final_backend_telemetry(*engine);
    if (!final_telemetry.has_value() ||
        !telemetry_zero(final_telemetry.value())) {
      cycle_ok = false;
    }

    // Destruction must leave no live backend handle or late release.
    const auto releases_before_destroy = release_histogram(barrier.events());
    engine.reset();
    if (barrier.tracked_live() != 0 ||
        release_histogram(barrier.events()) != releases_before_destroy) {
      cycle_ok = false;
    }

    if (cycle_ok) {
      stats.completed += 1;
      if (cancelled_cycle) {
        stats.cancelled_cycles += 1;
      } else {
        stats.normal_cycles += 1;
      }
    } else {
      stats.failures += 1;
    }
  }

  CHECK(stats.attempted == count);
  CHECK(stats.completed == count);
  CHECK(stats.failures == 0);
  CHECK(stats.baseline_bytes == expected_baseline);
  CHECK(stats.cancelled_cycles == count / 2);
  CHECK(stats.normal_cycles == count / 2);

  std::printf(
      "{\"case\":\"T-M2-06.cycles\",\"backend\":\"%s\",\"attempted\":%d,"
      "\"completed\":%d,\"failures\":%d,\"normal\":%d,\"cancelled\":%d,"
      "\"baseline_bytes\":%llu,\"expected_baseline_bytes\":%llu,"
      "\"max_loaded_resident_bytes\":%llu,\"max_loaded_peak_bytes\":%llu,"
      "\"max_drain_ms\":%.3f,\"total_drain_ms\":%.3f,"
      "\"max_live_handles_during_cycle\":%u,\"device_cycles\":0}\n",
      backend.c_str(), stats.attempted, stats.completed, stats.failures,
      stats.normal_cycles, stats.cancelled_cycles,
      static_cast<unsigned long long>(stats.baseline_bytes),
      static_cast<unsigned long long>(expected_baseline),
      static_cast<unsigned long long>(stats.max_loaded_resident_bytes),
      static_cast<unsigned long long>(stats.max_loaded_peak_bytes),
      stats.max_drain_ms, stats.total_drain_ms,
      stats.max_live_handles_during_cycle);
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <shutdown|cycles>\n", argv[0]);
    return 2;
  }
  const std::string_view mode(argv[1]);
  if (mode == "shutdown") {
    test_timeout_then_retry();
    test_cancel_wins_before_shutdown();
  } else if (mode == "cycles") {
    test_cycles();
  } else {
    std::fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
  }
  if (edgellm::test::failures != 0) {
    return 1;
  }
  return 0;
}

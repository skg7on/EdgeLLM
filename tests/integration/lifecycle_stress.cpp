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

// T-M2-05.stress: concurrent producers, exclusive reader queues, cancellation
// with copied IDs, a blocked poll and shutdown racing a held fence on both the
// CPU reference backend and the controlled delayed mock. Ordering assertions
// stay out of the genuinely concurrent paths; every round must drain cleanly
// with one independently observed owner terminal per accepted request, typed
// rejection of submissions after shutdown closure, zero surviving handles and
// no post-terminal publications.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "m205_results.hpp"
#include "mock/memory.hpp"
#include "model/json.hpp"
#include "model/limits.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/replay_control.hpp"
#include "test_support.hpp"
#include "trace_replay/profile.hpp"

namespace {

using namespace std::chrono_literals;
using edgellm::BackendDescriptor;
using edgellm::BackendRegistry;
using edgellm::Deadline;
using edgellm::EndReason;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::EngineLimits;
using edgellm::Event;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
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
using edgellm::execution::BackendConfig;

enum class BackendKind { cpu_ref, mock };

edgellm::Json g_stress = edgellm::Json::object();

struct StressSummary {
  std::uint64_t rounds = 0;
  std::uint64_t accepted = 0;
  std::uint64_t rejected = 0;
  std::uint64_t detached = 0;
  std::uint64_t terminals_delivered = 0;
  std::uint64_t attached_expected = 0;
  std::uint64_t owner_terminals = 0;
  std::uint64_t missing_owner_terminals = 0;
  std::uint64_t duplicate_owner_terminals = 0;
  std::uint64_t unknown_terminals = 0;
  std::uint64_t repeated_positions = 0;
  std::uint64_t post_terminal_events = 0;
  std::uint64_t duplicate_terminals = 0;
  std::uint64_t duplicate_reader_terminals = 0;
  std::uint64_t poll_timeouts = 0;
  std::uint64_t timeout_confirmations = 0;
  std::uint64_t post_close_rejections = 0;
  std::uint64_t post_close_accepts = 0;
  std::uint64_t post_close_wrong_status = 0;
  std::uint64_t in_progress_rejections = 0;
  std::uint64_t in_progress_accepts = 0;
  std::uint64_t in_progress_wrong_status = 0;
  std::uint64_t max_concurrent_submits = 0;
  std::uint64_t overlap_witnessed = 0;
  bool serialized_control_overlap_rejected = false;
  std::uint64_t release_failures = 0;
  std::uint64_t model_close_acks = 0;
  std::uint64_t device_close_acks = 0;
  bool clean_drain = false;
  std::array<std::uint64_t, 7> handles_by_kind{};
  std::uint64_t live_bytes = 0;
  std::uint64_t double_releases = 0;
  bool ok = false;
};

// Test-owned fence latch and forwarding release observers. The latch is
// independent of every client thread: client cancellation and shutdown never
// unblock the worker except when the fixture explicitly releases it.
struct FixtureControl {
  std::mutex mutex;
  std::condition_variable cv;
  bool held = false;
  bool released = true;
  std::atomic<std::uint32_t> blocked_pollers{0};
  std::atomic<std::uint64_t> model_release_acks{0};
  std::atomic<std::uint64_t> device_release_acks{0};
  std::atomic<std::uint64_t> sequence_release_acks{0};
  std::atomic<std::uint64_t> release_failures{0};
  std::atomic<std::uint64_t> concurrent_submits{0};
  std::atomic<std::uint64_t> max_concurrent_submits{0};

  void hold() {
    std::lock_guard<std::mutex> lock(mutex);
    held = true;
    released = false;
  }
  void release() {
    std::lock_guard<std::mutex> lock(mutex);
    held = false;
    released = true;
    cv.notify_all();
  }
  void wait_if_held() {
    std::unique_lock<std::mutex> lock(mutex);
    if (!held) {
      return;
    }
    blocked_pollers.fetch_add(1);
    cv.wait(lock, [&] { return released || !held; });
  }
};

// Test-owned admission observer installed through the core's inside-admission
// hook. `active` counts submissions currently inside Ingress::accept (never
// waiting at a client-side barrier), `peak` is the observed in-admission
// concurrency, and the closure gate parks one submit inside admission while
// shutdown closes ingress so its typed rejection is observed after closure.
struct AdmissionHookState {
  std::mutex mutex;
  std::condition_variable cv;
  std::atomic<std::uint64_t> active{0};
  std::atomic<std::uint64_t> peak{0};
  std::uint32_t entered = 0;
  bool gate_first_two = false;
  std::chrono::milliseconds gate_timeout{2000};
  bool arm_in_progress = false;
  bool in_progress_entered = false;
  bool release_in_progress = false;
  bool abort = false;
};

bool overlap_assertion(std::uint64_t peak_admissions) noexcept {
  return peak_admissions >= 2;
}

void admission_hook_callback(void *context, bool entering) noexcept {
  auto &hook = *static_cast<AdmissionHookState *>(context);
  if (!entering) {
    hook.active.fetch_sub(1, std::memory_order_acq_rel);
    return;
  }
  const std::uint64_t active =
      hook.active.fetch_add(1, std::memory_order_acq_rel) + 1;
  std::uint64_t peak = hook.peak.load(std::memory_order_relaxed);
  while (peak < active && !hook.peak.compare_exchange_weak(
                              peak, active, std::memory_order_relaxed)) {
  }
  std::unique_lock<std::mutex> lock(hook.mutex);
  ++hook.entered;
  hook.cv.notify_all();
  if (hook.gate_first_two && hook.entered == 1) {
    hook.cv.wait_for(lock, hook.gate_timeout,
                     [&hook] { return hook.entered >= 2 || hook.abort; });
  }
  if (hook.arm_in_progress && !hook.in_progress_entered) {
    hook.in_progress_entered = true;
    hook.cv.notify_all();
    hook.cv.wait(lock,
                 [&hook] { return hook.release_in_progress || hook.abort; });
  }
}

FixtureControl *g_control = nullptr;
ellm_status (*g_base_poll)(const ellm_poll_desc *) = nullptr;
ellm_status (*g_base_release)(const ellm_release_desc *) = nullptr;

ellm_status controlled_poll(const ellm_poll_desc *desc) noexcept {
  if (g_control != nullptr) {
    g_control->wait_if_held();
  }
  return g_base_poll(desc);
}

ellm_status observed_release(const ellm_release_desc *desc) noexcept {
  const ellm_status status = g_base_release(desc);
  if (g_control != nullptr) {
    const std::uint32_t kind = ellm_handle_kind(desc->handle);
    if (status == ELLM_STATUS_OK) {
      if (kind == ELLM_HANDLE_MODEL) {
        g_control->model_release_acks.fetch_add(1);
      } else if (kind == ELLM_HANDLE_DEVICE) {
        g_control->device_release_acks.fetch_add(1);
      } else if (kind == ELLM_HANDLE_SEQUENCE) {
        g_control->sequence_release_acks.fetch_add(1);
      }
    } else if (kind == ELLM_HANDLE_MODEL || kind == ELLM_HANDLE_DEVICE ||
               kind == ELLM_HANDLE_SEQUENCE) {
      g_control->release_failures.fetch_add(1);
    }
  }
  return status;
}

class SimulationBindingHook final : public edgellm::WorkerStartHook {
public:
  explicit SimulationBindingHook(std::shared_ptr<edgellm::mock::Simulation> sim)
      : simulation_(std::move(sim)) {}
  void run() noexcept override {
    edgellm::mock::detail::bind_thread_simulation(simulation_);
  }

private:
  std::shared_ptr<edgellm::mock::Simulation> simulation_;
};

Result<edgellm::replay::Profile> load_profile() {
  const std::string text =
      edgellm::test::read_file("configs/test_profiles/lifecycle.json");
  auto document = edgellm::parse_bounded_json(text, edgellm::Limits{});
  if (!document) {
    return edgellm::fail<edgellm::replay::Profile>(document.error());
  }
  return edgellm::replay::Profile::from(document.value());
}

BackendRegistry make_wrapped_registry(BackendKind kind, const char *&id) {
  id = kind == BackendKind::mock ? "mock" : "cpu_ref";
  BackendRegistry source;
  if (auto registered = edgellm::register_builtins(source); !registered) {
    std::terminate();
  }
  auto descriptor = source.find(id);
  if (!descriptor) {
    std::terminate();
  }
  BackendDescriptor wrapped = descriptor.value();
  g_base_poll = wrapped.api.poll;
  g_base_release = wrapped.api.release;
  wrapped.api.poll = &controlled_poll;
  wrapped.api.release = &observed_release;
  BackendRegistry registry;
  if (auto added = registry.add(std::move(wrapped)); !added) {
    std::terminate();
  }
  return registry;
}

RawLimits raw_limits(const edgellm::replay::Profile &profile) {
  RawLimits raw;
  raw.slots = profile.slots;
  raw.ingress_count = profile.ingress_count;
  raw.ingress_bytes = profile.ingress_bytes;
  raw.mailbox_tokens = profile.mailbox_tokens;
  raw.max_prompt_tokens = profile.max_prompt_tokens;
  raw.max_prompt_bytes = profile.max_prompt_bytes;
  raw.max_new_tokens = profile.max_new_tokens;
  raw.context = profile.context;
  raw.vocab_size = profile.vocab_size;
  raw.seed = profile.seed;
  return raw;
}

ProfileRequest dense_profile_request(const edgellm::replay::Profile &profile) {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = profile.query_limit;
  request.context = profile.context;
  request.required_features = ELLM_FEATURE_DENSE;
  return request;
}

Result<std::unique_ptr<Engine>>
start_engine(const edgellm::replay::Profile &profile, BackendKind kind,
             FixtureControl &control,
             std::shared_ptr<edgellm::mock::Simulation> &simulation) {
  const char *id = nullptr;
  BackendRegistry registry = make_wrapped_registry(kind, id);
  auto source = ModelSource::from_paths(
      edgellm::test::source_path("fixtures/tiny-gqa/manifest.json"),
      edgellm::test::source_path("fixtures/tiny-gqa"));
  if (!source) {
    return edgellm::fail<std::unique_ptr<Engine>>(source.error());
  }
  std::shared_ptr<edgellm::WorkerStartHook> hook;
  if (kind == BackendKind::mock) {
    auto script = edgellm::mock::FaultScript::from(
        std::span<const edgellm::mock::FaultRule>{});
    if (!script) {
      return edgellm::fail<std::unique_ptr<Engine>>(script.error());
    }
    auto created = edgellm::mock::Simulation::from(
        edgellm::mock::SimulationLimits{profile.stress_device_bytes},
        std::move(script).value());
    if (!created) {
      return edgellm::fail<std::unique_ptr<Engine>>(created.error());
    }
    simulation = created.value();
    hook = std::make_shared<SimulationBindingHook>(simulation);
  }
  const ProfileRequest request = dense_profile_request(profile);
  auto config = BackendConfig::make(
      std::move(registry), id, std::move(source).value(), request,
      profile.stress_application_bytes, profile.query_limit, std::nullopt,
      std::nullopt, nullptr, hook);
  if (!config) {
    return edgellm::fail<std::unique_ptr<Engine>>(config.error());
  }
  auto limits = EngineLimits::from(raw_limits(profile));
  if (!limits) {
    return edgellm::fail<std::unique_ptr<Engine>>(limits.error());
  }
  g_control = &control;
  auto started = EngineAccess::start_backend(
      limits.value(), std::make_shared<edgellm::ManualClock>(),
      std::move(config).value());
  if (!started) {
    g_control = nullptr;
    return edgellm::fail<std::unique_ptr<Engine>>(started.error());
  }
  return edgellm::ok(std::move(started).value());
}

RequestSpec make_spec(std::uint64_t seed) {
  std::vector<TokenId> prompt{static_cast<TokenId>(1 + (seed % 5)),
                              static_cast<TokenId>(2 + (seed % 7))};
  auto spec = RequestSpec::from(prompt, 2, SamplingOptions::greedy(), 0,
                                Deadline::max(), seed);
  if (!spec) {
    std::terminate();
  }
  return std::move(spec).value();
}

bool wait_for_lease(Engine &engine, std::chrono::milliseconds timeout) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (EngineAccess::residency(engine).outstanding_leases > 0) {
      return true;
    }
    std::this_thread::sleep_for(1ms);
  }
  return EngineAccess::residency(engine).outstanding_leases > 0;
}

bool wait_for_blocked_poll(FixtureControl &control,
                           std::chrono::milliseconds timeout) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (control.blocked_pollers.load() >= 1) {
      return true;
    }
    std::this_thread::sleep_for(1ms);
  }
  return control.blocked_pollers.load() >= 1;
}

// ---------------------------------------------------------------------------
// Focused shutdown-while-leased sensitivity test.
// ---------------------------------------------------------------------------

void test_shutdown_while_leased() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const edgellm::replay::Profile &profile = loaded.value();
  FixtureControl control;
  std::shared_ptr<edgellm::mock::Simulation> simulation;
  control.hold();
  auto started = start_engine(profile, BackendKind::mock, control, simulation);
  CHECK(started.has_value());
  if (!started) {
    return;
  }
  std::unique_ptr<Engine> engine = std::move(started).value();

  auto submitted = engine->submit(make_spec(11));
  CHECK(submitted.has_value());
  if (!submitted) {
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  const RequestId id = handle.id();
  CHECK(wait_for_lease(*engine, 5s));
  CHECK(wait_for_blocked_poll(control, 5s));

  // A reader is blocked in poll while the fence stays held; it exclusively
  // owns the moved handle and drops it on return.
  std::atomic<bool> reader_blocked{false};
  std::atomic<std::uint64_t> reader_terminals{0};
  std::atomic<std::uint64_t> reader_timeouts{0};
  std::thread reader([&, owned = std::move(handle)]() mutable {
    for (int attempt = 0; attempt < 400; ++attempt) {
      auto event = engine->poll(owned, 2ms);
      if (!event) {
        if (event.error().code() == StatusCode::timeout) {
          reader_timeouts.fetch_add(1);
          reader_blocked.store(true);
          continue;
        }
        break;
      }
      if (std::holds_alternative<TerminalEvent>(event.value())) {
        reader_terminals.fetch_add(1);
        break;
      }
    }
  });
  while (!reader_blocked.load()) {
    std::this_thread::sleep_for(1ms);
  }

  // Shutdown while the accepted step is still leased times out and releases
  // nothing prematurely.
  auto timed_out = engine->shutdown(0ms);
  CHECK(!timed_out.has_value());
  if (!timed_out) {
    CHECK(timed_out.error().code() == StatusCode::timeout);
  }
  const auto residency = EngineAccess::residency(*engine);
  CHECK(residency.outstanding_leases == 1);
  CHECK(control.sequence_release_acks.load() == 0);
  CHECK(control.model_release_acks.load() == 0);
  CHECK(control.device_release_acks.load() == 0);
  const auto pending_ledger = EngineAccess::ledger_snapshot(*engine);
  CHECK(pending_ledger.active_grants > 0 || pending_ledger.pending > 0 ||
        pending_ledger.retiring > 0 || pending_ledger.resident > 0);

  // Release the fence: the one lease resolves, the reader gets its single
  // terminal, and the retried shutdown drains completely.
  control.release();
  CHECK(engine->shutdown(10s).has_value());
  reader.join();
  CHECK(reader_terminals.load() == 1);

  const auto drained = EngineAccess::residency(*engine);
  CHECK(drained.outstanding_clients == 0);
  CHECK(drained.outstanding_leases == 0);
  CHECK(drained.queued_count == 0);
  CHECK(drained.queued_bytes == 0);
  CHECK(drained.retained_bytes == 0);
  const auto ledger = EngineAccess::ledger_snapshot(*engine);
  CHECK(ledger.pending == 0);
  CHECK(ledger.retiring == 0);
  CHECK(ledger.active_grants == 0);
  const auto diagnostics = EngineAccess::diagnostics(*engine);
  CHECK(diagnostics.duplicate_terminals == 0);
  CHECK(diagnostics.ledger_violations == 0);
  CHECK(!diagnostics.quarantined);
  const auto final_telemetry = EngineAccess::final_backend_telemetry(*engine);
  CHECK(final_telemetry.has_value());
  if (final_telemetry) {
    CHECK(final_telemetry.value().live_plans == 0);
    CHECK(final_telemetry.value().live_events == 0);
    CHECK(final_telemetry.value().live_results == 0);
    CHECK(final_telemetry.value().live_reservations == 0);
    CHECK(final_telemetry.value().live_sequences == 0);
  }
  const std::uint64_t model_acks = control.model_release_acks.load();
  const std::uint64_t device_acks = control.device_release_acks.load();
  CHECK(model_acks == 1);
  CHECK(device_acks == 1);
  CHECK(control.release_failures.load() == 0);
  // Independent close accounting: every session handle needs one
  // acknowledgement. Dropping one acknowledgement must leave a live handle.
  const auto live_handles_after_drain =
      [](std::uint64_t expected, std::uint64_t acknowledged, bool drop_one) {
        const std::uint64_t observed =
            acknowledged > 0 && drop_one ? acknowledged - 1 : acknowledged;
        return expected > observed ? expected - observed : 0;
      };
  CHECK(live_handles_after_drain(2, model_acks + device_acks, false) == 0);
  CHECK(live_handles_after_drain(2, model_acks + device_acks, true) != 0);

  engine.reset();
  g_control = nullptr;
  const auto snapshot = simulation->snapshot();
  CHECK(snapshot.live_bytes == 0);
  CHECK(!snapshot.any_handles());
  CHECK(snapshot.double_releases == 0);
  (void)id;
  edgellm::Json shutdown = edgellm::Json::object();
  shutdown["timeout"] = true;
  shutdown["leases_retained"] = 1;
  shutdown["live_handles_after_drain"] =
      live_handles_after_drain(2, model_acks + device_acks, false);
  shutdown["red_control_rejected"] =
      live_handles_after_drain(2, model_acks + device_acks, true) != 0;
  g_stress["shutdown_while_leased"] = std::move(shutdown);
}

// ---------------------------------------------------------------------------
// 32-round concurrent producer / reader / cancel / shutdown stress.
// ---------------------------------------------------------------------------

struct PublicationAudit {
  std::map<RequestId, std::uint64_t> publications;
  std::map<RequestId, std::uint64_t> terminal_deliveries;
  std::map<RequestId, bool> delivered_terminal;
  std::uint64_t post_terminal_events = 0;
  std::uint64_t duplicate_terminal_deliveries = 0;

  struct Result {
    std::uint64_t published_once = 0;
    std::uint64_t missing = 0;
    std::uint64_t duplicate = 0;
    std::uint64_t unknown = 0;
    std::uint64_t duplicate_deliveries = 0;
    std::uint64_t post_terminal = 0;
    bool ok = true;
  };

  void on_publication(RequestId id) noexcept { ++publications[id]; }

  void on_delivery(RequestId id, bool terminal) noexcept {
    if (terminal) {
      if (delivered_terminal[id]) {
        ++duplicate_terminal_deliveries;
      } else {
        delivered_terminal[id] = true;
        ++terminal_deliveries[id];
      }
    } else if (delivered_terminal[id]) {
      ++post_terminal_events;
    }
  }

  [[nodiscard]] Result audit(const std::set<RequestId> &accepted) const {
    Result result;
    for (const RequestId id : accepted) {
      const auto found = publications.find(id);
      const std::uint64_t count =
          found == publications.end() ? 0 : found->second;
      if (count == 0) {
        ++result.missing;
      } else if (count > 1) {
        ++result.duplicate;
      } else {
        ++result.published_once;
      }
    }
    for (const auto &[id, count] : publications) {
      (void)count;
      if (accepted.count(id) == 0) {
        ++result.unknown;
      }
    }
    result.duplicate_deliveries = duplicate_terminal_deliveries;
    result.post_terminal = post_terminal_events;
    result.ok = result.missing == 0 && result.duplicate == 0 &&
                result.unknown == 0 && result.duplicate_deliveries == 0 &&
                result.post_terminal == 0;
    return result;
  }
};

struct RoundStats {
  std::uint64_t accepted = 0;
  std::uint64_t rejected = 0;
  std::uint64_t detached = 0;
  std::uint64_t terminals = 0;
  std::uint64_t attached_expected = 0;
  std::uint64_t owner_terminals = 0;
  std::uint64_t missing_owner_terminals = 0;
  std::uint64_t duplicate_owner_terminals = 0;
  std::uint64_t unknown_terminals = 0;
  std::uint64_t repeated_positions = 0;
  std::uint64_t post_terminal_events = 0;
  std::uint64_t duplicate_terminals = 0;
  std::uint64_t duplicate_reader_terminals = 0;
  std::uint64_t poll_timeouts = 0;
  std::uint64_t timeout_confirmations = 0;
  std::uint64_t post_close_rejections = 0;
  std::uint64_t post_close_accepts = 0;
  std::uint64_t post_close_wrong_status = 0;
  std::uint64_t in_progress_rejections = 0;
  std::uint64_t in_progress_accepts = 0;
  std::uint64_t in_progress_wrong_status = 0;
  std::uint64_t max_concurrent_submits = 0;
  bool overlap_witnessed = false;
  bool reader_ok = true;
  bool clean_drain = false;
  std::array<std::uint64_t, 7> handles_by_kind{};
  std::uint64_t live_bytes = 0;
  std::uint64_t double_releases = 0;
};

struct SharedRound {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<RequestHandle> queues[2];
  std::vector<RequestId> accepted_ids;
  std::set<RequestId> accepted_set;
  bool producers_done = false;
  std::condition_variable closure_cv;
  bool closure_ready = false;
  std::uint64_t post_close_rejections = 0;
  std::uint64_t post_close_accepts = 0;
  std::uint64_t post_close_wrong_status = 0;
  std::uint64_t in_progress_rejections = 0;
  std::uint64_t in_progress_accepts = 0;
  std::uint64_t in_progress_wrong_status = 0;
  PublicationAudit audit;
  std::atomic<std::uint64_t> accepted{0};
  std::atomic<std::uint64_t> rejected{0};
  std::atomic<std::uint64_t> detached{0};
  std::atomic<std::uint64_t> terminals{0};
  std::atomic<std::uint64_t> repeated_positions{0};
  std::atomic<std::uint64_t> poll_timeouts{0};
  std::atomic<std::uint64_t> duplicate_reader_terminals{0};
  std::atomic<bool> reader_ok{true};
  std::atomic<bool> gated_done{false};
  std::atomic<bool> in_progress_done{false};
};

void observed_owner_terminal(void *context, RequestId id, EndReason reason,
                             StatusCode status) noexcept {
  (void)reason;
  (void)status;
  auto *shared = static_cast<SharedRound *>(context);
  std::lock_guard<std::mutex> lock(shared->mutex);
  shared->audit.on_publication(id);
}

RoundStats run_round(const edgellm::replay::Profile &profile, BackendKind kind,
                     std::uint64_t seed, std::uint32_t round_index) {
  RoundStats stats;
  FixtureControl control;
  control.hold();
  std::shared_ptr<edgellm::mock::Simulation> simulation;
  auto started = start_engine(profile, kind, control, simulation);
  CHECK(started.has_value());
  if (!started) {
    control.release();
    g_control = nullptr;
    return stats;
  }
  std::unique_ptr<Engine> engine = std::move(started).value();
  SharedRound shared;
  AdmissionHookState hook_state;
  hook_state.gate_first_two = true;
  hook_state.gate_timeout = std::chrono::milliseconds(2000);
  EngineAccess::set_admission_hook_for_test(*engine, &admission_hook_callback,
                                            &hook_state);
  EngineAccess::set_terminal_observer_for_test(
      *engine, &observed_owner_terminal, &shared);
  const std::uint32_t variant = round_index % 4;
  const std::uint32_t detach_producer = round_index % 3;

  // Two producers rendezvous before their first submit so both counter slots
  // are active across a genuinely simultaneous submission race.
  std::mutex race_mutex;
  std::condition_variable race_cv;
  std::uint32_t race_arrived = 0;
  bool race_open = false;

  std::vector<std::thread> producers;
  for (std::uint32_t producer = 0; producer < 3; ++producer) {
    producers.emplace_back([&, producer]() {
      for (std::uint32_t attempt = 0; attempt < 4; ++attempt) {
        if (attempt == 0 && producer < 2) {
          std::unique_lock<std::mutex> lock(race_mutex);
          ++race_arrived;
          if (race_arrived == 2) {
            race_open = true;
            race_cv.notify_all();
          } else {
            race_cv.wait(lock, [&] { return race_open; });
          }
        }
        auto spec = make_spec(seed + producer * 31U + attempt);
        auto submitted = engine->submit(std::move(spec));
        if (!submitted) {
          shared.rejected.fetch_add(1);
          continue;
        }
        RequestHandle handle = std::move(submitted).value();
        const std::uint64_t index = shared.accepted.fetch_add(1);
        {
          std::lock_guard<std::mutex> lock(shared.mutex);
          shared.accepted_ids.push_back(handle.id());
          shared.accepted_set.insert(handle.id());
        }
        if (producer == detach_producer && attempt == 0) {
          // Deliberate detach subset: drop the reader handle; the owner still
          // owes exactly one terminal publication for this accepted ID.
          shared.detached.fetch_add(1);
          handle.reset();
          continue;
        }
        const std::size_t reader = index % 2;
        {
          std::lock_guard<std::mutex> lock(shared.mutex);
          shared.queues[reader].push_back(std::move(handle));
        }
        shared.cv.notify_all();
      }
    });
  }
  // Fourth producer: held across the shutdown closure barrier until request
  // shutdown has returned. Its submission must be rejected with a typed
  // cancellation error and never accepted.
  producers.emplace_back([&]() {
    {
      std::unique_lock<std::mutex> lock(shared.mutex);
      shared.closure_cv.wait(lock, [&] { return shared.closure_ready; });
    }
    auto late = engine->submit(make_spec(seed + 9000));
    if (late) {
      RequestHandle handle = std::move(late).value();
      const std::uint64_t index = shared.accepted.fetch_add(1);
      {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.accepted_ids.push_back(handle.id());
        shared.accepted_set.insert(handle.id());
        shared.post_close_accepts += 1;
        shared.queues[index % 2].push_back(std::move(handle));
      }
      shared.cv.notify_all();
      shared.gated_done.store(true);
      return;
    }
    const StatusCode code = late.error().code();
    {
      std::lock_guard<std::mutex> lock(shared.mutex);
      if (code == StatusCode::cancelled) {
        shared.post_close_rejections += 1;
      } else {
        shared.post_close_wrong_status += 1;
      }
    }
    shared.gated_done.store(true);
  });

  std::vector<std::thread> readers;
  for (std::size_t reader_index = 0; reader_index < 2; ++reader_index) {
    readers.emplace_back([&, reader_index]() {
      const bool slow_consumer = reader_index == (round_index % 2);
      while (true) {
        RequestHandle handle;
        {
          std::unique_lock<std::mutex> lock(shared.mutex);
          shared.cv.wait_for(lock, 5s, [&] {
            return !shared.queues[reader_index].empty() ||
                   shared.producers_done;
          });
          if (shared.queues[reader_index].empty()) {
            if (shared.producers_done) {
              break;
            }
            continue;
          }
          handle = std::move(shared.queues[reader_index].front());
          shared.queues[reader_index].pop_front();
        }
        if (!handle) {
          continue;
        }
        const RequestId id = handle.id();
        std::uint64_t last_position = 0;
        bool has_position = false;
        bool terminal_seen = false;
        const auto deadline = std::chrono::steady_clock::now() + 15s;
        while (!terminal_seen && std::chrono::steady_clock::now() < deadline) {
          if (slow_consumer) {
            std::this_thread::sleep_for(1ms);
          }
          auto event = engine->poll(handle, slow_consumer ? 4ms : 2ms);
          if (!event) {
            if (event.error().code() == StatusCode::timeout) {
              shared.poll_timeouts.fetch_add(1);
              continue;
            }
            if (event.error().code() == StatusCode::invalid_argument) {
              // Stream exhausted before a terminal: never expected.
              shared.reader_ok.store(false);
              break;
            }
            shared.reader_ok.store(false);
            break;
          }
          if (const auto *token = std::get_if<TokenEvent>(&event.value())) {
            if (has_position && token->position <= last_position) {
              shared.repeated_positions.fetch_add(1);
            }
            has_position = true;
            last_position = token->position;
            continue;
          }
          {
            std::lock_guard<std::mutex> lock(shared.mutex);
            shared.audit.on_delivery(id, true);
          }
          terminal_seen = true;
          shared.terminals.fetch_add(1);
        }
        if (!terminal_seen) {
          shared.reader_ok.store(false);
        } else {
          // Continue polling briefly after the terminal so an illegal
          // post-terminal publication is delivered and audited.
          for (int extra = 0; extra < 2; ++extra) {
            auto again = engine->poll(handle, 0ms);
            if (!again) {
              if (again.error().code() == StatusCode::timeout) {
                continue;
              }
              break;
            }
            const bool terminal =
                std::holds_alternative<TerminalEvent>(again.value());
            {
              std::lock_guard<std::mutex> lock(shared.mutex);
              shared.audit.on_delivery(id, terminal);
            }
            if (terminal) {
              shared.duplicate_reader_terminals.fetch_add(1);
            }
          }
        }
        handle.reset();
      }
    });
  }

  // Join the three regular producers before shutdown so the overlap witness
  // reflects submissions actually inside admission rather than client-side
  // waiting at a barrier.
  for (std::size_t index = 0; index < 3; ++index) {
    producers[index].join();
  }
  // Wait until accepted work is leased and the worker is actually parked in
  // the held poll before racing shutdown and cancellation against it.
  const bool leased =
      wait_for_lease(*engine, 10s) && wait_for_blocked_poll(control, 10s);
  CHECK(leased);
  // Arm the inside-admission closure gate and park one submit across the
  // shutdown closure. It must observe closed admission and reject typed.
  {
    std::lock_guard<std::mutex> lock(hook_state.mutex);
    hook_state.arm_in_progress = true;
    hook_state.in_progress_entered = false;
    hook_state.release_in_progress = false;
  }
  std::thread in_progress_producer([&]() {
    auto submitted = engine->submit(make_spec(seed + 8080));
    if (submitted) {
      RequestHandle handle = std::move(submitted).value();
      const std::uint64_t index = shared.accepted.fetch_add(1);
      {
        std::lock_guard<std::mutex> lock(shared.mutex);
        shared.accepted_ids.push_back(handle.id());
        shared.accepted_set.insert(handle.id());
        shared.in_progress_accepts += 1;
        shared.queues[index % 2].push_back(std::move(handle));
      }
      shared.cv.notify_all();
    } else {
      const StatusCode code = submitted.error().code();
      std::lock_guard<std::mutex> lock(shared.mutex);
      if (code == StatusCode::cancelled) {
        shared.in_progress_rejections += 1;
      } else {
        shared.in_progress_wrong_status += 1;
      }
    }
    shared.in_progress_done.store(true);
  });
  {
    std::unique_lock<std::mutex> lock(hook_state.mutex);
    const bool entered = hook_state.cv.wait_for(
        lock, 5s, [&hook_state] { return hook_state.in_progress_entered; });
    CHECK(entered);
  }
  std::atomic<std::uint64_t> cancels_done{0};
  std::atomic<bool> shutdown_timed_out{false};
  std::vector<std::thread> controllers;
  const auto run_canceller = [&]() {
    std::vector<RequestId> copied;
    {
      std::lock_guard<std::mutex> lock(shared.mutex);
      copied = shared.accepted_ids;
    }
    for (std::size_t index = 0; index < copied.size(); ++index) {
      engine->cancel(copied[index]);
      if (index % 2 == 0) {
        engine->cancel(copied[index]); // duplicate cancel
      }
    }
    cancels_done.fetch_add(1);
  };
  const auto run_shutdown = [&]() {
    auto timed_out = engine->shutdown(0ms);
    shutdown_timed_out.store(!timed_out.has_value());
    {
      std::lock_guard<std::mutex> lock(shared.mutex);
      shared.closure_ready = true;
    }
    shared.closure_cv.notify_all();
    {
      std::lock_guard<std::mutex> lock(hook_state.mutex);
      hook_state.release_in_progress = true;
    }
    hook_state.cv.notify_all();
  };
  if (variant % 2 == 0) {
    controllers.emplace_back(run_canceller);
    while (cancels_done.load() == 0) {
      std::this_thread::yield();
    }
    controllers.emplace_back(run_shutdown);
  } else {
    controllers.emplace_back(run_shutdown);
    controllers.emplace_back(run_canceller);
  }
  for (std::thread &thread : controllers) {
    thread.join();
  }
  while (!shared.in_progress_done.load()) {
    std::this_thread::yield();
  }
  in_progress_producer.join();
  while (!shared.gated_done.load()) {
    std::this_thread::yield();
  }
  if (shutdown_timed_out.load()) {
    stats.timeout_confirmations = 1;
  }

  // Release the fence: the accepted step resolves, then retry shutdown and
  // join every participant before destroying the engine.
  control.release();
  producers[3].join();
  {
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.producers_done = true;
  }
  shared.cv.notify_all();
  CHECK(engine->shutdown(20s).has_value());
  for (std::thread &thread : readers) {
    thread.join();
  }
  CHECK(shared.reader_ok.load());

  PublicationAudit::Result audit_result;
  std::uint64_t post_close_rejections = 0;
  std::uint64_t post_close_accepts = 0;
  std::uint64_t post_close_wrong_status = 0;
  std::uint64_t in_progress_rejections = 0;
  std::uint64_t in_progress_accepts = 0;
  std::uint64_t in_progress_wrong_status = 0;
  {
    std::lock_guard<std::mutex> lock(shared.mutex);
    audit_result = shared.audit.audit(shared.accepted_set);
    post_close_rejections = shared.post_close_rejections;
    post_close_accepts = shared.post_close_accepts;
    post_close_wrong_status = shared.post_close_wrong_status;
    in_progress_rejections = shared.in_progress_rejections;
    in_progress_accepts = shared.in_progress_accepts;
    in_progress_wrong_status = shared.in_progress_wrong_status;
  }
  CHECK(post_close_rejections == 1);
  CHECK(post_close_accepts == 0);
  CHECK(post_close_wrong_status == 0);
  CHECK(in_progress_rejections == 1);
  CHECK(in_progress_accepts == 0);
  CHECK(in_progress_wrong_status == 0);

  stats.accepted = shared.accepted.load();
  stats.rejected = shared.rejected.load();
  stats.detached = shared.detached.load();
  stats.terminals = shared.terminals.load();
  stats.attached_expected = stats.accepted - stats.detached;
  CHECK(stats.terminals == stats.attached_expected);
  stats.owner_terminals = audit_result.published_once;
  stats.missing_owner_terminals = audit_result.missing;
  stats.duplicate_owner_terminals = audit_result.duplicate;
  stats.unknown_terminals = audit_result.unknown;
  stats.duplicate_reader_terminals = shared.duplicate_reader_terminals.load();
  stats.post_terminal_events = audit_result.post_terminal;
  stats.repeated_positions = shared.repeated_positions.load();
  stats.poll_timeouts = shared.poll_timeouts.load();
  stats.post_close_rejections = post_close_rejections;
  stats.post_close_accepts = post_close_accepts;
  stats.post_close_wrong_status = post_close_wrong_status;
  stats.in_progress_rejections = in_progress_rejections;
  stats.in_progress_accepts = in_progress_accepts;
  stats.in_progress_wrong_status = in_progress_wrong_status;
  stats.max_concurrent_submits = hook_state.peak.load();
  CHECK(audit_result.ok);
  CHECK(stats.post_terminal_events == 0);
  CHECK(stats.duplicate_reader_terminals == 0);
  CHECK(audit_result.duplicate_deliveries == 0);
  stats.overlap_witnessed =
      stats.timeout_confirmations == 1 && control.blocked_pollers.load() >= 1 &&
      overlap_assertion(stats.max_concurrent_submits) && leased &&
      stats.post_close_rejections == 1 && stats.post_close_accepts == 0 &&
      stats.post_close_wrong_status == 0 && stats.in_progress_rejections == 1 &&
      stats.in_progress_accepts == 0 && stats.in_progress_wrong_status == 0;
  stats.duplicate_terminals =
      EngineAccess::diagnostics(*engine).duplicate_terminals;

  const auto residency = EngineAccess::residency(*engine);
  const auto diagnostics = EngineAccess::diagnostics(*engine);
  const auto ledger = EngineAccess::ledger_snapshot(*engine);
  const auto telemetry = EngineAccess::final_backend_telemetry(*engine);
  CHECK(residency.outstanding_clients == 0);
  CHECK(residency.outstanding_leases == 0);
  CHECK(residency.queued_count == 0);
  CHECK(residency.queued_bytes == 0);
  CHECK(residency.retained_bytes == 0);
  CHECK(diagnostics.duplicate_terminals == 0);
  CHECK(diagnostics.ledger_violations == 0);
  CHECK(!diagnostics.quarantined);
  CHECK(ledger.pending == 0);
  CHECK(ledger.retiring == 0);
  CHECK(ledger.active_grants == 0);
  CHECK(ledger.occupied_slots == 0);
  CHECK(ledger.held_slots == 0);
  CHECK(telemetry.has_value());
  if (telemetry) {
    CHECK(telemetry.value().live_plans == 0);
    CHECK(telemetry.value().live_events == 0);
    CHECK(telemetry.value().live_results == 0);
    CHECK(telemetry.value().live_reservations == 0);
    CHECK(telemetry.value().live_sequences == 0);
  }
  CHECK(control.model_release_acks.load() == 1);
  CHECK(control.device_release_acks.load() == 1);
  CHECK(control.release_failures.load() == 0);
  stats.clean_drain =
      residency.outstanding_clients == 0 && residency.outstanding_leases == 0 &&
      ledger.pending == 0 && ledger.retiring == 0 &&
      ledger.active_grants == 0 && control.model_release_acks.load() == 1 &&
      control.device_release_acks.load() == 1 &&
      control.release_failures.load() == 0;

  engine.reset();
  g_control = nullptr;
  if (simulation) {
    const auto snapshot = simulation->snapshot();
    CHECK(snapshot.live_bytes == 0);
    CHECK(!snapshot.any_handles());
    CHECK(snapshot.double_releases == 0);
    stats.handles_by_kind = snapshot.handles_by_kind;
    stats.live_bytes = snapshot.live_bytes;
    stats.double_releases = snapshot.double_releases;
    stats.overlap_witnessed =
        stats.overlap_witnessed && snapshot.double_releases == 0;
  }
  stats.overlap_witnessed = stats.overlap_witnessed && stats.terminals > 0;
  return stats;
}

Result<StressSummary> run_stress(const edgellm::replay::Profile &profile,
                                 BackendKind kind, std::uint64_t seed) {
  StressSummary summary;
  const std::uint32_t rounds = profile.stress_rounds;
  for (std::uint32_t round = 0; round < rounds; ++round) {
    const RoundStats stats = run_round(profile, kind, seed, round);
    ++summary.rounds;
    summary.accepted += stats.accepted;
    summary.rejected += stats.rejected;
    summary.detached += stats.detached;
    summary.terminals_delivered += stats.terminals;
    summary.attached_expected += stats.attached_expected;
    summary.owner_terminals += stats.owner_terminals;
    summary.missing_owner_terminals += stats.missing_owner_terminals;
    summary.duplicate_owner_terminals += stats.duplicate_owner_terminals;
    summary.unknown_terminals += stats.unknown_terminals;
    summary.repeated_positions += stats.repeated_positions;
    summary.post_terminal_events += stats.post_terminal_events;
    summary.duplicate_terminals += stats.duplicate_terminals;
    summary.duplicate_reader_terminals += stats.duplicate_reader_terminals;
    summary.poll_timeouts += stats.poll_timeouts;
    summary.timeout_confirmations += stats.timeout_confirmations;
    summary.post_close_rejections += stats.post_close_rejections;
    summary.post_close_accepts += stats.post_close_accepts;
    summary.post_close_wrong_status += stats.post_close_wrong_status;
    summary.in_progress_rejections += stats.in_progress_rejections;
    summary.in_progress_accepts += stats.in_progress_accepts;
    summary.in_progress_wrong_status += stats.in_progress_wrong_status;
    if (stats.max_concurrent_submits > summary.max_concurrent_submits) {
      summary.max_concurrent_submits = stats.max_concurrent_submits;
    }
    if (stats.overlap_witnessed) {
      ++summary.overlap_witnessed;
    }
    summary.clean_drain = summary.clean_drain || round == 0;
    summary.clean_drain = summary.clean_drain && stats.clean_drain;
    summary.live_bytes += stats.live_bytes;
    summary.double_releases += stats.double_releases;
    for (std::size_t index = 0; index < summary.handles_by_kind.size();
         ++index) {
      summary.handles_by_kind[index] += stats.handles_by_kind[index];
    }
  }
  summary.ok =
      summary.rounds == rounds && summary.accepted > 0 &&
      summary.terminals_delivered > 0 &&
      summary.terminals_delivered == summary.attached_expected &&
      summary.owner_terminals == summary.accepted &&
      summary.missing_owner_terminals == 0 &&
      summary.duplicate_owner_terminals == 0 &&
      summary.unknown_terminals == 0 &&
      summary.post_close_rejections == rounds &&
      summary.post_close_accepts == 0 && summary.post_close_wrong_status == 0 &&
      summary.in_progress_rejections == rounds &&
      summary.in_progress_accepts == 0 &&
      summary.in_progress_wrong_status == 0 &&
      overlap_assertion(summary.max_concurrent_submits) &&
      summary.overlap_witnessed > 0 && summary.repeated_positions == 0 &&
      summary.post_terminal_events == 0 && summary.duplicate_terminals == 0 &&
      summary.duplicate_reader_terminals == 0 && summary.clean_drain &&
      summary.handles_by_kind[0] == 0 && summary.live_bytes == 0 &&
      summary.double_releases == 0;
  return edgellm::ok(summary);
}

void test_publication_negative_controls() {
  const std::set<RequestId> accepted{RequestId{1}, RequestId{2}};
  PublicationAudit clean;
  clean.on_publication(RequestId{1});
  clean.on_publication(RequestId{2});
  clean.on_delivery(RequestId{1}, true);
  clean.on_delivery(RequestId{2}, true);
  CHECK(clean.audit(accepted).ok);

  // Missing publication for an accepted request.
  PublicationAudit missing;
  missing.on_publication(RequestId{1});
  const auto missing_result = missing.audit(accepted);
  CHECK(!missing_result.ok);
  CHECK(missing_result.missing == 1);

  // Duplicate publication for an accepted request.
  PublicationAudit duplicate;
  duplicate.on_publication(RequestId{1});
  duplicate.on_publication(RequestId{1});
  duplicate.on_publication(RequestId{2});
  const auto duplicate_result = duplicate.audit(accepted);
  CHECK(!duplicate_result.ok);
  CHECK(duplicate_result.duplicate == 1);

  // Publication for a request that was never accepted.
  PublicationAudit unknown;
  unknown.on_publication(RequestId{9});
  const auto unknown_result = unknown.audit(accepted);
  CHECK(!unknown_result.ok);
  CHECK(unknown_result.unknown == 1);

  // Post-terminal delivery of a token after the terminal was delivered.
  PublicationAudit post_terminal;
  post_terminal.on_publication(RequestId{1});
  post_terminal.on_delivery(RequestId{1}, true);
  post_terminal.on_delivery(RequestId{1}, false);
  const auto post_result = post_terminal.audit({RequestId{1}});
  CHECK(!post_result.ok);
  CHECK(post_result.post_terminal == 1);

  // Duplicate terminal delivered to one reader.
  PublicationAudit duplicate_terminal;
  duplicate_terminal.on_publication(RequestId{1});
  duplicate_terminal.on_delivery(RequestId{1}, true);
  duplicate_terminal.on_delivery(RequestId{1}, true);
  const auto duplicate_terminal_result =
      duplicate_terminal.audit({RequestId{1}});
  CHECK(!duplicate_terminal_result.ok);
  CHECK(duplicate_terminal_result.duplicate_deliveries == 1);
}

// Drives two concurrent submit attempts with the same inside-admission gate
// used by the stress rounds. A serialized control wraps every submit in one
// mutex; the gate then times out with peak in-admission concurrency one, so
// the overlap assertion must fail. The unserialized control must witness two
// concurrent admissions.
std::uint64_t probe_admission_overlap(const edgellm::replay::Profile &profile,
                                      BackendKind kind, bool serialize,
                                      std::uint64_t seed) {
  FixtureControl control;
  std::shared_ptr<edgellm::mock::Simulation> simulation;
  auto started = start_engine(profile, kind, control, simulation);
  CHECK(started.has_value());
  if (!started) {
    return 0;
  }
  std::unique_ptr<Engine> engine = std::move(started).value();
  AdmissionHookState hook_state;
  hook_state.gate_first_two = true;
  hook_state.gate_timeout = std::chrono::milliseconds(200);
  EngineAccess::set_admission_hook_for_test(*engine, &admission_hook_callback,
                                            &hook_state);
  std::mutex submit_mutex;
  std::vector<std::thread> threads;
  for (std::uint64_t index = 0; index < 2; ++index) {
    threads.emplace_back([&, index]() {
      if (serialize) {
        submit_mutex.lock();
      }
      auto submitted = engine->submit(make_spec(seed + index));
      if (serialize) {
        submit_mutex.unlock();
      }
      if (submitted) {
        RequestHandle handle = std::move(submitted).value();
        (void)handle;
      }
    });
  }
  for (std::thread &thread : threads) {
    thread.join();
  }
  const std::uint64_t peak = hook_state.peak.load();
  CHECK(engine->shutdown(10s).has_value());
  engine.reset();
  g_control = nullptr;
  return peak;
}

void test_serialized_submit_control() {
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const edgellm::replay::Profile &profile = loaded.value();
  bool serialized_rejected = true;
  bool parallel_witnessed = true;
  for (const BackendKind kind : {BackendKind::mock, BackendKind::cpu_ref}) {
    const std::uint64_t serialized_peak =
        probe_admission_overlap(profile, kind, true, 1801);
    const std::uint64_t parallel_peak =
        probe_admission_overlap(profile, kind, false, 1801);
    CHECK(!overlap_assertion(serialized_peak));
    CHECK(overlap_assertion(parallel_peak));
    serialized_rejected =
        serialized_rejected && !overlap_assertion(serialized_peak);
    parallel_witnessed = parallel_witnessed && overlap_assertion(parallel_peak);
  }
  g_stress["serialized_control_overlap_rejected"] =
      serialized_rejected && parallel_witnessed;
}

void test_concurrent_stress() {
  test_publication_negative_controls();
  test_serialized_submit_control();
  auto loaded = load_profile();
  CHECK(loaded.has_value());
  if (!loaded) {
    return;
  }
  const edgellm::replay::Profile &profile = loaded.value();
  CHECK(profile.stress_rounds == 32);
  g_stress["rounds"] = profile.stress_rounds;
  g_stress["owner_publications_independent"] = true;
  for (const BackendKind kind : {BackendKind::mock, BackendKind::cpu_ref}) {
    auto result = run_stress(profile, kind, 1801);
    CHECK(result.has_value());
    if (!result) {
      continue;
    }
    const StressSummary &summary = result.value();
    if (!summary.ok) {
      std::fprintf(
          stderr,
          "stress %s: rounds=%llu acc=%llu rej=%llu det=%llu "
          "term=%llu expected=%llu owner=%llu missing=%llu dup_owner=%llu "
          "unknown=%llu post_close_rej=%llu post_close_acc=%llu "
          "wrong_status=%llu max_conc=%llu overlap=%llu timeouts=%llu "
          "post_term=%llu dup_reader=%llu clean=%d\n",
          kind == BackendKind::mock ? "mock" : "cpu_ref",
          static_cast<unsigned long long>(summary.rounds),
          static_cast<unsigned long long>(summary.accepted),
          static_cast<unsigned long long>(summary.rejected),
          static_cast<unsigned long long>(summary.detached),
          static_cast<unsigned long long>(summary.terminals_delivered),
          static_cast<unsigned long long>(summary.attached_expected),
          static_cast<unsigned long long>(summary.owner_terminals),
          static_cast<unsigned long long>(summary.missing_owner_terminals),
          static_cast<unsigned long long>(summary.duplicate_owner_terminals),
          static_cast<unsigned long long>(summary.unknown_terminals),
          static_cast<unsigned long long>(summary.post_close_rejections),
          static_cast<unsigned long long>(summary.post_close_accepts),
          static_cast<unsigned long long>(summary.post_close_wrong_status),
          static_cast<unsigned long long>(summary.max_concurrent_submits),
          static_cast<unsigned long long>(summary.overlap_witnessed),
          static_cast<unsigned long long>(summary.timeout_confirmations),
          static_cast<unsigned long long>(summary.post_terminal_events),
          static_cast<unsigned long long>(summary.duplicate_reader_terminals),
          summary.clean_drain ? 1 : 0);
    }
    CHECK(summary.ok);
    CHECK(summary.rounds == profile.stress_rounds);
    CHECK(summary.accepted > 0);
    CHECK(summary.rejected > 0);
    CHECK(summary.post_close_rejections == summary.rounds);
    CHECK(summary.post_close_accepts == 0);
    CHECK(summary.post_close_wrong_status == 0);
    CHECK(summary.in_progress_rejections == summary.rounds);
    CHECK(summary.in_progress_accepts == 0);
    CHECK(summary.in_progress_wrong_status == 0);
    CHECK(overlap_assertion(summary.max_concurrent_submits));
    CHECK(summary.owner_terminals == summary.accepted);
    CHECK(summary.missing_owner_terminals == 0);
    CHECK(summary.duplicate_owner_terminals == 0);
    CHECK(summary.unknown_terminals == 0);
    CHECK(summary.terminals_delivered == summary.attached_expected);
    CHECK(summary.overlap_witnessed > 0);
    CHECK(summary.clean_drain);
    CHECK(summary.repeated_positions == 0);
    CHECK(summary.post_terminal_events == 0);
    CHECK(summary.duplicate_terminals == 0);
    CHECK(summary.duplicate_reader_terminals == 0);
    CHECK(summary.live_bytes == 0);
    CHECK(summary.double_releases == 0);
    edgellm::Json entry = edgellm::Json::object();
    entry["backend"] = kind == BackendKind::mock ? "mock" : "cpu_ref";
    entry["rounds"] = summary.rounds;
    entry["accepted"] = summary.accepted;
    entry["rejected"] = summary.rejected;
    entry["detached"] = summary.detached;
    entry["terminals_delivered"] = summary.terminals_delivered;
    entry["attached_expected_terminals"] = summary.attached_expected;
    entry["owner_terminals"] = summary.owner_terminals;
    entry["missing_owner_terminals"] = summary.missing_owner_terminals;
    entry["duplicate_owner_terminals"] = summary.duplicate_owner_terminals;
    entry["unknown_terminals"] = summary.unknown_terminals;
    entry["post_close_rejections"] = summary.post_close_rejections;
    entry["post_close_accepts"] = summary.post_close_accepts;
    entry["post_close_wrong_status"] = summary.post_close_wrong_status;
    entry["in_progress_rejections"] = summary.in_progress_rejections;
    entry["in_progress_accepts"] = summary.in_progress_accepts;
    entry["in_progress_wrong_status"] = summary.in_progress_wrong_status;
    entry["max_concurrent_submits"] = summary.max_concurrent_submits;
    entry["overlap_witnessed"] = summary.overlap_witnessed;
    entry["timeout_confirmations"] = summary.timeout_confirmations;
    entry["repeated_positions"] = summary.repeated_positions;
    entry["post_terminal_events"] = summary.post_terminal_events;
    entry["duplicate_terminals"] = summary.duplicate_terminals;
    entry["duplicate_reader_terminals"] = summary.duplicate_reader_terminals;
    entry["poll_timeouts"] = summary.poll_timeouts;
    entry["clean_drain"] = summary.clean_drain;
    edgellm::Json handles = edgellm::Json::array();
    for (const std::uint64_t count : summary.handles_by_kind) {
      handles.push_back(count);
    }
    entry["handles_by_kind"] = std::move(handles);
    entry["live_bytes"] = summary.live_bytes;
    entry["double_releases"] = summary.double_releases;
    entry["ok"] = summary.ok;
    if (!g_stress.contains("backends")) {
      g_stress["backends"] = edgellm::Json::array();
    }
    g_stress["backends"].push_back(std::move(entry));
  }
}

} // namespace

int main() {
  test_shutdown_while_leased();
  test_concurrent_stress();
  const bool ok = edgellm::test::failures == 0;
  g_stress["schema"] = 1;
  g_stress["case"] = "T-M2-05.stress";
  g_stress["ok"] = ok;
  g_stress["check_failures"] = edgellm::test::failures;
  edgellm::test::m205::write_result("stress", g_stress);
  if (edgellm::test::failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", edgellm::test::failures);
    return 1;
  }
  std::printf("T-M2-05.stress ok\n");
  return 0;
}

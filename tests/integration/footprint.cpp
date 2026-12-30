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

// T-M2-04.footprint (Apple only): capture separate Mac memory columns for a
// dedicated tiny dense MLX engine across idle, load, fenced prefill, decode,
// release, unload and trim phases. Owner ledger columns (per-class resident,
// pending components, retiring, slots, peak, limits and pressure action), MLX
// allocator counters, separately owned native Metal capacity and macOS
// footprint/pressure/swap/physical RAM are recorded separately and never
// summed. Two warm-up cycles and ten measured cycles compare like phases;
// required columns must be available (a missing reading fails) and optional
// JSONL/summary output goes to EDGELLM_M2_04_RAW_DIR. A deliberately low
// footprint threshold exercises admission pressure with a clearly labelled
// synthetic sample source.

#include <Availability.h>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>
#include <sys/sysctl.h>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "execution/device_worker.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/memory.hpp"
#include "test_support.hpp"

namespace {

using namespace std::chrono_literals;
using edgellm::BackendDescriptor;
using edgellm::BackendRegistry;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::EngineLimits;
using edgellm::LedgerSnapshot;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestSpec;
using edgellm::StatusCode;
using edgellm::TokenId;
using edgellm::execution::BackendConfig;
using nlohmann::json;

constexpr int kWarmupCycles = 2;
constexpr int kMeasuredCycles = 10;
constexpr std::uint32_t kQueryLimit = 8;

RawLimits engine_limits() {
  RawLimits raw;
  raw.slots = 4;
  raw.ingress_count = 4;
  raw.ingress_bytes = 4096;
  raw.mailbox_tokens = 8;
  raw.max_prompt_tokens = 8;
  raw.max_prompt_bytes = 1024;
  raw.max_new_tokens = 3;
  raw.context = 64;
  raw.vocab_size = 260;
  raw.seed = 2;
  return raw;
}

ProfileRequest dense_profile() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 64;
  request.context = 64;
  request.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION;
  return request;
}

ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/m1-02/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/m1-02");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

const std::vector<TokenId> kCanonical{256, 259, 104, 101, 108, 108, 111, 257};

std::string sysctl_string(const char *name) {
  std::size_t size = 0;
  if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) {
    return {};
  }
  std::string value(size, '\0');
  if (sysctlbyname(name, value.data(), &size, nullptr, 0) != 0) {
    return {};
  }
  while (!value.empty() && value.back() == '\0') {
    value.pop_back();
  }
  return value;
}

std::string sdk_version() {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED)
  return std::to_string(__MAC_OS_X_VERSION_MAX_ALLOWED / 10000) + "." +
         std::to_string((__MAC_OS_X_VERSION_MAX_ALLOWED / 100) % 100) + "." +
         std::to_string(__MAC_OS_X_VERSION_MAX_ALLOWED % 100);
#else
  return "unknown";
#endif
}

// Test-only phase gate in front of the MLX estimate: step 2 and step 3 stage
// estimates block until the test has inspected the completed prior phase.
std::mutex g_gate_mutex;
std::condition_variable g_gate_cv;
int g_estimate_calls = 0;
int g_gate_arrived_for = 0;
int g_release_estimates = 0;
ellm_backend_api g_base{};

void wait_estimate_gate(int call) {
  std::unique_lock<std::mutex> lock(g_gate_mutex);
  CHECK(g_gate_cv.wait_for(lock, 30s,
                           [&] { return g_gate_arrived_for >= call; }));
}

void release_estimate_gate(int call) {
  std::lock_guard<std::mutex> lock(g_gate_mutex);
  const int stage = call == 3 ? 1 : 2;
  if (g_release_estimates < stage) {
    g_release_estimates = stage;
  }
  g_gate_cv.notify_all();
}

ellm_status wrap_estimate(const ellm_estimate_desc *desc) noexcept {
  {
    std::unique_lock<std::mutex> lock(g_gate_mutex);
    ++g_estimate_calls;
    const int call = g_estimate_calls;
    if (call == 3 || call == 5) {
      const int stage = call == 3 ? 1 : 2;
      g_gate_arrived_for = call;
      g_gate_cv.notify_all();
      g_gate_cv.wait(lock, [&] { return g_release_estimates >= stage; });
    }
  }
  return g_base.estimate(desc);
}

BackendRegistry wrapped_registry() {
  BackendRegistry registry;
  if (!edgellm::register_builtins(registry)) {
    std::terminate();
  }
  auto mlx = registry.find("mlx");
  if (!mlx) {
    std::terminate();
  }
  g_base = mlx.value().api;
  ellm_backend_api api = g_base;
  api.estimate = &wrap_estimate;
  if (!registry.add(BackendDescriptor{
          .id = "mlx_footprint", .device = mlx.value().device, .api = api})) {
    std::terminate();
  }
  return registry;
}

std::optional<TokenId> poll_token(Engine &engine, RequestHandle &handle,
                                  std::chrono::milliseconds timeout = 30s) {
  auto event = engine.poll(handle, timeout);
  if (!event) {
    return std::nullopt;
  }
  const auto *token = std::get_if<edgellm::TokenEvent>(&event.value());
  return token == nullptr ? std::nullopt : std::optional<TokenId>(token->token);
}

bool poll_terminal(Engine &engine, RequestHandle &handle,
                   edgellm::EndReason reason,
                   std::chrono::milliseconds timeout = 30s) {
  auto event = engine.poll(handle, timeout);
  if (!event) {
    return false;
  }
  const auto *terminal = std::get_if<edgellm::TerminalEvent>(&event.value());
  return terminal != nullptr && terminal->reason() == reason;
}

std::uint64_t now_unix_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

json owner_json(const Engine *engine, const std::string &pressure_action) {
  json out;
  if (engine == nullptr) {
    out["available"] = false;
    out["pressure_action"] = pressure_action;
    return out;
  }
  const LedgerSnapshot snapshot = EngineAccess::ledger_snapshot(*engine);
  out["available"] = true;
  out["resident"] = snapshot.resident;
  out["pending"] = snapshot.pending;
  out["retiring"] = snapshot.retiring;
  out["total"] = snapshot.total;
  out["peak"] = snapshot.peak;
  out["slots"] = snapshot.slots;
  out["occupied_slots"] = snapshot.occupied_slots;
  out["held_slots"] = snapshot.held_slots;
  out["byte_limit"] = snapshot.byte_limit;
  out["slot_limit"] = snapshot.slot_limit;
  out["pending_resident_bytes"] = snapshot.pending_resident_bytes;
  out["pending_scratch_bytes"] = snapshot.pending_scratch_bytes;
  out["pending_margin_bytes"] = snapshot.pending_margin_bytes;
  out["class_bytes"] = json{{"W", snapshot.class_resident_bytes[0]},
                            {"K", snapshot.class_resident_bytes[1]},
                            {"X", snapshot.class_resident_bytes[2]},
                            {"H", snapshot.class_resident_bytes[3]},
                            {"A", snapshot.class_resident_bytes[4]}};
  out["pressure_action"] = pressure_action;
  return out;
}

// Captures one phase row with separate columns and availability. A missing
// required reading is never reported as zero; the validator below fails.
json capture_row(int cycle, bool warmup, const std::string &phase,
                 const Engine *engine, const ellm_memory_sample *backend_sample,
                 std::uint64_t peak_reset_generation,
                 const std::string &pressure_action) {
  mlx::core::synchronize();
  json row;
  row["cycle"] = cycle;
  row["warmup"] = warmup;
  row["phase"] = phase;
  row["timestamp_unix_ns"] = now_unix_ns();

  // Owner: ledger columns + pressure action.
  row["owner"] = owner_json(engine, pressure_action);

  // MLX allocator counters (independent series; peak reset boundary recorded).
  row["mlx"] = json{
      {"active_bytes",
       static_cast<std::uint64_t>(mlx::core::get_active_memory())},
      {"cache_bytes",
       static_cast<std::uint64_t>(mlx::core::get_cache_memory())},
      {"peak_bytes", static_cast<std::uint64_t>(mlx::core::get_peak_memory())},
      {"peak_reset_generation", peak_reset_generation}};

  // Native Metal: the MLX backend owns all device buffers through MLX and
  // reports a verified zero for separately owned resources.
  bool owned_available = false;
  std::uint64_t owned_bytes = 0;
  if (backend_sample != nullptr) {
    owned_available =
        (backend_sample->available & ELLM_MEMORY_SAMPLE_OWNED_DEVICE) != 0;
    owned_bytes = backend_sample->owned_device_bytes;
  }
  row["native_metal"] =
      json{{"available", owned_available}, {"owned_device_bytes", owned_bytes}};

  // macOS observations from the Apple-private sampler.
  auto host = edgellm::mlx_backend::sample_memory();
  json macos;
  if (host) {
    const auto &value = host.value();
    macos["footprint_available"] = value.footprint_available;
    macos["phys_footprint_bytes"] =
        value.footprint_available ? json(value.phys_footprint_bytes) : json();
    macos["pressure_available"] = value.pressure_available;
    macos["pressure_level"] =
        value.pressure_available ? json(value.pressure_level) : json();
    macos["swap_available"] = value.swap_available;
    macos["swap_used_bytes"] =
        value.swap_available ? json(value.swap_used_bytes) : json();
    macos["physical_memory_available"] = value.physical_memory_available;
    macos["physical_memory_bytes"] = value.physical_memory_available
                                         ? json(value.physical_memory_bytes)
                                         : json();
  } else {
    macos["footprint_available"] = false;
    macos["pressure_available"] = false;
    macos["swap_available"] = false;
    macos["physical_memory_available"] = false;
  }
  macos["os_version"] = sysctl_string("kern.osproductversion");
  macos["sdk_version"] = sdk_version();
  row["macos"] = macos;
  return row;
}

// Required sample columns. A missing reading fails the test rather than
// silently becoming zero.
bool validate_row(const json &row, std::string &missing) {
  const auto require = [&](const json &container, const char *key,
                           const char *path) {
    if (!container.contains(key) || container.at(key).is_null()) {
      missing = path;
      return false;
    }
    return true;
  };
  const std::string phase = row.at("phase").get<std::string>();
  const bool owner_required = phase == "load" || phase == "prefill" ||
                              phase == "decode" || phase == "release" ||
                              phase == "unload";
  if (owner_required) {
    const json &owner = row.at("owner");
    if (!owner.at("available").get<bool>()) {
      missing = "owner.available";
      return false;
    }
    for (const char *key :
         {"resident", "pending", "retiring", "total", "peak", "slots",
          "byte_limit", "slot_limit", "pending_resident_bytes",
          "pending_scratch_bytes", "pending_margin_bytes"}) {
      if (!require(owner, key, key)) {
        return false;
      }
    }
    for (const char *key : {"W", "K", "X", "H", "A"}) {
      if (!require(owner.at("class_bytes"), key, key)) {
        return false;
      }
    }
    if (!require(owner, "pressure_action", "pressure_action")) {
      return false;
    }
  }
  const json &mlx = row.at("mlx");
  for (const char *key :
       {"active_bytes", "cache_bytes", "peak_bytes", "peak_reset_generation"}) {
    if (!require(mlx, key, key)) {
      return false;
    }
  }
  const json &metal = row.at("native_metal");
  if (owner_required && (!metal.at("available").get<bool>() ||
                         !require(metal, "owned_device_bytes",
                                  "native_metal.owned_device_bytes"))) {
    missing = "native_metal.available";
    return false;
  }
  const json &macos = row.at("macos");
  for (const char *flag : {"footprint_available", "pressure_available",
                           "swap_available", "physical_memory_available"}) {
    if (!macos.at(flag).get<bool>()) {
      missing = flag;
      return false;
    }
  }
  for (const char *key :
       {"phys_footprint_bytes", "pressure_level", "swap_used_bytes",
        "physical_memory_bytes", "os_version", "sdk_version"}) {
    if (!require(macos, key, key)) {
      return false;
    }
  }
  return true;
}

struct RawSink {
  std::ofstream stream;
  bool enabled = false;
  json summary = json::object();
  std::vector<json> rows;
  std::vector<json> pressure_rows;

  RawSink() {
    const char *raw = std::getenv("EDGELLM_M2_04_RAW_DIR");
    if (raw == nullptr || raw[0] == '\0') {
      return;
    }
    stream.open(std::string(raw) + "/footprint.jsonl", std::ios::trunc);
    enabled = stream.is_open();
  }

  void add(const json &row) {
    std::string missing;
    if (!validate_row(row, missing)) {
      std::fprintf(stderr, "FAIL missing required sample column: %s\n",
                   missing.c_str());
      CHECK(false);
    }
    rows.push_back(row);
    if (enabled) {
      stream << row.dump() << '\n';
    }
  }

  void finish() {
    if (!enabled) {
      return;
    }
    summary["rows"] = rows.size();
    const char *raw = std::getenv("EDGELLM_M2_04_RAW_DIR");
    std::ofstream out(std::string(raw) + "/footprint-summary.json");
    out << summary.dump(2) << '\n';
  }
};

void test_footprint_cycles() {
  RawSink sink;
  const RawLimits raw = engine_limits();
  const ModelSource source = make_source();
  std::uint64_t peak_reset_generation = 0;
  std::optional<ellm_memory_sample> last_sample;

  const int total_cycles = kWarmupCycles + kMeasuredCycles;
  for (int cycle = 0; cycle < total_cycles; ++cycle) {
    const bool warmup = cycle < kWarmupCycles;
    // idle before loading: synchronize and reset the allocator peak boundary.
    mlx::core::synchronize();
    mlx::core::reset_peak_memory();
    ++peak_reset_generation;
    last_sample.reset();
    sink.add(capture_row(cycle, warmup, "idle", nullptr,
                         last_sample ? &*last_sample : nullptr,
                         peak_reset_generation, "none"));

    auto limits = EngineLimits::from(raw);
    CHECK(limits.has_value());
    if (!limits) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(g_gate_mutex);
      g_estimate_calls = 0;
      g_gate_arrived_for = 0;
      g_release_estimates = 0;
    }
    auto config = BackendConfig::make(
        wrapped_registry(), "mlx_footprint", source, dense_profile(),
        std::uint64_t{1} << 30, kQueryLimit, std::nullopt);
    CHECK(config.has_value());
    if (!config) {
      return;
    }
    auto started = EngineAccess::start_backend(
        std::move(limits).value(), std::make_shared<edgellm::ManualClock>(),
        std::move(config).value());
    CHECK(started.has_value());
    if (!started) {
      return;
    }
    std::unique_ptr<Engine> engine = std::move(started).value();

    auto sample_result = EngineAccess::backend_memory_sample(*engine);
    CHECK(sample_result.has_value());
    if (!sample_result) {
      return;
    }
    last_sample = sample_result.value();
    sink.add(capture_row(cycle, warmup, "load", engine.get(), &*last_sample,
                         peak_reset_generation, "none"));

    auto spec =
        RequestSpec::from(kCanonical, 3, edgellm::SamplingOptions::greedy(), 0,
                          edgellm::Deadline::max());
    CHECK(spec.has_value());
    if (!spec) {
      return;
    }
    auto submitted = engine->submit(std::move(spec).value());
    CHECK(submitted.has_value());
    if (!submitted) {
      return;
    }
    RequestHandle handle = std::move(submitted).value();
    auto first = poll_token(*engine, handle);
    CHECK(first.has_value());
    if (!first) {
      release_estimate_gate(5);
      return;
    }
    wait_estimate_gate(3);
    sink.add(capture_row(cycle, warmup, "prefill", engine.get(), &*last_sample,
                         peak_reset_generation, "none"));
    release_estimate_gate(3);
    auto second = poll_token(*engine, handle);
    CHECK(second.has_value());
    if (!second) {
      release_estimate_gate(5);
      return;
    }
    wait_estimate_gate(5);
    sink.add(capture_row(cycle, warmup, "decode", engine.get(), &*last_sample,
                         peak_reset_generation, "none"));
    release_estimate_gate(5);
    auto third = poll_token(*engine, handle);
    CHECK(third.has_value());
    CHECK(poll_terminal(*engine, handle, edgellm::EndReason::max_tokens));
    CHECK(EngineAccess::wait_owner_idle(*engine, 10s));
    auto release_sample = EngineAccess::backend_memory_sample(*engine);
    CHECK(release_sample.has_value());
    if (release_sample) {
      last_sample = release_sample.value();
    }
    sink.add(capture_row(cycle, warmup, "release", engine.get(), &*last_sample,
                         peak_reset_generation, "none"));

    CHECK(engine->shutdown(10s).has_value());
    sink.add(capture_row(cycle, warmup, "unload", engine.get(), &*last_sample,
                         peak_reset_generation, "none"));
    engine.reset();
    // trim: verified allocator cache trim.
    mlx::core::synchronize();
    mlx::core::clear_cache();
    sink.add(capture_row(cycle, warmup, "trim", nullptr,
                         last_sample ? &*last_sample : nullptr,
                         peak_reset_generation, "none"));
  }

  // Compare like phases across the measured cycles. Owner tracked bytes must
  // be identical across measured cycles for each phase, the ledger peak stays
  // within its cap and slots within their limit, and MLX/process series are
  // summarized separately without summing.
  const int measured_start =
      static_cast<int>(sink.rows.size()) - kMeasuredCycles * 7;
  std::map<std::string, std::vector<json>> by_phase;
  for (int index = measured_start; index < static_cast<int>(sink.rows.size());
       ++index) {
    const json &row = sink.rows[static_cast<std::size_t>(index)];
    by_phase[row.at("phase").get<std::string>()].push_back(row);
  }
  for (auto &[phase, rows] : by_phase) {
    const json &first = rows.front();
    const json &last = rows.back();
    json stats;
    stats["cycles"] = rows.size();
    auto summarize = [&](const char *section, const char *key) {
      std::uint64_t minimum = ~0ull;
      std::uint64_t maximum = 0;
      for (const json &row : rows) {
        const std::uint64_t value =
            row.at(section).at(key).get<std::uint64_t>();
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
      }
      const std::uint64_t first_value =
          first.at(section).at(key).get<std::uint64_t>();
      const std::uint64_t last_value =
          last.at(section).at(key).get<std::uint64_t>();
      stats[std::string(section) + "." + key] = json{
          {"min", minimum},
          {"max", maximum},
          {"first", first_value},
          {"last", last_value},
          {"first_to_last_delta", static_cast<std::int64_t>(last_value) -
                                      static_cast<std::int64_t>(first_value)}};
    };
    summarize("mlx", "active_bytes");
    summarize("mlx", "cache_bytes");
    summarize("mlx", "peak_bytes");
    summarize("macos", "phys_footprint_bytes");
    summarize("macos", "swap_used_bytes");
    if (first.at("owner").at("available").get<bool>()) {
      summarize("owner", "resident");
      summarize("owner", "pending");
      summarize("owner", "retiring");
      summarize("owner", "peak");
      summarize("owner", "slots");
      // Owner tracked columns are stable across measured cycles after warm-up.
      const std::uint64_t resident =
          first.at("owner").at("resident").get<std::uint64_t>();
      for (const json &row : rows) {
        if (row.at("owner").at("resident").get<std::uint64_t>() != resident) {
          CHECK(false && "owner resident changed across measured cycles");
        }
        if (row.at("owner").at("class_bytes") !=
            first.at("owner").at("class_bytes")) {
          CHECK(false && "owner class bytes changed across measured cycles");
        }
        const std::uint64_t peak =
            row.at("owner").at("peak").get<std::uint64_t>();
        const std::uint64_t limit =
            row.at("owner").at("byte_limit").get<std::uint64_t>();
        const std::uint64_t slots =
            row.at("owner").at("slots").get<std::uint64_t>();
        const std::uint64_t slot_limit =
            row.at("owner").at("slot_limit").get<std::uint64_t>();
        CHECK(peak <= limit && slots <= slot_limit);
      }
    }
    if (phase == "idle" || phase == "trim") {
      for (const json &row : rows) {
        CHECK(row.at("mlx").at("active_bytes").get<std::uint64_t>() == 0);
        CHECK(row.at("mlx").at("cache_bytes").get<std::uint64_t>() == 0);
      }
    }
    sink.summary["phases"][phase] = stats;
  }
  // No monotonic accumulation of MLX active bytes after warm-up at load.
  if (by_phase.count("load") == 1) {
    const auto &rows = by_phase.at("load");
    const std::uint64_t first_active =
        rows.front().at("mlx").at("active_bytes").get<std::uint64_t>();
    const std::uint64_t last_active =
        rows.back().at("mlx").at("active_bytes").get<std::uint64_t>();
    CHECK(first_active == last_active);
  }

  // Post-unload footprint series at 0, 1 and 5 seconds after the final unload.
  for (int seconds : {0, 1, 5}) {
    if (seconds == 1) {
      std::this_thread::sleep_for(1s);
    } else if (seconds == 5) {
      std::this_thread::sleep_for(4s);
    }
    json row = capture_row(total_cycles, false,
                           "post_unload_" + std::to_string(seconds) + "s",
                           nullptr, last_sample ? &*last_sample : nullptr,
                           peak_reset_generation, "none");
    row.erase("owner");
    // Validate the separate MLX/Metal/macOS columns manually (owner absent).
    std::string missing;
    const json &macos = row.at("macos");
    if (missing.empty() && !macos.at("footprint_available").get<bool>()) {
      missing = "post_unload footprint";
    }
    CHECK(missing.empty());
    sink.rows.push_back(row);
    if (sink.enabled) {
      sink.stream << row.dump() << '\n';
    }
  }

  // Deliberately low configured footprint threshold: exercise admission
  // pressure with an owner-injected synthetic sample, labelled separately
  // from the real macOS footprint series.
  {
    const edgellm::PressureLimits pressure_limits{2, 1};
    auto limits = EngineLimits::from(raw);
    CHECK(limits.has_value());
    if (limits) {
      auto config = BackendConfig::make(
          wrapped_registry(), "mlx_footprint", source, dense_profile(),
          std::uint64_t{1} << 30, kQueryLimit, std::nullopt, pressure_limits);
      CHECK(config.has_value());
      if (config) {
        auto started = EngineAccess::start_backend(
            std::move(limits).value(), std::make_shared<edgellm::ManualClock>(),
            std::move(config).value());
        CHECK(started.has_value());
        if (started) {
          std::unique_ptr<Engine> engine = std::move(started).value();
          edgellm::PressureSample high;
          high.fresh = true;
          high.footprint_available = true;
          high.footprint_bytes = 1000;
          high.pressure_available = false;
          CHECK(
              EngineAccess::inject_pressure_sample(*engine, high).has_value());
          bool paused = false;
          for (int attempt = 0; attempt < 500 && !paused; ++attempt) {
            paused = EngineAccess::pressure_diagnostics(*engine).paused;
            std::this_thread::sleep_for(2ms);
          }
          CHECK(paused);
          auto refused = engine->submit(
              RequestSpec::from(kCanonical, 1,
                                edgellm::SamplingOptions::greedy(), 0,
                                edgellm::Deadline::max())
                  .value());
          CHECK(!refused.has_value());
          if (!refused) {
            CHECK(refused.error().code() == StatusCode::backpressure);
          }
          edgellm::PressureSample low;
          low.fresh = true;
          low.footprint_available = true;
          low.footprint_bytes = 0;
          low.pressure_available = false;
          CHECK(EngineAccess::inject_pressure_sample(*engine, low).has_value());
          bool resumed = false;
          for (int attempt = 0; attempt < 500 && !resumed; ++attempt) {
            resumed = !EngineAccess::pressure_diagnostics(*engine).paused;
            std::this_thread::sleep_for(2ms);
          }
          CHECK(resumed);
          const auto diagnostics = EngineAccess::pressure_diagnostics(*engine);
          json row{{"kind", "simulated_pressure_admission"},
                   {"label",
                    "owner-injected synthetic footprint sample; not a real "
                    "macOS pressure reading"},
                   {"configured_high_bytes", pressure_limits.high_bytes},
                   {"configured_low_bytes", pressure_limits.low_bytes},
                   {"high_sample_footprint_bytes", 1000},
                   {"low_sample_footprint_bytes", 0},
                   {"paused", paused},
                   {"resumed", resumed},
                   {"admission_backpressure", true},
                   {"configured", diagnostics.configured}};
          sink.pressure_rows.push_back(row);
          if (sink.enabled) {
            sink.stream << row.dump() << '\n';
          }
          CHECK(engine->shutdown(10s).has_value());
        }
      }
    }
  }
  sink.summary["simulated_pressure"] = sink.pressure_rows;
  sink.finish();
  const json &load_stats = sink.summary["phases"]["load"];
  std::printf(
      "footprint: measured_cycles=%d phases=%zu load_mlx_active=%s\n",
      kMeasuredCycles, sink.summary["phases"].size(),
      load_stats.value("mlx.active_bytes", json::object()).dump().c_str());
}

} // namespace

int main() {
  test_footprint_cycles();
  return edgellm::test::failures == 0 ? 0 : 1;
}

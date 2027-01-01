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

// T-M2-04.cycles: 100 fixed mock cycles execute load -> prefill -> replacement
// / decode -> cancel or finish -> drain -> unload on a fixed schedule that
// alternates success, prepare failure, proven rejection and a delayed fence.
// After every transition the independent backend live capacity and the ledger
// snapshot are compared: the peak stays within the cap and slot limit, the
// ledger returns to its exact idle baseline after every drain and to the host
// baseline after unload, and a fixed retained pool stays constant across
// repeated cycles until explicit reclaim. Optional JSONL observations are
// written under EDGELLM_M2_04_RAW_DIR; ordinary tests stay self-contained.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "execution/device_worker.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"
#include "state/ledger.hpp"
#include "test_support.hpp"

namespace {

using namespace std::chrono_literals;
using edgellm::BackendDescriptor;
using edgellm::BackendRegistry;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::EngineLimits;
using edgellm::Ledger;
using edgellm::LedgerSnapshot;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestSpec;
using edgellm::StatusCode;
using edgellm::TokenId;
using edgellm::execution::BackendConfig;

constexpr std::uint32_t kQueryLimit = 16;
constexpr std::uint64_t kApplicationBytes = std::uint64_t{1} << 20;
constexpr int kCycles = 100;
constexpr std::uint64_t kModelLoadBytes = 64;

RawLimits test_limits() {
  RawLimits raw;
  raw.slots = 4;
  raw.ingress_count = 4;
  raw.ingress_bytes = 4096;
  raw.mailbox_tokens = 8;
  raw.max_prompt_tokens = 8;
  raw.max_prompt_bytes = 64;
  raw.max_new_tokens = 3;
  raw.context = 32;
  raw.vocab_size = 260;
  raw.seed = 3;
  return raw;
}

ProfileRequest dense_request() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 16;
  request.context = 32;
  request.required_features = ELLM_FEATURE_DENSE;
  return request;
}

ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

// Independently computed static host baseline H.
std::uint64_t host_baseline(const RawLimits &raw, std::uint32_t query_limit) {
  const std::uint64_t ingress =
      static_cast<std::uint64_t>(raw.ingress_count) * raw.max_prompt_bytes;
  const std::uint64_t history =
      static_cast<std::uint64_t>(raw.slots) *
      (static_cast<std::uint64_t>(raw.max_prompt_tokens) + raw.max_new_tokens) *
      sizeof(TokenId);
  const std::uint64_t mailbox =
      static_cast<std::uint64_t>(raw.slots) *
      (static_cast<std::uint64_t>(raw.mailbox_tokens) *
           sizeof(edgellm::TokenEvent) +
       sizeof(edgellm::TerminalEvent));
  const std::uint64_t controls = static_cast<std::uint64_t>(raw.slots) * 256u;
  const std::uint64_t plan = static_cast<std::uint64_t>(query_limit) *
                                 (sizeof(TokenId) + sizeof(std::uint32_t)) +
                             256u;
  const std::uint64_t slots = static_cast<std::uint64_t>(raw.slots);
  const std::uint64_t ledger_rows = (slots + 4u) + 3u * (slots * 2u + 8u);
  // Report storage: per-device tracker (128 slots x 48-byte allowance +
  // 512 change records + 128 counters) plus the worker's simultaneous buffers
  // (3 x 256 change records, 256 parsed changes, 2 x 4096-byte paths, report).
  const std::uint64_t report = 128u * 48u + 512u * 88u + 128u +
                               3u * 256u * 88u + 256u * 80u + 2u * 4096u + 256u;
  const std::uint64_t tables = ledger_rows * 128u + report;
  return ingress + history + mailbox + controls + plan + tables;
}

// Mock dense KV root capacity for a committed prefix of `tokens` tokens.
std::uint64_t mock_kv_bytes(std::uint64_t tokens) {
  return 2ull * 2ull * 8ull * tokens * 2ull * sizeof(float);
}

enum class Outcome : int {
  success = 0,
  prepare_failure = 1,
  proven_rejection = 2,
  delayed_fence = 3,
};

Outcome g_outcome = Outcome::success;
std::atomic<int> g_delay_remaining{0};
ellm_backend_api g_base{};

// Deterministic phase gate: the second and third step estimates block the
// worker until the test has inspected the quiescent ledger after the previous
// step's commit and cleanup.
std::mutex g_gate_mutex;
std::condition_variable g_gate_cv;
int g_estimate_calls = 0;
int g_gate_arrived_for = 0;
int g_release_estimates = 0;
bool g_gate_enabled = false;

void wait_estimate_gate(int call) {
  std::unique_lock<std::mutex> lock(g_gate_mutex);
  CHECK(
      g_gate_cv.wait_for(lock, 5s, [&] { return g_gate_arrived_for >= call; }));
}

void release_estimate_gate(int call) {
  std::lock_guard<std::mutex> lock(g_gate_mutex);
  // Call 3 is the second step's stage estimate; call 5 the third step's.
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
    // Each step estimates twice (stage and advance recheck); calls 3 and 5
    // are the next step's stage estimate, after the prior step fully settled.
    if (g_gate_enabled && (call == 3 || call == 5)) {
      const int stage = call == 3 ? 1 : 2;
      g_gate_arrived_for = call;
      g_gate_cv.notify_all();
      g_gate_cv.wait(lock, [&] { return g_release_estimates >= stage; });
    }
  }
  return g_base.estimate(desc);
}

ellm_status wrap_prepare(const ellm_prepare_desc *desc) noexcept {
  if (g_outcome == Outcome::prepare_failure) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  return g_base.prepare(desc);
}

ellm_status wrap_submit(const ellm_submit_desc *desc) noexcept {
  if (g_outcome == Outcome::proven_rejection) {
    if (desc != nullptr &&
        desc->header.struct_size >=
            static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc))) {
      auto *tx = const_cast<ellm_tx_submit_desc *>(
          reinterpret_cast<const ellm_tx_submit_desc *>(desc));
      if (tx->outcome_out != nullptr) {
        *tx->outcome_out = ELLM_TX_NO_WORK;
      }
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  return g_base.submit(desc);
}

ellm_status wrap_poll(const ellm_poll_desc *desc) noexcept {
  if (g_outcome == Outcome::delayed_fence) {
    if (g_delay_remaining.fetch_sub(1) > 0 && desc != nullptr &&
        desc->completion_out != nullptr) {
      ellm_completion &completion = *desc->completion_out;
      completion.completion_state = ELLM_COMPLETION_PENDING;
      completion.operation_status = ELLM_STATUS_OK;
      completion.result = ELLM_HANDLE_INVALID;
      return ELLM_STATUS_OK;
    }
  }
  return g_base.poll(desc);
}

BackendRegistry wrapped_registry() {
  BackendRegistry registry;
  if (!edgellm::register_builtins(registry)) {
    std::terminate();
  }
  auto mock = registry.find("mock");
  if (!mock) {
    std::terminate();
  }
  g_base = mock.value().api;
  ellm_backend_api api = g_base;
  api.estimate = &wrap_estimate;
  api.prepare = &wrap_prepare;
  api.submit = &wrap_submit;
  api.poll = &wrap_poll;
  if (!registry.add(BackendDescriptor{
          .id = "mock_cycles", .device = mock.value().device, .api = api})) {
    std::terminate();
  }
  return registry;
}

edgellm::Result<RequestSpec> make_spec(std::uint32_t max_new) {
  return RequestSpec::from(std::vector<TokenId>{1, 2}, max_new,
                           edgellm::SamplingOptions::greedy(), 0,
                           edgellm::Deadline::max(), 0);
}

std::optional<TokenId> poll_token(Engine &engine, RequestHandle &handle,
                                  std::chrono::milliseconds timeout = 5s) {
  auto event = engine.poll(handle, timeout);
  if (!event) {
    return std::nullopt;
  }
  const auto *token = std::get_if<edgellm::TokenEvent>(&event.value());
  return token == nullptr ? std::nullopt : std::optional<TokenId>(token->token);
}

bool poll_terminal(Engine &engine, RequestHandle &handle,
                   edgellm::EndReason reason,
                   std::chrono::milliseconds timeout = 5s) {
  auto event = engine.poll(handle, timeout);
  if (!event) {
    return false;
  }
  const auto *terminal = std::get_if<edgellm::TerminalEvent>(&event.value());
  return terminal != nullptr && terminal->reason() == reason;
}

struct ObservationLog {
  std::ofstream stream;
  bool enabled = false;

  ObservationLog() {
    const char *raw = std::getenv("EDGELLM_M2_04_RAW_DIR");
    if (raw == nullptr || raw[0] == '\0') {
      return;
    }
    stream.open(std::string(raw) + "/cycles.jsonl", std::ios::app);
    enabled = stream.is_open();
  }

  void row(int cycle, const char *phase, std::uint64_t command_serial,
           const LedgerSnapshot &snapshot, const ellm_telemetry &telemetry) {
    if (!enabled) {
      return;
    }
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto stamp =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
    nlohmann::json row{
        {"cycle", cycle},
        {"phase", phase},
        {"command_serial", command_serial},
        {"timestamp_unix_ns", stamp},
        {"ledger",
         {{"resident", snapshot.resident},
          {"pending", snapshot.pending},
          {"retiring", snapshot.retiring},
          {"total", snapshot.total},
          {"peak", snapshot.peak},
          {"slots", snapshot.slots},
          {"occupied_slots", snapshot.occupied_slots},
          {"held_slots", snapshot.held_slots},
          {"byte_limit", snapshot.byte_limit},
          {"slot_limit", snapshot.slot_limit},
          {"pending_resident_bytes", snapshot.pending_resident_bytes},
          {"pending_scratch_bytes", snapshot.pending_scratch_bytes},
          {"pending_margin_bytes", snapshot.pending_margin_bytes},
          {"class_resident_bytes", snapshot.class_resident_bytes}}},
        {"backend",
         {{"resident_bytes", telemetry.resident_bytes},
          {"peak_bytes", telemetry.peak_bytes},
          {"live_models", telemetry.live_models},
          {"live_sequences", telemetry.live_sequences},
          {"live_plans", telemetry.live_plans}}},
    };
    stream << row.dump() << '\n';
  }

  void decision(int cycle, int from, int action, int to) {
    if (!enabled) {
      return;
    }
    nlohmann::json row{{"cycle", cycle},
                       {"phase", "owner_decision"},
                       {"from", from},
                       {"action", action},
                       {"to", to}};
    stream << row.dump() << '\n';
  }
};

struct CycleChecker {
  std::uint64_t host = 0;
  std::uint64_t cap = kApplicationBytes;
  std::uint64_t slot_limit = 0;
  std::uint64_t high_water_ledger_peak = 0;
  std::uint64_t high_water_backend_peak = 0;
  std::string first_mismatch;

  void mismatch(int cycle, const char *phase, const char *what) {
    if (first_mismatch.empty()) {
      first_mismatch =
          "cycle " + std::to_string(cycle) + " " + phase + ": " + what;
      std::fprintf(stderr, "FAIL first mismatch: %s\n", first_mismatch.c_str());
    }
    CHECK(false);
  }

  void check_bounds(int cycle, const char *phase,
                    const LedgerSnapshot &snapshot) {
    if (snapshot.peak > cap) {
      mismatch(cycle, phase, "ledger peak exceeds cap");
    }
    if (snapshot.held_slots > slot_limit || snapshot.slots > slot_limit) {
      mismatch(cycle, phase, "slot limit exceeded");
    }
    if (snapshot.peak > high_water_ledger_peak) {
      high_water_ledger_peak = snapshot.peak;
    }
  }

  // At an idle drain point the independent backend live capacity plus the
  // static host baseline must equal the ledger resident, the KV class must
  // match the committed prefix charge, and pending/retiring/slots are zero.
  void check_idle(int cycle, const char *phase, const LedgerSnapshot &snapshot,
                  const ellm_telemetry *telemetry,
                  std::uint64_t expected_kv_tokens) {
    check_bounds(cycle, phase, snapshot);
    const std::uint64_t expected_kv = mock_kv_bytes(expected_kv_tokens);
    if (telemetry != nullptr &&
        snapshot.resident != host + telemetry->resident_bytes) {
      mismatch(cycle, phase, "ledger resident != host + backend live");
    }
    if (snapshot.resident != host + kModelLoadBytes + expected_kv) {
      mismatch(cycle, phase, "ledger resident != independent expected");
    }
    if (snapshot.class_resident_bytes[1] != expected_kv) {
      mismatch(cycle, phase, "KV class bytes != committed prefix");
    }
    if (snapshot.class_resident_bytes[3] != host + kModelLoadBytes) {
      mismatch(cycle, phase, "host class bytes != static baseline");
    }
    const std::uint64_t expected_slots = expected_kv_tokens > 0 ? 1 : 0;
    if (snapshot.pending != 0 || snapshot.retiring != 0 ||
        snapshot.slots != expected_slots ||
        snapshot.occupied_slots != expected_slots || snapshot.held_slots != 0 ||
        snapshot.active_grants != 0) {
      mismatch(cycle, phase, "idle snapshot not balanced");
    }
    if (snapshot.pending_resident_bytes != 0 ||
        snapshot.pending_scratch_bytes != 0 ||
        snapshot.pending_margin_bytes != 0) {
      mismatch(cycle, phase, "idle pending components not zero");
    }
    if (telemetry != nullptr &&
        telemetry->peak_bytes > high_water_backend_peak) {
      high_water_backend_peak = telemetry->peak_bytes;
    }
  }
};

void test_engine_cycles() {
  const RawLimits raw = test_limits();
  const ModelSource source = make_source();
  const std::uint64_t host = host_baseline(raw, kQueryLimit);
  ObservationLog log;
  CycleChecker checker;
  checker.host = host;
  checker.slot_limit = raw.slots;

  const std::array<Outcome, 4> schedule{
      Outcome::success, Outcome::prepare_failure, Outcome::proven_rejection,
      Outcome::delayed_fence};
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    const Outcome outcome = schedule[static_cast<std::size_t>(cycle) % 4];
    const bool cancel_after_decode =
        outcome == Outcome::success ? (cycle % 5 == 0) : false;
    g_outcome = outcome;
    g_delay_remaining.store(outcome == Outcome::delayed_fence ? 3 : 0);
    {
      std::lock_guard<std::mutex> lock(g_gate_mutex);
      g_estimate_calls = 0;
      g_gate_arrived_for = 0;
      g_release_estimates = 0;
      g_gate_enabled =
          outcome == Outcome::success || outcome == Outcome::delayed_fence;
    }

    auto limits = EngineLimits::from(raw);
    CHECK(limits.has_value());
    if (!limits) {
      return;
    }
    auto config = BackendConfig::make(wrapped_registry(), "mock_cycles", source,
                                      dense_request(), kApplicationBytes,
                                      kQueryLimit, std::nullopt);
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
    EngineAccess::set_record_transitions(*engine, true);

    // load
    auto telemetry_result = EngineAccess::backend_telemetry(*engine);
    CHECK(telemetry_result.has_value());
    if (!telemetry_result) {
      return;
    }
    LedgerSnapshot snapshot = EngineAccess::ledger_snapshot(*engine);
    log.row(cycle, "load", 0, snapshot, telemetry_result.value());
    checker.check_idle(cycle, "load", snapshot, &telemetry_result.value(), 0);

    auto spec = make_spec(3);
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

    if (outcome == Outcome::prepare_failure ||
        outcome == Outcome::proven_rejection) {
      CHECK(poll_terminal(*engine, handle, edgellm::EndReason::failed));
      CHECK(EngineAccess::wait_owner_idle(*engine, 5s));
      telemetry_result = EngineAccess::backend_telemetry(*engine);
      CHECK(telemetry_result.has_value());
      if (!telemetry_result) {
        return;
      }
      snapshot = EngineAccess::ledger_snapshot(*engine);
      const char *phase = outcome == Outcome::prepare_failure
                              ? "prepare_failure"
                              : "proven_rejection";
      log.row(cycle, phase, 0, snapshot, telemetry_result.value());
      checker.check_idle(cycle, phase, snapshot, &telemetry_result.value(), 0);
    } else {
      // Step 1 result: gate the next estimate so the owner has finished
      // commit, retire and displaced close before the ledger is inspected.
      auto first = poll_token(*engine, handle);
      CHECK(first.has_value());
      if (!first) {
        release_estimate_gate(5);
        return;
      }
      wait_estimate_gate(3);
      snapshot = EngineAccess::ledger_snapshot(*engine);
      ellm_telemetry idle{};
      log.row(cycle, "prefill", 0, snapshot, idle);
      checker.check_idle(cycle, "prefill", snapshot, nullptr, 2);
      release_estimate_gate(3);

      auto second = poll_token(*engine, handle);
      CHECK(second.has_value());
      if (!second) {
        release_estimate_gate(5);
        return;
      }
      wait_estimate_gate(5);
      snapshot = EngineAccess::ledger_snapshot(*engine);
      log.row(cycle, "replacement_decode", 0, snapshot, idle);
      checker.check_idle(cycle, "replacement_decode", snapshot, nullptr, 3);

      if (cancel_after_decode) {
        engine->cancel(handle.id());
        release_estimate_gate(5);
        CHECK(poll_terminal(*engine, handle, edgellm::EndReason::cancelled));
      } else {
        release_estimate_gate(5);
        auto third = poll_token(*engine, handle);
        CHECK(third.has_value());
        CHECK(poll_terminal(*engine, handle, edgellm::EndReason::max_tokens));
      }
      CHECK(EngineAccess::wait_owner_idle(*engine, 5s));
      telemetry_result = EngineAccess::backend_telemetry(*engine);
      CHECK(telemetry_result.has_value());
      if (!telemetry_result) {
        return;
      }
      snapshot = EngineAccess::ledger_snapshot(*engine);
      log.row(cycle, "drain", 0, snapshot, telemetry_result.value());
      checker.check_idle(cycle, "drain", snapshot, &telemetry_result.value(),
                         0);
    }

    // Owner decisions recorded for this cycle.
    if (log.enabled) {
      for (const auto &record : EngineAccess::take_transitions(*engine)) {
        log.decision(cycle, static_cast<int>(record.from),
                     static_cast<int>(record.action),
                     static_cast<int>(record.to));
      }
    }

    // unload: verified shutdown reclaims the model weight charge; only the
    // static host baseline remains charged while the engine retains its pools.
    CHECK(engine->shutdown(5s).has_value());
    snapshot = EngineAccess::ledger_snapshot(*engine);
    ellm_telemetry idle{};
    log.row(cycle, "unload", 0, snapshot, idle);
    if (snapshot.resident != host) {
      checker.mismatch(cycle, "unload", "ledger resident != host baseline");
    }
    if (snapshot.pending != 0 || snapshot.retiring != 0 ||
        snapshot.slots != 0 || snapshot.class_resident_bytes[1] != 0) {
      checker.mismatch(cycle, "unload", "unload snapshot not balanced");
    }
    if (snapshot.peak > kApplicationBytes) {
      checker.mismatch(cycle, "unload", "ledger peak exceeds cap");
    }
    engine.reset();
  }
  CHECK(checker.first_mismatch.empty());
  std::printf(
      "memory_cycles: %d cycles, ledger_peak_high_water=%llu "
      "backend_peak_high_water=%llu first_mismatch=%s\n",
      kCycles, static_cast<unsigned long long>(checker.high_water_ledger_peak),
      static_cast<unsigned long long>(checker.high_water_backend_peak),
      checker.first_mismatch.empty() ? "none" : checker.first_mismatch.c_str());
}

// A fixed retained pool stays at constant live bytes, handles and record
// states across repeated grant cycles and returns to zero on explicit reclaim.
void test_retained_pool_cycles() {
  Ledger::Limits limits;
  limits.byte_limit = 4096;
  limits.slot_limit = 4;
  limits.max_grants = 8;
  limits.max_records = 8;
  auto created = Ledger::create(limits);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  auto reserved = ledger.try_reserve(edgellm::MemoryEstimate{512, 0, 0, 0});
  CHECK(reserved.has_value());
  if (!reserved) {
    return;
  }
  const edgellm::AllocationFact pool_fact{
      edgellm::AllocationId{1, 0, 1, 1},
      edgellm::AllocationClass::allocator_retained, 512};
  auto prepared =
      ledger.prepare(reserved.value(),
                     std::span<const edgellm::AllocationFact>(&pool_fact, 1));
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  edgellm::ChargeSet pool = prepared.value().publish();
  CHECK(ledger.snapshot().resident == 512);

  std::uint64_t max_live = 0;
  for (int cycle = 0; cycle < kCycles; ++cycle) {
    auto grant = ledger.try_reserve(edgellm::MemoryEstimate{64, 0, 0, 0});
    CHECK(grant.has_value());
    if (!grant) {
      return;
    }
    const edgellm::AllocationFact temp{
        edgellm::AllocationId{1, 1, static_cast<std::uint64_t>(cycle + 1), 1},
        edgellm::AllocationClass::execution, 64};
    auto temp_prepared = ledger.prepare(
        grant.value(), std::span<const edgellm::AllocationFact>(&temp, 1));
    CHECK(temp_prepared.has_value());
    if (!temp_prepared) {
      return;
    }
    edgellm::ChargeSet set = temp_prepared.value().publish();
    LedgerSnapshot snapshot = ledger.snapshot();
    CHECK(snapshot.resident == 576 && snapshot.pending == 0 &&
          snapshot.retiring == 0 && snapshot.slots == 0 &&
          snapshot.active_grants == 0);
    CHECK(snapshot.class_resident_bytes[4] == 512 &&
          snapshot.class_resident_bytes[2] == 64);
    CHECK(ledger.allocation(pool_fact.id).has_value());
    CHECK(ledger.allocation(temp.id).has_value());
    if (snapshot.resident > max_live) {
      max_live = snapshot.resident;
    }
    ledger.retire(std::move(set));
    auto proof = edgellm::ReleaseProof::from(
        temp.id, edgellm::ReleaseClaims{true, false, true, false});
    CHECK(proof.has_value());
    if (proof) {
      CHECK(ledger.reclaim(proof.value()).has_value());
    }
    snapshot = ledger.snapshot();
    CHECK(snapshot.resident == 512 && snapshot.pending == 0 &&
          snapshot.retiring == 0 && snapshot.slots == 0 &&
          snapshot.active_grants == 0);
    CHECK(!ledger.allocation(temp.id).has_value());
  }
  CHECK(max_live == 576);

  ledger.retire(std::move(pool));
  LedgerSnapshot snapshot = ledger.snapshot();
  CHECK(snapshot.resident == 512 && snapshot.retiring == 512);
  auto pool_proof = edgellm::ReleaseProof::from(
      pool_fact.id, edgellm::ReleaseClaims{true, false, true, false});
  CHECK(pool_proof.has_value());
  if (pool_proof) {
    CHECK(ledger.reclaim(pool_proof.value()).has_value());
  }
  snapshot = ledger.snapshot();
  CHECK(snapshot.resident == 0 && snapshot.retiring == 0 &&
        snapshot.pending == 0 && snapshot.slots == 0 &&
        snapshot.active_grants == 0);
  CHECK(!ledger.allocation(pool_fact.id).has_value());
}

} // namespace

int main() {
  test_engine_cycles();
  test_retained_pool_cycles();
  return edgellm::test::failures == 0 ? 0 : 1;
}

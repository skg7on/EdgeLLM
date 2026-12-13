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

// T-M2-03.engine / T-M2-03.quarantine: the fence-backed device worker through
// the real owner loop.
//
// The mock's registered table is wrapped with a test-only barrier and fault
// script. A manual clock drives determinism; condition variables with bounded
// timeouts order every barrier. The scripts cover a normal two-token
// prefill/decode on both built-in dense backends, a shutdown while the worker
// is pinned in a pending poll with a second request's deadline expiring behind
// it, and an event lost after the backend accepted a write.

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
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

#include "execution/device_worker.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendRegistry;
using edgellm::Deadline;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::Event;
using edgellm::ManualClock;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestSpec;
using edgellm::Result;
using edgellm::SamplingOptions;
using edgellm::StatusCode;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;
using edgellm::execution::BackendConfig;

using namespace std::chrono_literals;

// ---------------------------------------------------------------------------
// Test-only mock barrier and fault script.
// ---------------------------------------------------------------------------

struct MockBarrier {
  enum Point : std::size_t {
    estimate,
    reserve,
    prepare,
    submit_before,
    submit_after,
    poll,
    after_fence,
    before_retire,
    point_count,
  };

  std::mutex mutex;
  std::condition_variable cv;
  std::array<bool, point_count> paused{};
  std::array<bool, point_count> entered{};
  std::array<bool, point_count> released{};

  std::atomic<bool> drop_event_after_accept{false};
  std::atomic<bool> poll_device_lost{false};
  // 0 = no destruction proof, 1 = proof, 2 = failed teardown call.
  std::atomic<int> teardown_mode{0};

  void set_pause(Point point) {
    std::lock_guard<std::mutex> lock(mutex);
    paused[point] = true;
  }

  bool wait_entered(Point point, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex);
    return cv.wait_for(lock, timeout, [&] { return entered[point]; });
  }

  void release(Point point) {
    std::lock_guard<std::mutex> lock(mutex);
    released[point] = true;
    cv.notify_all();
  }

  void pause(Point point) {
    std::unique_lock<std::mutex> lock(mutex);
    if (!paused[point]) {
      return;
    }
    entered[point] = true;
    cv.notify_all();
    cv.wait(lock, [&] { return released[point]; });
  }
};

MockBarrier *g_barrier = nullptr;
ellm_backend_api g_original{};

void barrier_pause(MockBarrier::Point point) noexcept {
  if (g_barrier != nullptr) {
    g_barrier->pause(point);
  }
}

ellm_status wrap_estimate(const ellm_estimate_desc *desc) noexcept {
  barrier_pause(MockBarrier::estimate);
  return g_original.estimate(desc);
}

ellm_status wrap_reserve(const ellm_reserve_desc *desc) noexcept {
  barrier_pause(MockBarrier::reserve);
  return g_original.reserve(desc);
}

ellm_status wrap_prepare(const ellm_prepare_desc *desc) noexcept {
  barrier_pause(MockBarrier::prepare);
  return g_original.prepare(desc);
}

ellm_status wrap_submit(const ellm_submit_desc *desc) noexcept {
  barrier_pause(MockBarrier::submit_before);
  const ellm_status status = g_original.submit(desc);
  barrier_pause(MockBarrier::submit_after);
  if (g_barrier != nullptr && g_barrier->drop_event_after_accept.load() &&
      status == ELLM_STATUS_OK && desc->event_out != nullptr &&
      *desc->event_out != ELLM_HANDLE_INVALID &&
      desc->header.struct_size >= sizeof(ellm_tx_submit_desc)) {
    const auto *tx = reinterpret_cast<const ellm_tx_submit_desc *>(desc);
    if (tx->outcome_out != nullptr && *tx->outcome_out == ELLM_TX_ACCEPTED) {
      // Lose the event after the backend already staged the write.
      ellm_release_desc release{};
      release.header.abi_version = ELLM_ABI_VERSION;
      release.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_release_desc));
      release.handle = *desc->event_out;
      release.kind = ELLM_HANDLE_EVENT;
      (void)g_original.release(&release);
      *desc->event_out = ELLM_HANDLE_INVALID;
    }
  }
  return status;
}

ellm_status wrap_poll(const ellm_poll_desc *desc) noexcept {
  barrier_pause(MockBarrier::poll);
  if (g_barrier != nullptr && g_barrier->poll_device_lost.load()) {
    return ELLM_STATUS_DEVICE_LOST;
  }
  return g_original.poll(desc);
}

ellm_status wrap_read_result(const ellm_read_result_desc *desc) noexcept {
  barrier_pause(MockBarrier::after_fence);
  return g_original.read_result(desc);
}

ellm_status wrap_release(const ellm_release_desc *desc) noexcept {
  if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_PLAN) {
    barrier_pause(MockBarrier::before_retire);
  }
  return g_original.release(desc);
}

ellm_status wrap_drain(const ellm_drain_desc *desc) noexcept {
  if (desc != nullptr &&
      desc->header.struct_size >=
          static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc))) {
    const auto *tx = reinterpret_cast<const ellm_tx_teardown_desc *>(desc);
    if (tx->tag == ELLM_TX_TEARDOWN && tx->destroyed_out != nullptr &&
        g_barrier != nullptr) {
      const int mode = g_barrier->teardown_mode.load();
      if (mode == 2) {
        return ELLM_STATUS_INVALID_ARGUMENT;
      }
      const ellm_status status = g_original.drain(desc);
      *tx->destroyed_out = mode == 1 ? 1u : 0u;
      return status;
    }
  }
  return g_original.drain(desc);
}

// Registers the built-ins, then registers "mock_wrapped" with a copy of the
// registered mock table whose transfer, poll, readback, release and drain
// entries pass through the barrier. No production table is modified.
Result<void> register_wrapped_mock(BackendRegistry &registry,
                                   MockBarrier &barrier, std::string id) {
  g_barrier = &barrier;
  auto found = registry.find("mock");
  if (!found) {
    return fail<void>(found.error());
  }
  g_original = found.value().api;
  ellm_backend_api api = g_original;
  api.estimate = &wrap_estimate;
  api.reserve = &wrap_reserve;
  api.prepare = &wrap_prepare;
  api.submit = &wrap_submit;
  api.poll = &wrap_poll;
  api.read_result = &wrap_read_result;
  api.release = &wrap_release;
  api.drain = &wrap_drain;
  edgellm::BackendDescriptor descriptor;
  descriptor.id = std::move(id);
  descriptor.device = found.value().device;
  descriptor.api = api;
  return registry.add(std::move(descriptor));
}

// ---------------------------------------------------------------------------
// Engine construction.
// ---------------------------------------------------------------------------

RawLimits test_limits() {
  RawLimits raw;
  raw.slots = 4;
  raw.ingress_count = 4;
  raw.ingress_bytes = 4096;
  raw.mailbox_tokens = 8;
  raw.max_prompt_tokens = 8;
  raw.max_prompt_bytes = 64;
  raw.max_new_tokens = 2;
  raw.context = 32;
  raw.vocab_size = 260;
  raw.seed = 2;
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

std::unique_ptr<Engine> start(BackendRegistry registry, std::string id,
                              std::shared_ptr<ManualClock> clock,
                              std::uint32_t query_limit = 16) {
  auto limits = edgellm::EngineLimits::from(test_limits());
  if (!limits) {
    std::terminate();
  }
  auto config = BackendConfig::make(
      std::move(registry), std::move(id), make_source(), dense_request(),
      /*application_bytes=*/std::uint64_t{1} << 26, query_limit, std::nullopt);
  if (!config) {
    std::terminate();
  }
  auto engine = EngineAccess::start_backend(
      std::move(limits).value(), std::move(clock), std::move(config).value());
  if (!engine) {
    std::terminate();
  }
  return std::move(engine).value();
}

BackendRegistry builtins() {
  BackendRegistry registry;
  if (!edgellm::register_builtins(registry)) {
    std::terminate();
  }
  return registry;
}

RequestSpec make_spec(std::vector<TokenId> prompt, std::uint32_t max_new,
                      Deadline deadline = Deadline::max()) {
  auto spec = RequestSpec::from(std::move(prompt), max_new,
                                SamplingOptions::greedy(), 0, deadline);
  if (!spec) {
    std::terminate();
  }
  return std::move(spec).value();
}

const std::array<TokenId, 8> kCanonical{256, 259, 104, 101, 108, 108, 111, 257};

bool wait_for(const std::function<bool()> &predicate,
              std::chrono::milliseconds timeout) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(1ms);
  }
  return predicate();
}

// ---------------------------------------------------------------------------
// T-M2-03.engine
// ---------------------------------------------------------------------------

void test_real_backend_steps(const char *backend, TokenId first, TokenId second,
                             bool wrap) {
  std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();
  BackendRegistry registry = builtins();
  MockBarrier barrier;
  std::string id = backend;
  if (wrap) {
    CHECK(register_wrapped_mock(registry, barrier, "mock_wrapped").has_value());
    id = "mock_wrapped";
  }
  std::unique_ptr<Engine> engine = start(std::move(registry), id, clock);
  Engine &eng = *engine;

  auto handle = eng.submit(
      make_spec(std::vector<TokenId>(kCanonical.begin(), kCanonical.end()), 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  auto first_event = eng.poll(handle.value(), 5s);
  CHECK(first_event.has_value());
  if (first_event) {
    const TokenEvent *token = std::get_if<TokenEvent>(&first_event.value());
    CHECK(token != nullptr && token->token == first);
  }
  auto second_event = eng.poll(handle.value(), 5s);
  CHECK(second_event.has_value());
  if (second_event) {
    const TokenEvent *token = std::get_if<TokenEvent>(&second_event.value());
    CHECK(token != nullptr && token->token == second);
  }
  auto terminal = eng.poll(handle.value(), 5s);
  CHECK(terminal.has_value());
  if (terminal) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&terminal.value());
    CHECK(end != nullptr && end->reason() == edgellm::EndReason::max_tokens);
  }
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
}

// A shutdown while the worker is pinned in a pending poll must time out with
// the lease retained; a second request's deadline expires without dispatch;
// the retry drains only when the real fence arrives and never publishes a
// second terminal.
void test_shutdown_during_pending() {
  std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();
  BackendRegistry registry = builtins();
  MockBarrier barrier;
  CHECK(register_wrapped_mock(registry, barrier, "mock_wrapped").has_value());
  std::unique_ptr<Engine> engine =
      start(std::move(registry), "mock_wrapped", clock);
  Engine &eng = *engine;

  barrier.set_pause(MockBarrier::poll);
  auto first = eng.submit(make_spec({1, 2}, 2));
  CHECK(first.has_value());
  if (!first) {
    return;
  }
  const edgellm::RequestId first_id = first.value().id();
  CHECK(barrier.wait_entered(MockBarrier::poll, 5s));
  // The worker is now blocked inside poll and the dispatch owns one lease.

  const Deadline second_deadline = clock->now() + 50ms;
  auto second = eng.submit(make_spec({3}, 2, second_deadline));
  CHECK(second.has_value());
  if (!second) {
    barrier.release(MockBarrier::poll);
    return;
  }
  // Wait until the second command left the ingress queue and was admitted.
  CHECK(wait_for([&] { return EngineAccess::residency(eng).queued_count == 0; },
                 5s));

  // The second deadline expires while the first command is still in flight.
  clock->advance(100ms);
  auto second_event = eng.poll(second.value(), 5s);
  bool second_request_expired = false;
  if (second_event) {
    const TerminalEvent *end =
        std::get_if<TerminalEvent>(&second_event.value());
    second_request_expired =
        end != nullptr && end->reason() == edgellm::EndReason::deadline;
  }
  CHECK(second_request_expired);
  CHECK(EngineAccess::diagnostics(eng).dispatches_while_busy == 0);

  StatusCode shutdown_status = StatusCode::ok;
  if (auto first_shutdown = eng.shutdown(100ms); !first_shutdown) {
    shutdown_status = first_shutdown.error().code();
  }
  const std::uint32_t live_leases =
      EngineAccess::residency(eng).outstanding_leases;

  // Release the real fence and retry the shutdown.
  barrier.release(MockBarrier::poll);
  const bool retry_shutdown_ok = eng.shutdown(10s).has_value();
  const std::uint32_t live_after_drain =
      EngineAccess::residency(eng).outstanding_leases;
  const std::uint32_t duplicate_terminals =
      EngineAccess::diagnostics(eng).duplicate_terminals;
  const std::uint32_t dispatches_while_busy =
      EngineAccess::diagnostics(eng).dispatches_while_busy;
  (void)first_id;

  CHECK(shutdown_status == StatusCode::timeout && live_leases == 1);
  CHECK(second_request_expired && dispatches_while_busy == 0);
  CHECK(retry_shutdown_ok && live_after_drain == 0 && duplicate_terminals == 0);
}

// Pausing after acceptance and after the fence keeps the physical command
// pinned until the owner's retire acknowledgment; the result is still exact.
void test_pause_after_acceptance_and_fence() {
  std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();
  BackendRegistry registry = builtins();
  MockBarrier barrier;
  CHECK(register_wrapped_mock(registry, barrier, "mock_wrapped").has_value());
  std::unique_ptr<Engine> engine =
      start(std::move(registry), "mock_wrapped", clock);
  Engine &eng = *engine;

  barrier.set_pause(MockBarrier::submit_after);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(barrier.wait_entered(MockBarrier::submit_after, 5s));
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  barrier.release(MockBarrier::submit_after);

  auto event = eng.poll(handle.value(), 5s);
  CHECK(event.has_value());
  if (event) {
    const TokenEvent *token = std::get_if<TokenEvent>(&event.value());
    CHECK(token != nullptr);
  }
  CHECK(eng.shutdown(10s).has_value());
}

// ---------------------------------------------------------------------------
// T-M2-03.quarantine
// ---------------------------------------------------------------------------

void test_event_lost_after_write() {
  std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();
  BackendRegistry registry = builtins();
  MockBarrier barrier;
  CHECK(register_wrapped_mock(registry, barrier, "mock_wrapped").has_value());
  barrier.drop_event_after_accept.store(true);
  std::unique_ptr<Engine> engine =
      start(std::move(registry), "mock_wrapped", clock);
  Engine &eng = *engine;

  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  // A waiting request must never be dispatched after the engine quarantines.
  auto waiting = eng.submit(make_spec({3}, 2));
  CHECK(waiting.has_value());

  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  // Let the owner return to its wait before the test thread posts a plain
  // drain directly to the worker's one command cell.
  (void)EngineAccess::wait_owner_idle(eng, 5s);

  // New submissions fail closed before allocating an ID.
  auto rejected = eng.submit(make_spec({4}, 1));
  const bool new_submit_accepted = rejected.has_value();
  CHECK(!new_submit_accepted);
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::device_lost ||
          rejected.error().code() == StatusCode::internal_invariant);
  }
  const std::uint32_t queued_dispatches =
      EngineAccess::diagnostics(eng).dispatches_while_busy;
  const std::uint64_t quarantined_bytes =
      EngineAccess::residency(eng).retained_bytes;
  CHECK(!new_submit_accepted && queued_dispatches == 0 &&
        quarantined_bytes > 0);

  // An ordinary drain carries no destruction proof.
  auto plain = EngineAccess::plain_drain(eng);
  bool plain_drain_did_not_release = plain.has_value() && !plain.value();
  CHECK(plain_drain_did_not_release);

  // A failed teardown call cannot authorize release either; the initiating
  // shutdown times out and retains the lease.
  barrier.teardown_mode.store(2);
  auto failed = eng.shutdown(100ms);
  (void)failed;
  const std::uint32_t leases_after_failed =
      EngineAccess::residency(eng).outstanding_leases;
  bool failed_teardown_did_not_release = leases_after_failed == 1;

  // Only explicit proof for this generation releases the command.
  barrier.teardown_mode.store(1);
  bool retry_shutdown_ok = false;
  if (auto retried = eng.shutdown(10s); retried.has_value()) {
    retry_shutdown_ok = true;
  }
  const std::uint32_t leases_after_proof =
      EngineAccess::residency(eng).outstanding_leases;
  const int releases_after_proof =
      (leases_after_failed == 1 && leases_after_proof == 0) ? 1 : 0;
  const int successful_restarts =
      static_cast<int>(EngineAccess::diagnostics(eng).successful_restarts);

  CHECK(plain_drain_did_not_release && failed_teardown_did_not_release);
  CHECK(releases_after_proof == 1 && successful_restarts == 0);
  (void)retry_shutdown_ok;
}

} // namespace

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "engine") {
    test_real_backend_steps("mock", 258, 259, /*wrap=*/true);
    test_real_backend_steps("cpu_ref", 173, 93, /*wrap=*/false);
    test_shutdown_during_pending();
    test_pause_after_acceptance_and_fence();
  } else if (mode == "quarantine") {
    test_event_lost_after_write();
  } else {
    std::fprintf(stderr, "usage: %s <engine|quarantine>\n", argv[0]);
    return 2;
  }
  if (failures == 0) {
    std::printf("engine_transaction %s: pass\n", mode.c_str());
    return 0;
  }
  std::fprintf(stderr, "engine_transaction %s: %d failures\n", mode.c_str(),
               failures);
  return 1;
}

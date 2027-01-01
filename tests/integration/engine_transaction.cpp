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
// timeouts order every barrier. The scripts cover the mandated engine-level
// fault-matrix rows (rejection/ambiguity, completed error, identity mismatch,
// commit/overflow/refusal/device-loss/teardown), the five pause points and an
// estimate fault, plus the shutdown-while-pending and quarantine checks.

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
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
#include "state/sequence_state.hpp"
#include "trace_format.hpp"

namespace {

int failures = 0;

// Bounded JSONL observation sink. Null during the ordinary registered runs;
// installed only by the `--trace` qualification mode.
edgellm::test::trace::Writer *g_trace = nullptr;

// The matrix creates many independent engines; each gets a stable instance id
// so a physical slot 0 in two engines is not mistaken for one command. The map
// is keyed by the engine address and refreshed on every start, so a reused
// address gets the new engine's instance.
std::unordered_map<const edgellm::Engine *, std::uint64_t> g_engine_instances;
std::uint64_t g_next_instance = 1;

void trace_observe(edgellm::test::trace::Record record) {
  if (g_trace != nullptr) {
    g_trace->observe(std::move(record));
  }
}

using TraceIdentity = edgellm::EngineAccess::RequestTraceIdentity;
using Residency = edgellm::EngineAccess::Residency;

// Resolves the physical slot/generation/epoch bound to the handle at
// admission. It is stable for the handle lifetime, so a terminal observed after
// the slot is recycled still names the real plan. A default handle reports
// all-zero, used only by clean/teardown boundary rows.
TraceIdentity identity_for(const edgellm::RequestHandle &handle) {
  return edgellm::EngineAccess::request_trace_identity(handle);
}

// Builds one observation from the owner-visible state. `identity` carries the
// real RequestKey; `epoch`/`cursor_before`/`cursor_after` are either the
// producing step's provenance (taken from the polled event) or the claimed
// dispatch identity for a control row, as named by `produced`. `snapshot` is a
// charge/lease sample taken before the event (so completion rows show the
// pre-publication timeline) and defaults to a fresh sample. The residency seam
// is synchronized by the charge-mutex fix, so a sample is safe.
edgellm::test::trace::Record make_trace_record(
    edgellm::Engine &engine, const TraceIdentity &identity, std::uint64_t epoch,
    const char *phase, std::uint64_t cursor_before, std::uint64_t cursor_after,
    const char *disposition, std::uint32_t terminal_count = 0,
    const Residency *snapshot = nullptr, std::uint32_t produced = 0) {
  edgellm::test::trace::Record record;
  const auto instance = g_engine_instances.find(&engine);
  record.instance = instance != g_engine_instances.end() ? instance->second : 0;
  record.slot = identity.slot;
  record.generation = identity.generation;
  record.epoch = epoch;
  record.produced = produced;
  record.phase = phase;
  record.cursor_before = cursor_before;
  record.cursor_after = cursor_after;
  record.disposition = disposition;
  record.path = "mock";
  record.terminal_count = terminal_count;
  const Residency residency = snapshot != nullptr
                                  ? *snapshot
                                  : edgellm::EngineAccess::residency(engine);
  record.leased = residency.outstanding_leases;
  record.resident = residency.retained_bytes;
  record.pending = residency.queued_count;
  return record;
}

// Guards trace record construction so a disabled sink never pays for a
// residency scan or identity lookup.
#define TRACE_OBSERVE(engine, ...)                                             \
  do {                                                                         \
    if (g_trace != nullptr) {                                                  \
      trace_observe(make_trace_record((engine), __VA_ARGS__));                 \
    }                                                                          \
  } while (0)

// Control/pre-dispatch row: the claimed dispatch epoch and KV range are the
// only identity that exists, and the row is explicitly not produced by a step.
// Gated so a disabled sink pays no identity lookup.
void trace_pause(edgellm::Engine &engine, const edgellm::RequestHandle &handle,
                 const char *phase, const char *disposition) {
  if (g_trace == nullptr) {
    return;
  }
  const TraceIdentity identity = identity_for(handle);
  trace_observe(make_trace_record(engine, identity, identity.dispatch_epoch,
                                  phase, identity.dispatch_cursor_before,
                                  identity.dispatch_cursor_after, disposition));
}

const char *end_reason_name(edgellm::EndReason reason) noexcept {
  switch (reason) {
  case edgellm::EndReason::max_tokens:
    return "max_tokens";
  case edgellm::EndReason::eos:
    return "eos";
  case edgellm::EndReason::stop:
    return "stop";
  case edgellm::EndReason::cancelled:
    return "cancelled";
  case edgellm::EndReason::deadline:
    return "deadline";
  case edgellm::EndReason::slow_reader:
    return "slow_reader";
  case edgellm::EndReason::shutdown:
    return "shutdown";
  case edgellm::EndReason::failed:
    return "failed";
  }
  return "unknown";
}

bool commits_on_terminal(edgellm::EndReason reason) noexcept {
  return reason == edgellm::EndReason::max_tokens ||
         reason == edgellm::EndReason::eos ||
         reason == edgellm::EndReason::stop;
}

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendRegistry;
using edgellm::Deadline;
using edgellm::EndReason;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::Event;
using edgellm::ManualClock;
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
    poll_after_timeout,
    after_fence,
    before_retire,
    point_count,
  };

  enum Fault : int {
    none = 0,
    submit_no_work,
    submit_exception_after_accept,
    submit_foreign_event,
    submit_stale_event,
    drop_event_after_accept,
    poll_device_lost,
    completion_error_no_result,
    result_io_error_partial,
    result_invalid_source,
    result_invalid_source_always,
    result_wrong_epoch,
    result_stale_generation,
    result_duplicate,
    read_error,
    read_result_device_lost,
    read_selection_device_lost,
    read_nan_logits,
    close_refuse_once,
    fail_estimate,
    fail_reserve,
    fail_prepare,
    completion_error_device_lost,
  };

  std::mutex mutex;
  std::condition_variable cv;
  std::array<bool, point_count> paused{};
  std::array<bool, point_count> entered{};
  std::array<bool, point_count> released{};

  std::atomic<int> fault{none};
  // 0 = no destruction proof, 1 = proof, 2 = failed teardown call.
  std::atomic<int> teardown_mode{0};
  std::atomic<std::uint32_t> submit_calls{0};
  std::atomic<std::uint32_t> close_refusals{0};
  // Remaining sequence-close refusals; every close is refused while nonzero.
  std::atomic<int> close_refuse_budget{0};
  // Status returned for refused sequence/result release faults.
  std::atomic<int> close_refuse_status{ELLM_STATUS_RESOURCE_EXHAUSTED};
  // Refuse result closes while this budget is nonzero.
  std::atomic<int> result_refuse_budget{0};
  std::atomic<int> result_refusals{0};
  // Refuse model/device releases while these budgets are nonzero.
  std::atomic<int> model_refuse_budget{0};
  std::atomic<int> device_refuse_budget{0};
  // Inject this many actual call-status poll timeouts before a real poll.
  std::atomic<int> timeout_polls{0};
  std::atomic<int> timeouts_returned{0};
  // Most recent backend estimate, recorded to prove the budget charge.
  std::atomic<std::uint64_t> last_estimate_resident{0};
  std::atomic<std::uint64_t> reserved_estimate_resident{0};
  std::atomic<ellm_handle> prior_event{ELLM_HANDLE_INVALID};
  // Pending polls injected before the real script advances.
  std::atomic<int> pending_polls{0};
  // Change the second estimate call to a large resident growth.
  std::atomic<bool> grow_second_estimate{false};
  // One-shot: the next successful estimate exceeds the application limit.
  std::atomic<bool> inflate_first_estimate{false};
  // Test-only confidence margin reported by the backend estimate.
  std::atomic<std::uint64_t> estimate_margin{0};
  // Test-only: force the reported resident estimate to this many bytes.
  std::atomic<std::uint64_t> force_estimate_resident{0};
  // Test-only: rewrite reported KV allocation capacity in change reports.
  std::atomic<std::uint64_t> report_kv_capacity{0};
  // Test-only: add this delta to every reported KV allocation subject serial.
  std::atomic<std::uint64_t> report_kv_subject_serial_delta{0};
  // Test-only: fail the next CHANGES query after at least one estimate call.
  std::atomic<bool> fail_changes_after_estimate{false};
  // Test-only: rewrite every reported execution physical release to name the
  // device subject with its capacity inflated by 100 bytes.
  std::atomic<bool> tamper_execution_release{false};
  // Only return device loss from poll once this many submits have happened
  // (zero = any poll).
  std::atomic<std::uint32_t> poll_device_lost_after_submits{0};
  // Return the recoverable invalid-source result only after this many submits
  // (zero = first read).
  std::atomic<std::uint32_t> result_invalid_source_after_submits{0};
  // One-shot tampering with the next CHANGES response: 1 drop all records,
  // 2 append reserved!=0, 3 append foreign-owner subject, 4 append an oversized
  // HOST allocation.
  std::atomic<int> report_fault{0};
  // Count backend sequence release attempts and attempts to close one
  // recorded candidate handle.
  std::atomic<std::uint32_t> sequence_release_attempts{0};
  std::atomic<std::uint32_t> candidate_close_attempts{0};
  std::atomic<ellm_handle> tracked_candidate_handle{ELLM_HANDLE_INVALID};
  std::atomic<bool> legacy_profile{false};
  std::atomic<std::uint32_t> estimate_calls{0};
  std::atomic<std::uint32_t> reserve_calls{0};
  std::atomic<std::uint32_t> poll_calls{0};
  std::atomic<std::uint32_t> release_ok{0};
  std::atomic<std::uint32_t> release_refused{0};
  std::mutex thread_mutex;
  std::optional<std::thread::id> open_thread;
  std::optional<std::thread::id> exec_thread;
  std::optional<std::thread::id> cleanup_thread;
  bool release_off_owner_thread = false;
  std::mutex telemetry_mutex;
  ellm_telemetry last_telemetry{};
  bool telemetry_seen = false;

  [[nodiscard]] bool consume(int kind) noexcept {
    int expected = kind;
    return fault.compare_exchange_strong(expected, none);
  }

  void set_pause(Point point) {
    std::lock_guard<std::mutex> lock(mutex);
    paused[point] = true;
  }

  // Arms a fresh one-shot pause for a barrier point already used once.
  void rearm(Point point) {
    std::lock_guard<std::mutex> lock(mutex);
    paused[point] = true;
    entered[point] = false;
    released[point] = false;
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

// Test-only observer matching a plan's destruction against the owned-array
// identity presented at estimate/prepare. It counts the real vector owner
// independently of backend release telemetry.
struct PlanReleaseTracker {
  struct Identity {
    const std::int32_t *tokens = nullptr;
    std::uint64_t token_count = 0;
    const std::uint32_t *positions = nullptr;
    std::uint64_t position_count = 0;
    std::uint64_t slot = 0;
    std::uint64_t generation = 0;
    std::uint64_t epoch = 0;
    std::uint32_t prior_kv = 0;
    std::uint32_t query_count = 0;
    std::uint32_t emit_policy = 0;
  };

  std::mutex mutex;
  std::vector<Identity> identities;
  std::atomic<std::uint32_t> releases{0};
  std::atomic<std::uint32_t> unmatched{0};

  void capture(const ellm_batch_desc &batch) {
    if (batch.items == nullptr || batch.item_count == 0 ||
        batch.tokens == nullptr || batch.positions == nullptr) {
      return;
    }
    const ellm_batch_item &item = batch.items[0];
    Identity id;
    id.tokens = batch.tokens;
    id.token_count = batch.token_count;
    id.positions = batch.positions;
    id.position_count = batch.position_count;
    id.slot = item.request.slot;
    id.generation = item.request.generation;
    id.epoch = item.epoch;
    id.prior_kv = item.prior_kv;
    id.query_count = item.query_count;
    id.emit_policy = item.emit_policy;
    std::lock_guard<std::mutex> lock(mutex);
    for (const Identity &existing : identities) {
      if (existing.tokens == id.tokens && existing.positions == id.positions &&
          existing.slot == id.slot && existing.generation == id.generation &&
          existing.epoch == id.epoch && existing.prior_kv == id.prior_kv &&
          existing.query_count == id.query_count &&
          existing.emit_policy == id.emit_policy) {
        return;
      }
    }
    identities.push_back(id);
  }

  void on_release(const edgellm::execution::ExecutionPlan &plan) noexcept {
    const auto tokens = plan.batch().tokens();
    const auto positions = plan.batch().positions();
    if (tokens.empty() || positions.empty()) {
      return; // moved-from plan
    }
    const edgellm::execution::StepIntent &intent = plan.intent();
    bool matched = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      for (const Identity &id : identities) {
        if (id.tokens == tokens.data() && id.token_count == tokens.size() &&
            id.positions == positions.data() &&
            id.position_count == positions.size() &&
            id.slot == intent.key.slot &&
            id.generation == intent.key.generation &&
            id.epoch == intent.epoch && id.prior_kv == intent.prior_kv &&
            id.query_count == intent.query_count &&
            id.emit_policy == edgellm::execution::to_abi_emit(intent.emit)) {
          matched = true;
          break;
        }
      }
    }
    if (matched) {
      releases.fetch_add(1, std::memory_order_relaxed);
    } else {
      unmatched.fetch_add(1, std::memory_order_relaxed);
    }
  }
};

std::atomic<PlanReleaseTracker *> g_plan_tracker{nullptr};

void plan_release_hook(const edgellm::execution::ExecutionPlan &plan) noexcept {
  if (PlanReleaseTracker *tracker =
          g_plan_tracker.load(std::memory_order_acquire)) {
    tracker->on_release(plan);
  }
}

class PlanReleaseScope {
public:
  explicit PlanReleaseScope(PlanReleaseTracker &tracker) {
    g_plan_tracker.store(&tracker, std::memory_order_release);
    edgellm::execution::set_plan_release_hook_for_test(&plan_release_hook);
  }
  PlanReleaseScope(const PlanReleaseScope &) = delete;
  PlanReleaseScope &operator=(const PlanReleaseScope &) = delete;
  ~PlanReleaseScope() {
    edgellm::execution::set_plan_release_hook_for_test(nullptr);
    g_plan_tracker.store(nullptr, std::memory_order_release);
  }
};

void capture_plan_identity(const ellm_batch_desc *batch) {
  if (g_plan_tracker.load(std::memory_order_acquire) == nullptr ||
      batch == nullptr) {
    return;
  }
  g_plan_tracker.load(std::memory_order_acquire)->capture(*batch);
}

void record_open_thread(MockBarrier *barrier) noexcept {
  if (barrier == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(barrier->thread_mutex);
  if (!barrier->open_thread) {
    barrier->open_thread = std::this_thread::get_id();
  }
}

void record_exec_thread(MockBarrier *barrier) noexcept {
  if (barrier == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(barrier->thread_mutex);
  if (!barrier->exec_thread) {
    barrier->exec_thread = std::this_thread::get_id();
  }
}

void record_cleanup_thread(MockBarrier *barrier) noexcept {
  if (barrier == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(barrier->thread_mutex);
  if (!barrier->cleanup_thread) {
    barrier->cleanup_thread = std::this_thread::get_id();
  }
  if (barrier->open_thread &&
      barrier->open_thread.value() != std::this_thread::get_id()) {
    barrier->release_off_owner_thread = true;
  }
}

void barrier_pause(MockBarrier::Point point) noexcept {
  if (g_barrier != nullptr) {
    g_barrier->pause(point);
  }
}

[[nodiscard]] bool fault_is(MockBarrier::Fault fault) noexcept {
  return g_barrier != nullptr && g_barrier->fault.load() == fault;
}

[[nodiscard]] bool consume_fault(MockBarrier::Fault fault) noexcept {
  return g_barrier != nullptr && g_barrier->consume(fault);
}

ellm_status wrap_estimate(const ellm_estimate_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_exec_thread(g_barrier);
  }
  barrier_pause(MockBarrier::estimate);
  if (fault_is(MockBarrier::fail_estimate) &&
      consume_fault(MockBarrier::fail_estimate)) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  const ellm_status status = g_original.estimate(desc);
  if (status == ELLM_STATUS_OK && desc->estimate_out != nullptr &&
      g_barrier != nullptr) {
    capture_plan_identity(desc->batch);
    const std::uint32_t call = g_barrier->estimate_calls.fetch_add(1) + 1;
    if (call == 2 && g_barrier->grow_second_estimate.load()) {
      desc->estimate_out->resident_delta = 100000000ull;
    }
    if (g_barrier->inflate_first_estimate.exchange(false)) {
      desc->estimate_out->resident_delta = 100000000ull;
    }
    const std::uint64_t margin = g_barrier->estimate_margin.load();
    if (margin != 0) {
      desc->estimate_out->margin = margin;
    }
    const std::uint64_t forced = g_barrier->force_estimate_resident.load();
    if (forced != 0) {
      desc->estimate_out->resident_delta = forced;
    }
    g_barrier->last_estimate_resident.store(desc->estimate_out->resident_delta);
  }
  return status;
}

ellm_status wrap_open_device(const ellm_open_device_desc *desc) noexcept {
  record_open_thread(g_barrier);
  return g_original.open_device(desc);
}

ellm_status wrap_load_model(const ellm_load_model_desc *desc) noexcept {
  record_open_thread(g_barrier);
  return g_original.load_model(desc);
}

ellm_status wrap_probe(const ellm_probe_desc *desc) noexcept {
  ellm_status status = g_original.probe(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr &&
      g_barrier->legacy_profile.load() && desc->profiles != nullptr) {
    for (std::uint64_t i = 0; i < desc->capacity && i < *desc->count_out; ++i) {
      desc->profiles[i].feature_flags &= ~ELLM_FEATURE_TRANSACTION;
    }
  }
  return status;
}

ellm_status wrap_model_caps(const ellm_model_caps_desc *desc) noexcept {
  ellm_status status = g_original.model_caps(desc);
  if (status == ELLM_STATUS_OK && g_barrier != nullptr &&
      g_barrier->legacy_profile.load() && desc->profiles != nullptr) {
    for (std::uint64_t i = 0; i < desc->capacity && i < *desc->count_out; ++i) {
      desc->profiles[i].caps.feature_flags &= ~ELLM_FEATURE_TRANSACTION;
    }
  }
  return status;
}

ellm_status
wrap_create_sequence(const ellm_create_sequence_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_exec_thread(g_barrier);
  }
  return g_original.create_sequence(desc);
}

ellm_status wrap_reserve(const ellm_reserve_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_exec_thread(g_barrier);
    g_barrier->reserve_calls.fetch_add(1);
    if (desc->estimate != nullptr) {
      g_barrier->reserved_estimate_resident.store(
          desc->estimate->resident_delta);
    }
  }
  barrier_pause(MockBarrier::reserve);
  if (fault_is(MockBarrier::fail_reserve) &&
      consume_fault(MockBarrier::fail_reserve)) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  return g_original.reserve(desc);
}

ellm_status wrap_prepare(const ellm_prepare_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_exec_thread(g_barrier);
  }
  capture_plan_identity(desc->batch);
  barrier_pause(MockBarrier::prepare);
  if (fault_is(MockBarrier::fail_prepare) &&
      consume_fault(MockBarrier::fail_prepare)) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  return g_original.prepare(desc);
}

[[nodiscard]] bool accepted_desc(const ellm_submit_desc *desc,
                                 ellm_status status) noexcept {
  if (status != ELLM_STATUS_OK || desc->event_out == nullptr ||
      *desc->event_out == ELLM_HANDLE_INVALID ||
      desc->header.struct_size < sizeof(ellm_tx_submit_desc)) {
    return false;
  }
  const auto *tx = reinterpret_cast<const ellm_tx_submit_desc *>(desc);
  return tx->outcome_out != nullptr && *tx->outcome_out == ELLM_TX_ACCEPTED;
}

void drop_event(const ellm_submit_desc *desc) noexcept {
  ellm_release_desc release{};
  release.header.abi_version = ELLM_ABI_VERSION;
  release.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_release_desc));
  release.handle = *desc->event_out;
  release.kind = ELLM_HANDLE_EVENT;
  (void)g_original.release(&release);
  *desc->event_out = ELLM_HANDLE_INVALID;
}

ellm_status wrap_submit(const ellm_submit_desc *desc) noexcept {
  MockBarrier *barrier = g_barrier;
  if (barrier != nullptr) {
    record_exec_thread(barrier);
    barrier->submit_calls.fetch_add(1);
    if (fault_is(MockBarrier::submit_no_work) &&
        consume_fault(MockBarrier::submit_no_work) &&
        desc->event_out != nullptr &&
        desc->header.struct_size >= sizeof(ellm_tx_submit_desc)) {
      const auto *tx = reinterpret_cast<const ellm_tx_submit_desc *>(desc);
      if (tx->outcome_out != nullptr) {
        *tx->outcome_out = ELLM_TX_NO_WORK;
      }
      *desc->event_out = ELLM_HANDLE_INVALID;
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
  }
  barrier_pause(MockBarrier::submit_before);
  const ellm_status status = g_original.submit(desc);
  barrier_pause(MockBarrier::submit_after);
  const bool accepted = accepted_desc(desc, status);
  if (barrier == nullptr || !accepted) {
    return status;
  }
  if (fault_is(MockBarrier::drop_event_after_accept) &&
      consume_fault(MockBarrier::drop_event_after_accept)) {
    drop_event(desc);
  } else if (fault_is(MockBarrier::submit_exception_after_accept) &&
             consume_fault(MockBarrier::submit_exception_after_accept)) {
    // The write was staged; the call reports an exception anyway. The event is
    // left live, so the command's physical identity is unprovable.
    return ELLM_STATUS_INTERNAL_INVARIANT;
  } else if (fault_is(MockBarrier::submit_foreign_event) &&
             consume_fault(MockBarrier::submit_foreign_event)) {
    // Report a wrong-kind handle while the real event still pins the write.
    const std::uint32_t owner = ellm_handle_owner(*desc->event_out);
    *desc->event_out = ellm_handle_make(ELLM_HANDLE_PLAN, owner, 1, 0);
  } else if (fault_is(MockBarrier::submit_stale_event) &&
             consume_fault(MockBarrier::submit_stale_event)) {
    const ellm_handle stale = barrier->prior_event.load();
    drop_event(desc);
    *desc->event_out = stale;
  } else {
    barrier->prior_event.store(*desc->event_out);
  }
  return status;
}

ellm_status wrap_poll(const ellm_poll_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_exec_thread(g_barrier);
    g_barrier->poll_calls.fetch_add(1);
  }
  barrier_pause(MockBarrier::poll);
  if (fault_is(MockBarrier::poll_device_lost)) {
    const std::uint32_t threshold =
        g_barrier != nullptr ? g_barrier->poll_device_lost_after_submits.load()
                             : 0;
    const std::uint32_t submits =
        g_barrier != nullptr ? g_barrier->submit_calls.load() : 0;
    if ((threshold == 0 || submits >= threshold) &&
        consume_fault(MockBarrier::poll_device_lost)) {
      return ELLM_STATUS_DEVICE_LOST;
    }
  }
  if (g_barrier != nullptr) {
    int remaining = g_barrier->timeout_polls.load();
    while (remaining > 0 && !g_barrier->timeout_polls.compare_exchange_weak(
                                remaining, remaining - 1)) {
    }
    if (remaining > 0) {
      g_barrier->timeouts_returned.fetch_add(1);
      return ELLM_STATUS_TIMEOUT;
    }
    barrier_pause(MockBarrier::poll_after_timeout);
  }
  if (g_barrier != nullptr && desc->completion_out != nullptr) {
    int remaining = g_barrier->pending_polls.load();
    while (remaining > 0 && !g_barrier->pending_polls.compare_exchange_weak(
                                remaining, remaining - 1)) {
    }
    if (remaining > 0) {
      desc->completion_out->completion_state = ELLM_COMPLETION_PENDING;
      desc->completion_out->operation_status = ELLM_STATUS_OK;
      desc->completion_out->result = ELLM_HANDLE_INVALID;
      return ELLM_STATUS_OK;
    }
  }
  const ellm_status status = g_original.poll(desc);
  if (status != ELLM_STATUS_OK || desc->completion_out == nullptr) {
    return status;
  }
  ellm_completion &completion = *desc->completion_out;
  if (completion.completion_state == ELLM_COMPLETION_PENDING) {
    return status;
  }
  if (fault_is(MockBarrier::completion_error_device_lost) &&
      consume_fault(MockBarrier::completion_error_device_lost)) {
    if (completion.result != ELLM_HANDLE_INVALID) {
      ellm_release_desc release{};
      release.header.abi_version = ELLM_ABI_VERSION;
      release.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_release_desc));
      release.handle = completion.result;
      release.kind = ELLM_HANDLE_RESULT;
      (void)g_original.release(&release);
    }
    completion.completion_state = ELLM_COMPLETION_ERROR;
    completion.operation_status = ELLM_STATUS_DEVICE_LOST;
    completion.result = ELLM_HANDLE_INVALID;
    return status;
  }
  const bool delayed_invalid_source =
      fault_is(MockBarrier::result_invalid_source) && g_barrier != nullptr &&
      g_barrier->result_invalid_source_after_submits.load() != 0 &&
      g_barrier->submit_calls.load() <
          g_barrier->result_invalid_source_after_submits.load();
  if (completion.completion_state == ELLM_COMPLETION_OK &&
      (fault_is(MockBarrier::result_io_error_partial) ||
       (fault_is(MockBarrier::result_invalid_source) &&
        !delayed_invalid_source) ||
       fault_is(MockBarrier::result_invalid_source_always))) {
    // The readback wrapper will spoof the disposition; record the operation
    // error now so the owner sees a failed operation, not a bad success.
    completion.operation_status = ELLM_STATUS_IO_ERROR;
  } else if (fault_is(MockBarrier::completion_error_no_result) &&
             consume_fault(MockBarrier::completion_error_no_result)) {
    // A real completed error owns no result. Release the produced record
    // before reporting the error so the fault leaves no dangling transfer.
    if (completion.result != ELLM_HANDLE_INVALID) {
      ellm_release_desc release{};
      release.header.abi_version = ELLM_ABI_VERSION;
      release.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_release_desc));
      release.handle = completion.result;
      release.kind = ELLM_HANDLE_RESULT;
      (void)g_original.release(&release);
    }
    completion.completion_state = ELLM_COMPLETION_ERROR;
    completion.operation_status = ELLM_STATUS_INVALID_ARGUMENT;
    completion.result = ELLM_HANDLE_INVALID;
  }
  return status;
}

ellm_status wrap_read_result(const ellm_read_result_desc *desc) noexcept {
  barrier_pause(MockBarrier::after_fence);
  if (fault_is(MockBarrier::read_error) &&
      consume_fault(MockBarrier::read_error)) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (fault_is(MockBarrier::read_result_device_lost) &&
      consume_fault(MockBarrier::read_result_device_lost)) {
    return ELLM_STATUS_DEVICE_LOST;
  }
  const ellm_status status = g_original.read_result(desc);
  if (status != ELLM_STATUS_OK || desc->items_out == nullptr) {
    return status;
  }
  ellm_result_desc &out = *desc->items_out;
  if (out.items == nullptr || out.item_count == 0) {
    return status;
  }
  ellm_result_item &row = out.items[0];
  if (fault_is(MockBarrier::result_wrong_epoch) &&
      consume_fault(MockBarrier::result_wrong_epoch)) {
    row.epoch += 1;
  } else if (fault_is(MockBarrier::result_stale_generation) &&
             consume_fault(MockBarrier::result_stale_generation)) {
    row.request.generation += 1;
  } else if (fault_is(MockBarrier::result_duplicate) &&
             consume_fault(MockBarrier::result_duplicate)) {
    // Dense batch 1 cannot hold two real rows; inflate the count so the
    // reader must reject the response as malformed.
    out.item_count = out.item_capacity + 1;
  } else if (fault_is(MockBarrier::result_io_error_partial) &&
             consume_fault(MockBarrier::result_io_error_partial)) {
    row.processed_count = 0;
    row.state_disposition = ELLM_STATE_REPLACED;
  } else if (fault_is(MockBarrier::result_invalid_source) &&
             (g_barrier == nullptr ||
              g_barrier->result_invalid_source_after_submits.load() == 0 ||
              g_barrier->submit_calls.load() >=
                  g_barrier->result_invalid_source_after_submits.load()) &&
             consume_fault(MockBarrier::result_invalid_source)) {
    row.state_disposition = ELLM_STATE_INVALID;
  } else if (fault_is(MockBarrier::result_invalid_source_always)) {
    row.state_disposition = ELLM_STATE_INVALID;
  }
  return status;
}

ellm_status wrap_read_selection(const ellm_read_selection_desc *desc) noexcept {
  if (fault_is(MockBarrier::read_selection_device_lost) &&
      consume_fault(MockBarrier::read_selection_device_lost)) {
    return ELLM_STATUS_DEVICE_LOST;
  }
  const ellm_status status = g_original.read_selection(desc);
  if (status == ELLM_STATUS_OK && desc->logits != nullptr &&
      desc->written_out != nullptr && fault_is(MockBarrier::read_nan_logits) &&
      consume_fault(MockBarrier::read_nan_logits)) {
    for (std::uint64_t index = 0; index < *desc->written_out; ++index) {
      desc->logits[index] = std::nanf("");
    }
  }
  return status;
}

ellm_status wrap_release(const ellm_release_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_cleanup_thread(g_barrier);
    if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_SEQUENCE) {
      g_barrier->sequence_release_attempts.fetch_add(1,
                                                     std::memory_order_relaxed);
      const ellm_handle tracked = g_barrier->tracked_candidate_handle.load();
      if (tracked != ELLM_HANDLE_INVALID && desc->handle == tracked) {
        g_barrier->candidate_close_attempts.fetch_add(
            1, std::memory_order_relaxed);
      }
    }
    if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_MODEL) {
      int remaining = g_barrier->model_refuse_budget.load();
      while (remaining > 0 &&
             !g_barrier->model_refuse_budget.compare_exchange_weak(
                 remaining, remaining - 1)) {
      }
      if (remaining > 0) {
        g_barrier->release_refused.fetch_add(1);
        return static_cast<ellm_status>(g_barrier->close_refuse_status.load());
      }
    }
    if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_DEVICE) {
      int remaining = g_barrier->device_refuse_budget.load();
      while (remaining > 0 &&
             !g_barrier->device_refuse_budget.compare_exchange_weak(
                 remaining, remaining - 1)) {
      }
      if (remaining > 0) {
        g_barrier->release_refused.fetch_add(1);
        return static_cast<ellm_status>(g_barrier->close_refuse_status.load());
      }
    }
  }
  if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_RESULT &&
      g_barrier != nullptr) {
    int remaining = g_barrier->result_refuse_budget.load();
    while (remaining > 0 &&
           !g_barrier->result_refuse_budget.compare_exchange_weak(
               remaining, remaining - 1)) {
    }
    if (remaining > 0) {
      g_barrier->result_refusals.fetch_add(1);
      g_barrier->release_refused.fetch_add(1);
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
  }
  if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_SEQUENCE) {
    if (fault_is(MockBarrier::close_refuse_once) &&
        consume_fault(MockBarrier::close_refuse_once)) {
      if (g_barrier != nullptr) {
        g_barrier->close_refusals.fetch_add(1);
        g_barrier->release_refused.fetch_add(1);
        return static_cast<ellm_status>(g_barrier->close_refuse_status.load());
      }
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    if (g_barrier != nullptr) {
      int remaining = g_barrier->close_refuse_budget.load();
      while (remaining > 0 &&
             !g_barrier->close_refuse_budget.compare_exchange_weak(
                 remaining, remaining - 1)) {
      }
      if (remaining > 0) {
        g_barrier->close_refusals.fetch_add(1);
        g_barrier->release_refused.fetch_add(1);
        return static_cast<ellm_status>(g_barrier->close_refuse_status.load());
      }
    }
  }
  if (ellm_handle_kind(desc->handle) == ELLM_HANDLE_PLAN) {
    barrier_pause(MockBarrier::before_retire);
  }
  const ellm_status released = g_original.release(desc);
  if (g_barrier != nullptr) {
    if (released == ELLM_STATUS_OK) {
      g_barrier->release_ok.fetch_add(1);
    } else {
      g_barrier->release_refused.fetch_add(1);
    }
  }
  return released;
}

ellm_status wrap_telemetry(const ellm_telemetry_desc *desc) noexcept {
  const ellm_status status = g_original.telemetry(desc);
  if (status != ELLM_STATUS_OK || desc == nullptr || g_barrier == nullptr) {
    return status;
  }
  if (desc->telemetry_out != nullptr) {
    std::lock_guard<std::mutex> lock(g_barrier->telemetry_mutex);
    g_barrier->last_telemetry = *desc->telemetry_out;
    g_barrier->telemetry_seen = true;
  }
  if (desc->header.struct_size >=
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc))) {
    const auto *report =
        reinterpret_cast<const ellm_memory_report_desc *>(desc);
    const std::uint64_t override_capacity =
        g_barrier->report_kv_capacity.load();
    if (report->tag == ELLM_MEMORY_REPORT_CHANGES && override_capacity != 0 &&
        report->changes != nullptr && report->change_count_out != nullptr) {
      for (std::uint64_t index = 0; index < *report->change_count_out;
           ++index) {
        if (report->changes[index].kind == ELLM_MEMORY_CHANGE_ALLOCATION &&
            report->changes[index].class_id == ELLM_MEMORY_CLASS_KV) {
          report->changes[index].capacity_bytes = override_capacity;
        }
      }
    }
    const std::uint64_t serial_delta =
        g_barrier->report_kv_subject_serial_delta.load();
    if (report->tag == ELLM_MEMORY_REPORT_CHANGES && serial_delta != 0 &&
        report->changes != nullptr && report->change_count_out != nullptr) {
      for (std::uint64_t index = 0; index < *report->change_count_out;
           ++index) {
        if (report->changes[index].kind == ELLM_MEMORY_CHANGE_ALLOCATION &&
            report->changes[index].class_id == ELLM_MEMORY_CLASS_KV) {
          report->changes[index].subject_serial += serial_delta;
        }
      }
    }
    if (report->tag == ELLM_MEMORY_REPORT_CHANGES &&
        g_barrier->tamper_execution_release.load() &&
        report->changes != nullptr && report->change_count_out != nullptr) {
      for (std::uint64_t index = 0; index < *report->change_count_out;
           ++index) {
        if (report->changes[index].kind ==
                ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE &&
            report->changes[index].class_id == ELLM_MEMORY_CLASS_EXECUTION) {
          report->changes[index].subject = report->base.device;
          report->changes[index].capacity_bytes += 100;
        }
      }
    }
    if (report->tag == ELLM_MEMORY_REPORT_CHANGES &&
        g_barrier->fail_changes_after_estimate.load() &&
        g_barrier->estimate_calls.load() > 0 &&
        g_barrier->fail_changes_after_estimate.exchange(false)) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const int fault = g_barrier->report_fault.load();
    if (fault != 0 && report->tag == ELLM_MEMORY_REPORT_CHANGES &&
        report->changes != nullptr && report->change_count_out != nullptr &&
        report->change_capacity != 0) {
      std::uint64_t &count = *report->change_count_out;
      if (fault == 1 && count > 0) {
        g_barrier->report_fault.store(0);
        count = 0;
      } else if (fault >= 2 && count > 0 && count < report->change_capacity) {
        g_barrier->report_fault.store(0);
        ellm_memory_change extra = report->changes[count - 1];
        extra.serial = extra.serial + 1;
        extra.reserved = 0;
        if (fault == 2) {
          extra.reserved = 42;
        } else if (fault == 3) {
          extra.subject =
              ellm_handle_make(ellm_handle_kind(extra.subject),
                               ellm_handle_owner(extra.subject) + 1u, 1, 0);
        } else if (fault == 4) {
          extra.kind = ELLM_MEMORY_CHANGE_ALLOCATION;
          extra.class_id = ELLM_MEMORY_CLASS_HOST;
          extra.capacity_bytes = 1ull << 20;
        }
        report->changes[count] = extra;
        count += 1;
      }
    }
  }
  return status;
}

ellm_status wrap_drain(const ellm_drain_desc *desc) noexcept {
  if (g_barrier != nullptr) {
    record_cleanup_thread(g_barrier);
  }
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
      if (mode == 0) {
        // Withhold proof without touching backend work.
        *tx->destroyed_out = 0;
        return ELLM_STATUS_OK;
      }
      if (mode == 3) {
        // Exercise the built-in mock drain while withholding destruction proof.
        const ellm_status status = g_original.drain(desc);
        *tx->destroyed_out = 0;
        return status;
      }
      const ellm_status status = g_original.drain(desc);
      if (status != ELLM_STATUS_OK) {
        *tx->destroyed_out = 0;
        return status;
      }
      // Destruction proof is contingent on stopped work and reclamation of
      // unreachable children, verified independently against backend
      // telemetry rather than trusting the backend's claimed output.
      ellm_telemetry telemetry{};
      telemetry.header.abi_version = ELLM_ABI_VERSION;
      telemetry.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_telemetry));
      ellm_telemetry_desc telemetry_desc{};
      telemetry_desc.header.abi_version = ELLM_ABI_VERSION;
      telemetry_desc.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_telemetry_desc));
      telemetry_desc.device = desc->device;
      telemetry_desc.telemetry_out = &telemetry;
      const ellm_status telemetry_status =
          g_original.telemetry(&telemetry_desc);
      const bool reclaimed = telemetry_status == ELLM_STATUS_OK &&
                             telemetry.live_events == 0 &&
                             telemetry.live_results == 0;
      *tx->destroyed_out = reclaimed ? 1u : 0u;
      return status;
    }
  }
  return g_original.drain(desc);
}

// Registers the built-ins, then registers "mock_wrapped" with a copy of the
// registered mock table whose transfer, poll, readback, release and drain
// entries pass through the barrier. No production table is modified.
Result<void> register_wrapped_mock(BackendRegistry &registry,
                                   MockBarrier &barrier, std::string id,
                                   bool legacy = false) {
  g_barrier = &barrier;
  barrier.legacy_profile.store(legacy);
  auto found = registry.find("mock");
  if (!found) {
    return fail<void>(found.error());
  }
  g_original = found.value().api;
  ellm_backend_api api = g_original;
  if (legacy) {
    api.provided_features &= ~ELLM_FEATURE_TRANSACTION;
  }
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
  edgellm::BackendDescriptor descriptor;
  descriptor.id = std::move(id);
  descriptor.device = found.value().device;
  descriptor.api = api;
  return registry.add(std::move(descriptor));
}

// ---------------------------------------------------------------------------
// Engine construction and observations.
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

// Independently computed static host baseline H (documented components:
// ingress prompts, retained history, mailbox tokens, control blocks, one
// immutable plan, ledger tables and bounded report tables) and the mock
// model's reported load allocation W = 64 bytes. Kept literal here so the
// engine's breakdown is checked against an independent calculation.
constexpr std::uint64_t kMockLoadBytes = 64;
// The mock's selected logits row reported as an EXECUTION allocation.
constexpr std::uint64_t kMockLogitsBytes = 260ull * sizeof(float);

std::uint64_t host_baseline_bytes(const RawLimits &raw,
                                  std::uint32_t query_limit) {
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

std::uint64_t total_resident(Engine &eng) {
  return EngineAccess::ledger_snapshot(eng).resident +
         EngineAccess::budget_resident_bytes(eng);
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

std::unique_ptr<Engine>
start(BackendRegistry registry, std::string id,
      std::shared_ptr<ManualClock> clock, RawLimits raw = test_limits(),
      std::uint32_t query_limit = 16,
      std::optional<edgellm::PressureLimits> pressure_limits = std::nullopt) {
  auto limits = edgellm::EngineLimits::from(raw);
  if (!limits) {
    std::terminate();
  }
  auto config = BackendConfig::make(
      std::move(registry), std::move(id), make_source(), dense_request(),
      /*application_bytes=*/std::uint64_t{1} << 26, query_limit, std::nullopt,
      pressure_limits);
  if (!config) {
    std::terminate();
  }
  auto engine = EngineAccess::start_backend(
      std::move(limits).value(), std::move(clock), std::move(config).value());
  if (!engine) {
    std::terminate();
  }
  g_engine_instances[engine.value().get()] = g_next_instance++;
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

[[nodiscard]] ellm_telemetry backend_telemetry(Engine &engine) {
  auto telemetry = EngineAccess::backend_telemetry(engine);
  CHECK(telemetry.has_value());
  return telemetry.has_value() ? telemetry.value() : ellm_telemetry{};
}

[[nodiscard]] bool backend_is_clean(Engine &engine) {
  if (!EngineAccess::wait_owner_idle(engine, 5s)) {
    return false;
  }
  const ellm_telemetry telemetry = backend_telemetry(engine);
  const bool clean = telemetry.live_plans == 0 && telemetry.live_events == 0 &&
                     telemetry.live_results == 0 &&
                     telemetry.live_reservations == 0 &&
                     telemetry.live_sequences == 0;
  if (g_trace != nullptr) {
    edgellm::test::trace::Record record = make_trace_record(
        engine, TraceIdentity{}, 0, "aborted", 0, 0, clean ? "clean" : "dirty");
    record.live_plans = telemetry.live_plans;
    record.live_events = telemetry.live_events;
    record.live_results = telemetry.live_results;
    record.live_reservations = telemetry.live_reservations;
    record.live_sequences = telemetry.live_sequences;
    trace_observe(std::move(record));
  }
  return clean;
}

// Static startup charge S = H + W for the default test limits and the default
// query limit 16. The temporary step partition no longer prepays H locally;
// H and W live on the startup ledger and this baseline names both together.
const std::uint64_t kDefaultHostBaseline = [] {
  const RawLimits raw = test_limits();
  return host_baseline_bytes(raw, 16);
}();
const std::uint64_t kDefaultHostAllowance =
    kDefaultHostBaseline + kMockLoadBytes;

[[nodiscard]] std::uint64_t estimate_bytes(std::uint64_t kv_tokens) {
  return 2ull * 2ull * 8ull * kv_tokens * 2ull * sizeof(float);
}

[[nodiscard]] bool final_telemetry_clean(Engine &engine) {
  auto telemetry = EngineAccess::final_backend_telemetry(engine);
  if (!telemetry) {
    return false;
  }
  const ellm_telemetry value = telemetry.value();
  return value.live_plans == 0 && value.live_events == 0 &&
         value.live_results == 0 && value.live_reservations == 0 &&
         value.live_sequences == 0;
}

[[nodiscard]] bool barrier_telemetry_clean(const MockBarrier &barrier) {
  std::lock_guard<std::mutex> lock(
      const_cast<MockBarrier &>(barrier).telemetry_mutex);
  const ellm_telemetry &telemetry = barrier.last_telemetry;
  return barrier.telemetry_seen && telemetry.live_plans == 0 &&
         telemetry.live_events == 0 && telemetry.live_results == 0 &&
         telemetry.live_reservations == 0 && telemetry.live_sequences == 0;
}

[[nodiscard]] bool poll_terminal(Engine &engine, RequestHandle &handle,
                                 EndReason reason,
                                 std::chrono::milliseconds timeout = 5s) {
  // Sample the pre-publication charge before the poll; read the producing
  // event identity after the poll has handed the terminal to the client.
  Residency snapshot;
  if (g_trace != nullptr) {
    snapshot = EngineAccess::residency(engine);
  }
  auto event = engine.poll(handle, timeout);
  if (!event) {
    return false;
  }
  const TerminalEvent *terminal = std::get_if<TerminalEvent>(&event.value());
  if (terminal == nullptr) {
    return false;
  }
  const TraceIdentity identity =
      g_trace != nullptr ? identity_for(handle) : TraceIdentity{};
  // Provenance comes from the polled terminal itself. Only a control terminal
  // that genuinely has no producing step (epoch 0) falls back to the claimed
  // dispatch identity, and is marked as not produced.
  const edgellm::EventProvenance provenance = terminal->provenance();
  const bool produced = provenance.epoch != 0;
  const std::uint64_t epoch =
      produced ? provenance.epoch : identity.dispatch_epoch;
  const std::uint64_t cursor_before =
      produced ? provenance.cursor_before : identity.dispatch_cursor_before;
  const std::uint64_t cursor_after =
      produced ? provenance.cursor_after : identity.dispatch_cursor_after;
  const bool committed = commits_on_terminal(terminal->reason());
  TRACE_OBSERVE(engine, identity, epoch, committed ? "committed" : "aborted",
                cursor_before, cursor_after,
                end_reason_name(terminal->reason()), 1, &snapshot,
                produced ? 1U : 0U);
  return terminal->reason() == reason;
}

[[nodiscard]] std::optional<TokenId>
poll_token(Engine &engine, RequestHandle &handle,
           std::chrono::milliseconds timeout = 5s) {
  Residency snapshot;
  if (g_trace != nullptr) {
    snapshot = EngineAccess::residency(engine);
  }
  auto event = engine.poll(handle, timeout);
  if (!event) {
    return std::nullopt;
  }
  const TokenEvent *token = std::get_if<TokenEvent>(&event.value());
  if (token == nullptr) {
    return std::nullopt;
  }
  const TraceIdentity identity =
      g_trace != nullptr ? identity_for(handle) : TraceIdentity{};
  // A token always carries the provenance of the step that produced it. An
  // absent provenance is a regression: fall back to the dispatch identity and
  // mark the row unproduced so the validator rejects it.
  const edgellm::EventProvenance provenance = token->provenance;
  const bool produced = provenance.epoch != 0;
  const std::uint64_t epoch =
      produced ? provenance.epoch : identity.dispatch_epoch;
  const std::uint64_t cursor_before =
      produced ? provenance.cursor_before : identity.dispatch_cursor_before;
  const std::uint64_t cursor_after =
      produced ? provenance.cursor_after : identity.dispatch_cursor_after;
  TRACE_OBSERVE(engine, identity, epoch, "committed", cursor_before,
                cursor_after, "token", 0, &snapshot, produced ? 1U : 0U);
  return token->token;
}

// A one-step request with a fresh wrapped engine is the common setup for the
// fault-matrix rows that end in a failure terminal.
struct Rig {
  // The barrier must outlive the engine, so it is declared first and the
  // engine is destroyed before it.
  std::unique_ptr<MockBarrier> barrier_owner;
  std::unique_ptr<Engine> engine;
  MockBarrier *barrier = nullptr;
};

Rig make_wrapped_engine(
    std::shared_ptr<ManualClock> clock, RawLimits raw = test_limits(),
    std::optional<edgellm::PressureLimits> pressure_limits = std::nullopt) {
  BackendRegistry registry = builtins();
  auto barrier = std::make_unique<MockBarrier>();
  CHECK(register_wrapped_mock(registry, *barrier, "mock_wrapped").has_value());
  Rig rig;
  rig.engine = start(std::move(registry), "mock_wrapped", std::move(clock), raw,
                     16, pressure_limits);
  rig.barrier = barrier.get();
  rig.barrier_owner = std::move(barrier);
  return rig;
}

// ---------------------------------------------------------------------------
// T-M2-03.engine
// ---------------------------------------------------------------------------

void test_real_backend_steps(const char *backend, TokenId first, TokenId second,
                             bool wrap) {
  std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();
  BackendRegistry registry = builtins();
  auto barrier = std::make_unique<MockBarrier>();
  std::string id = backend;
  if (wrap) {
    CHECK(
        register_wrapped_mock(registry, *barrier, "mock_wrapped").has_value());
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
  const auto first_token = poll_token(eng, handle.value());
  CHECK(first_token.has_value() && *first_token == first);
  const auto second_token = poll_token(eng, handle.value());
  CHECK(second_token.has_value() && *second_token == second);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(eng.shutdown(10s).has_value());
}

void test_pause_before_transfer() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::submit_before);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::submit_before, 5s));
  trace_pause(eng, handle.value(), "submitted", "pause:submit_before");
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  rig.barrier->release(MockBarrier::submit_before);
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(eng.shutdown(10s).has_value());
}

void test_pause_after_acceptance() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::submit_after);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::submit_after, 5s));
  trace_pause(eng, handle.value(), "submitted", "pause:submit_after");
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  rig.barrier->release(MockBarrier::submit_after);
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(eng.shutdown(10s).has_value());
}

void test_pause_during_poll() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::poll);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::poll, 5s));
  trace_pause(eng, handle.value(), "submitted", "pause:poll");
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  rig.barrier->release(MockBarrier::poll);
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(eng.shutdown(10s).has_value());
}

void test_pause_after_fence() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::after_fence);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::after_fence, 5s));
  trace_pause(eng, handle.value(), "completed", "pause:after_fence");
  // The fence is observed but no publication happened yet.
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  rig.barrier->release(MockBarrier::after_fence);
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(eng.shutdown(10s).has_value());
}

void test_pause_before_retire() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::before_retire);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
  trace_pause(eng, handle.value(), "committed", "pause:before_retire");
  // The token is visible while the physical command is still pinned for the
  // owner's retire acknowledgment.
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(!EngineAccess::wait_owner_idle(eng, 20ms));
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(eng.shutdown(10s).has_value());
}

void test_pause_at_estimate() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::estimate);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::estimate, 5s));
  trace_pause(eng, handle.value(), "prepared", "pause:estimate");
  CHECK(rig.barrier->submit_calls.load() == 0);
  rig.barrier->release(MockBarrier::estimate);
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(eng.shutdown(10s).has_value());
}

// A control bound to one request must never abort another request's live
// command. B is cancelled while A is paused inside prepare.
void test_control_bound_to_its_request() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::prepare);
  auto first = eng.submit(make_spec({1, 2}, 1));
  CHECK(first.has_value());
  if (!first) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::prepare, 5s));
  auto second = eng.submit(make_spec({3}, 1));
  CHECK(second.has_value());
  if (!second) {
    rig.barrier->release(MockBarrier::prepare);
    return;
  }
  eng.cancel(second.value().id());
  CHECK(poll_terminal(eng, second.value(), edgellm::EndReason::cancelled));

  rig.barrier->release(MockBarrier::prepare);
  const auto token = poll_token(eng, first.value());
  CHECK(token.has_value());
  CHECK(eng.shutdown(10s).has_value());
}

// A local reserve prepare failure is a proven no-work outcome: it resolves the
// one-command stream, rolls back the range and lets a fresh request use it.
void test_reserve_failure_resolves_stream() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::fail_reserve);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(backend_is_clean(eng));

  auto fresh = eng.submit(make_spec({1, 2}, 2));
  CHECK(fresh.has_value());
  if (!fresh) {
    return;
  }
  CHECK(poll_token(eng, fresh.value()).has_value());
  CHECK(poll_token(eng, fresh.value()).has_value());
  CHECK(eng.shutdown(10s).has_value());
}

void test_estimate_failure_is_pre_submit() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::fail_estimate);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(backend_is_clean(eng));
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
  }
  CHECK(eng.shutdown(10s).has_value());
}

// Explicit rejection: the backend proves no work, so rollback is safe and a
// fresh request can use the range.
void test_explicit_rejection_rolls_back() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::submit_no_work);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(backend_is_clean(eng));
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
  }
  CHECK(eng.shutdown(10s).has_value());
}

// A result row with a wrong epoch is an invalid payload: fail the original
// command, suppress output, and stay out of quarantine.
void test_wrong_epoch_payload_fails_closed() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::result_wrong_epoch);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(!EngineAccess::diagnostics(eng).quarantined);
  CHECK(backend_is_clean(eng));
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
  }
  CHECK(eng.shutdown(10s).has_value());
}

void test_stale_generation_payload_fails_closed() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::result_stale_generation);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(!EngineAccess::diagnostics(eng).quarantined);
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

void test_duplicate_result_fails_closed() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::result_duplicate);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(!EngineAccess::diagnostics(eng).quarantined);
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

// A full token ring publishes one slow-reader terminal and keeps the visible
// token; no partial commit and no second terminal.
void test_mailbox_overflow_terminal() {
  auto clock = std::make_shared<ManualClock>();
  RawLimits raw = test_limits();
  raw.mailbox_tokens = 1;
  Rig rig = make_wrapped_engine(clock, raw);
  Engine &eng = *rig.engine;
  // Pause the first step's retire: the first token is already in the ring, so
  // the second step must observe a full mailbox regardless of reader timing.
  rig.barrier->set_pause(MockBarrier::before_retire);
  auto handle = eng.submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(EngineAccess::wait_owner_idle(eng, 5s));
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::slow_reader));
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  CHECK(eng.shutdown(10s).has_value());
}

// A refused close retains the sequence and charge until the retry succeeds.
void test_close_refusal_retries() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::close_refuse_once);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() == 1; }, 5s));
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

// One refused close must not return the replaced source's resident charge; the
// charge travels with the deferred handle and is released only after the worker
// acknowledges. The final prefix's charge is held the same way until its own
// close is acknowledged.
void test_replaced_charge_retained_until_close_ack() {
  const std::uint64_t kHostAllowance = kDefaultHostAllowance;
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::before_retire);
  std::uint64_t first_estimate = 0;
  {
    auto handle = eng.submit(make_spec(
        std::vector<TokenId>(kCanonical.begin(), kCanonical.end()), 2));
    CHECK(handle.has_value());
    if (!handle) {
      return;
    }
    CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
    first_estimate = rig.barrier->last_estimate_resident.load();
    // Arm the second step's estimate barrier so the persistent close refusal
    // is installed before the replaced prefix close is attempted.
    rig.barrier->rearm(MockBarrier::estimate);
    rig.barrier->release(MockBarrier::before_retire);
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(rig.barrier->wait_entered(MockBarrier::estimate, 5s));
    rig.barrier->close_refuse_budget.store(1000);
    rig.barrier->release(MockBarrier::estimate);
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
    CHECK(
        wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
    const std::uint64_t second_estimate =
        rig.barrier->last_estimate_resident.load();
    CHECK(first_estimate > 0 && second_estimate > 0);
    // Both the replaced prefix and the final prefix stay charged while their
    // closes are refused.
    CHECK(total_resident(eng) ==
          kHostAllowance + first_estimate + second_estimate);
    CHECK(EngineAccess::residency(eng).retained_bytes > 0);
  }
  // The client handle is gone, so the slot is recyclable. Admit a zero-output
  // successor to force an owner turn and exercise recycle_terminals; it takes
  // no device charge, so the accounting below stays exact.
  auto successor = eng.submit(make_spec({3}, 0));
  CHECK(successor.has_value());
  if (successor) {
    CHECK(
        poll_terminal(eng, successor.value(), edgellm::EndReason::max_tokens));
  }
  rig.barrier->close_refuse_budget.store(0);
  CHECK(wait_for([&] { return total_resident(eng) == kHostAllowance; }, 5s));
  CHECK(eng.shutdown(10s).has_value());
}

// The total budget charge is exactly the prepaid host metadata allowance plus
// the committed backend estimate. The host allowance is not part of any
// estimate, so subtracting it would under-charge by up to the allowance.
void test_budget_charge_includes_host_allowance() {
  const std::uint64_t kHostAllowance = kDefaultHostAllowance;
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->close_refuse_budget.store(1000);
  CHECK(total_resident(eng) == kHostAllowance);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  const std::uint64_t estimate = rig.barrier->last_estimate_resident.load();
  CHECK(estimate > 0);
  CHECK(total_resident(eng) == kHostAllowance + estimate);
  rig.barrier->close_refuse_budget.store(0);
  CHECK(wait_for([&] { return total_resident(eng) == kHostAllowance; }, 5s));
  CHECK(eng.shutdown(10s).has_value());
}

// The scripted mock's one documented recoverable fault must replay on fresh
// storage even through a test wrapper. The capability travels in the negotiated
// profile, not as a literal backend id.
void test_recoverable_invalid_source_replays() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::result_invalid_source);
  auto handle = eng.submit(
      make_spec(std::vector<TokenId>(kCanonical.begin(), kCanonical.end()), 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  const auto first = poll_token(eng, handle.value());
  const auto second = poll_token(eng, handle.value());
  CHECK(first.has_value() && *first == 258);
  CHECK(second.has_value() && *second == 259);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(EngineAccess::diagnostics(eng).successful_restarts == 1);
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

// A host allowance larger than the application limit fails with a typed
// error and a clean engine destruction, not a null-wake crash.
void test_small_application_limit_fails_typed() {
  BackendRegistry registry = builtins();
  auto limits = edgellm::EngineLimits::from(test_limits());
  CHECK(limits.has_value());
  if (!limits) {
    return;
  }
  auto config = BackendConfig::make(
      std::move(registry), "mock", make_source(), dense_request(),
      /*application_bytes=*/100, 16, std::nullopt);
  CHECK(config.has_value());
  if (!config) {
    return;
  }
  auto engine = EngineAccess::start_backend(std::move(limits).value(),
                                            std::make_shared<ManualClock>(),
                                            std::move(config).value());
  CHECK(!engine.has_value());
  if (!engine) {
    CHECK(engine.error().code() == StatusCode::resource_exhausted);
  }
}

// ---------------------------------------------------------------------------
// T-M2-03.engine: shutdown behind a pending poll.
// ---------------------------------------------------------------------------

void test_shutdown_during_pending() {
  std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::poll);
  auto first = eng.submit(make_spec({1, 2}, 2));
  CHECK(first.has_value());
  if (!first) {
    return;
  }
  const edgellm::RequestId first_id = first.value().id();
  CHECK(rig.barrier->wait_entered(MockBarrier::poll, 5s));

  const Deadline second_deadline = clock->now() + 50ms;
  auto second = eng.submit(make_spec({3}, 2, second_deadline));
  CHECK(second.has_value());
  if (!second) {
    rig.barrier->release(MockBarrier::poll);
    return;
  }
  CHECK(wait_for([&] { return EngineAccess::residency(eng).queued_count == 0; },
                 5s));

  clock->advance(100ms);
  const bool second_request_expired =
      poll_terminal(eng, second.value(), edgellm::EndReason::deadline);
  CHECK(second_request_expired);
  const std::uint32_t dispatches_while_busy =
      EngineAccess::diagnostics(eng).dispatches_while_busy;
  CHECK(dispatches_while_busy == 0);

  StatusCode shutdown_status = StatusCode::ok;
  if (auto first_shutdown = eng.shutdown(100ms); !first_shutdown) {
    shutdown_status = first_shutdown.error().code();
  }
  const std::uint32_t live_leases =
      EngineAccess::residency(eng).outstanding_leases;

  rig.barrier->release(MockBarrier::poll);
  const bool retry_shutdown_ok = eng.shutdown(10s).has_value();
  const std::uint32_t live_after_drain =
      EngineAccess::residency(eng).outstanding_leases;
  const std::uint32_t duplicate_terminals =
      EngineAccess::diagnostics(eng).duplicate_terminals;
  (void)first_id;

  CHECK(shutdown_status == StatusCode::timeout && live_leases == 1);
  CHECK(second_request_expired && dispatches_while_busy == 0);
  CHECK(retry_shutdown_ok && live_after_drain == 0 && duplicate_terminals == 0);
}

// ---------------------------------------------------------------------------
// T-M2-03.quarantine
// ---------------------------------------------------------------------------

void finish_quarantine(Engine &eng, MockBarrier &barrier) {
  barrier.teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  // Verify physical cleanup independently against backend telemetry captured
  // on the worker thread before session release.
  CHECK(final_telemetry_clean(eng));
  CHECK(barrier_telemetry_clean(barrier));
  if (g_trace != nullptr) {
    auto record = make_trace_record(eng, TraceIdentity{}, 0, "aborted", 0, 0,
                                    "verified_teardown");
    if (auto telemetry = EngineAccess::final_backend_telemetry(eng)) {
      record.live_plans = telemetry.value().live_plans;
      record.live_events = telemetry.value().live_events;
      record.live_results = telemetry.value().live_results;
      record.live_reservations = telemetry.value().live_reservations;
      record.live_sequences = telemetry.value().live_sequences;
    }
    trace_observe(std::move(record));
  }
}

void check_ambiguous_quarantine(Engine &eng, MockBarrier &barrier,
                                const RequestHandle &handle,
                                bool allow_resource_exhausted = false,
                                PlanReleaseTracker *tracker = nullptr) {
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  // Both sequences stay live: the source owned by the request and the private
  // destination the worker wrote.
  const ellm_telemetry telemetry = backend_telemetry(eng);
  if (g_trace != nullptr) {
    const TraceIdentity identity = identity_for(handle);
    auto record =
        make_trace_record(eng, identity, identity.dispatch_epoch, "quarantined",
                          identity.dispatch_cursor_before,
                          identity.dispatch_cursor_after, "ambiguous");
    record.live_plans = telemetry.live_plans;
    record.live_events = telemetry.live_events;
    record.live_results = telemetry.live_results;
    record.live_reservations = telemetry.live_reservations;
    record.live_sequences = telemetry.live_sequences;
    trace_observe(std::move(record));
  }
  CHECK(telemetry.live_sequences == 2);
  if (tracker != nullptr) {
    CHECK(tracker->releases.load() == 0 && tracker->unmatched.load() == 0);
  }
  auto rejected = eng.submit(make_spec({4}, 1));
  CHECK(!rejected.has_value());
  if (!rejected) {
    const bool strict =
        rejected.error().code() == StatusCode::device_lost ||
        rejected.error().code() == StatusCode::internal_invariant;
    // Only the injected host-side bad_alloc quarantines with resource
    // exhaustion; every other scenario keeps the stricter expectation.
    CHECK(strict ||
          (allow_resource_exhausted &&
           rejected.error().code() == StatusCode::resource_exhausted));
  }
  CHECK(EngineAccess::residency(eng).retained_bytes > 0);
  finish_quarantine(eng, barrier);
  if (tracker != nullptr) {
    CHECK(tracker->releases.load() == 1 && tracker->unmatched.load() == 0);
  }
}

void test_event_lost_after_write() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::drop_event_after_accept);
  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  auto waiting = eng.submit(make_spec({3}, 2));
  CHECK(waiting.has_value());

  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  if (g_trace != nullptr) {
    const TraceIdentity identity = identity_for(live.value());
    const ellm_telemetry telemetry = backend_telemetry(eng);
    auto record =
        make_trace_record(eng, identity, identity.dispatch_epoch, "quarantined",
                          identity.dispatch_cursor_before,
                          identity.dispatch_cursor_after, "event_lost");
    record.live_plans = telemetry.live_plans;
    record.live_events = telemetry.live_events;
    record.live_results = telemetry.live_results;
    record.live_reservations = telemetry.live_reservations;
    record.live_sequences = telemetry.live_sequences;
    trace_observe(std::move(record));
  }

  auto rejected = eng.submit(make_spec({4}, 1));
  const bool new_submit_accepted = rejected.has_value();
  const std::uint32_t queued_dispatches =
      EngineAccess::diagnostics(eng).dispatches_while_busy;
  const std::uint64_t quarantined_bytes =
      EngineAccess::residency(eng).retained_bytes;
  CHECK(!new_submit_accepted && queued_dispatches == 0 &&
        quarantined_bytes > 0);

  auto plain = EngineAccess::plain_drain(eng);
  const bool plain_drain_did_not_release = plain.has_value() && !plain.value();
  CHECK(plain_drain_did_not_release);

  rig.barrier->teardown_mode.store(2);
  (void)eng.shutdown(100ms);
  const std::uint32_t leases_after_failed =
      EngineAccess::residency(eng).outstanding_leases;
  const bool failed_teardown_did_not_release = leases_after_failed == 1;
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);

  rig.barrier->teardown_mode.store(1);
  const bool retry_shutdown_ok = eng.shutdown(10s).has_value();
  const std::uint32_t leases_after_proof =
      EngineAccess::residency(eng).outstanding_leases;
  const int releases_after_proof =
      (leases_after_failed == 1 && leases_after_proof == 0) ? 1 : 0;
  const int successful_restarts =
      static_cast<int>(EngineAccess::diagnostics(eng).successful_restarts);
  const std::uint64_t retained_after_proof =
      EngineAccess::residency(eng).retained_bytes;
  const bool metadata_released =
      tracker.releases.load() == 1 && tracker.unmatched.load() == 0;

  CHECK(plain_drain_did_not_release && failed_teardown_did_not_release);
  CHECK(releases_after_proof == 1 && successful_restarts == 0);
  CHECK(retry_shutdown_ok && retained_after_proof == 0);
  CHECK(metadata_released && final_telemetry_clean(eng));
}

void test_exception_after_acceptance_quarantines() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::submit_exception_after_accept);
  auto live = eng.submit(make_spec({1, 2}, 1));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  check_ambiguous_quarantine(eng, *rig.barrier, live.value(), false, &tracker);
}

void throw_bad_alloc_on_worker() { throw std::bad_alloc(); }

// A worker-level exception after acceptance is unclassified: the owner cannot
// prove the write did not land, so both roots and charges stay and admission
// closes. Regression for the lease left live on a non-`fenced` reply.
void test_post_accept_worker_exception_quarantines() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  edgellm::execution::set_host_fault_hook_for_test(&throw_bad_alloc_on_worker);
  auto live = eng.submit(make_spec({1, 2}, 1));
  CHECK(live.has_value());
  if (!live) {
    edgellm::execution::set_host_fault_hook_for_test(nullptr);
    return;
  }
  check_ambiguous_quarantine(eng, *rig.barrier, live.value(),
                             /*allow_resource_exhausted=*/true, &tracker);
  edgellm::execution::set_host_fault_hook_for_test(nullptr);
}

void test_foreign_event_quarantines() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::submit_foreign_event);
  auto live = eng.submit(make_spec({1, 2}, 1));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  check_ambiguous_quarantine(eng, *rig.barrier, live.value(), false, &tracker);
}

// A stale event from a prior command's generation is unproven live identity:
// quarantine, never a mutation of the successor.
void test_stale_event_from_prior_generation() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;

  auto first = eng.submit(make_spec({1, 2}, 1));
  CHECK(first.has_value());
  if (!first) {
    return;
  }
  CHECK(poll_token(eng, first.value()).has_value());
  CHECK(poll_terminal(eng, first.value(), edgellm::EndReason::max_tokens));
  CHECK(rig.barrier->prior_event.load() != ELLM_HANDLE_INVALID);

  rig.barrier->fault.store(MockBarrier::submit_stale_event);
  auto second = eng.submit(make_spec({3, 4}, 1));
  CHECK(second.has_value());
  if (!second) {
    return;
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
  // The successor's own result was never published; only a failure terminal
  // is visible and the first request's output is unchanged.
  const bool second_failed =
      poll_terminal(eng, second.value(), edgellm::EndReason::failed);
  CHECK(second_failed);
  finish_quarantine(eng, *rig.barrier);
}

void test_device_loss_quarantines() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::poll_device_lost);
  auto live = eng.submit(make_spec({1, 2}, 1));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  CHECK(EngineAccess::diagnostics(eng).quarantine_status ==
        StatusCode::device_lost);
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);
  auto rejected = eng.submit(make_spec({4}, 1));
  CHECK(!rejected.has_value());
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::device_lost);
  }
  CHECK(EngineAccess::diagnostics(eng).successful_restarts == 0);
  finish_quarantine(eng, *rig.barrier);
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
}

// A completed operation error with no result proves a failed step; there is no
// publication and no dangling transfer record.
// A completed operation error whose status channel reports device loss must
// quarantine exactly like a failed poll call: admission closes with
// device_lost, queued dispatches stop, and no token is published.
void test_completion_error_device_lost_quarantines() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::completion_error_device_lost);
  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  auto waiting = eng.submit(make_spec({3}, 2));
  CHECK(waiting.has_value());
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  CHECK(EngineAccess::diagnostics(eng).quarantine_status ==
        StatusCode::device_lost);
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);
  auto rejected = eng.submit(make_spec({4}, 1));
  CHECK(!rejected.has_value());
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::device_lost);
  }
  CHECK(EngineAccess::diagnostics(eng).dispatches_while_busy == 0);
  CHECK(EngineAccess::diagnostics(eng).successful_restarts == 0);
  CHECK(poll_terminal(eng, live.value(), edgellm::EndReason::failed));
  if (waiting) {
    CHECK(poll_terminal(eng, waiting.value(), edgellm::EndReason::failed));
  }
  CHECK(EngineAccess::residency(eng).retained_bytes > 0);
  finish_quarantine(eng, *rig.barrier);
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
}

// Fatal device loss reported by either readback callback (result row read or
// selection/logits read) must preserve device_lost, quarantine, reject new
// work, stop queued dispatch and never restart.
void test_readback_device_lost_quarantines(int fault, const char *label) {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(fault);
  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  auto waiting = eng.submit(make_spec({3}, 2));
  CHECK(waiting.has_value());
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  CHECK(EngineAccess::diagnostics(eng).quarantine_status ==
        StatusCode::device_lost);
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);
  auto rejected = eng.submit(make_spec({4}, 1));
  CHECK(!rejected.has_value());
  if (!rejected) {
    CHECK(rejected.error().code() == StatusCode::device_lost);
  }
  CHECK(EngineAccess::diagnostics(eng).dispatches_while_busy == 0);
  CHECK(EngineAccess::diagnostics(eng).successful_restarts == 0);
  CHECK(poll_terminal(eng, live.value(), edgellm::EndReason::failed));
  if (waiting) {
    CHECK(poll_terminal(eng, waiting.value(), edgellm::EndReason::failed));
  }
  CHECK(EngineAccess::residency(eng).retained_bytes > 0);
  (void)label;
  finish_quarantine(eng, *rig.barrier);
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
}

void test_completed_error_without_result() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::completion_error_no_result);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(!EngineAccess::diagnostics(eng).quarantined);
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

void test_partial_write_fails_closed() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::result_io_error_partial);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(backend_is_clean(eng));
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
  }
  CHECK(eng.shutdown(10s).has_value());
}

void test_invalid_source_fails_closed() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  // The first invalid source is the one recoverable fault and replays; the
  // replay's repeated invalidation is fatal and fails closed.
  rig.barrier->fault.store(MockBarrier::result_invalid_source_always);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

void test_read_failure_no_publication() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::read_error);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

void test_sample_failure_no_publication() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::read_nan_logits);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
}

// ---------------------------------------------------------------------------
// Review regression: live controls, grants, cleanup and long-pending fences
// ---------------------------------------------------------------------------

struct EngineSamplerHook {
  Engine *engine = nullptr;
  RequestId id = 0;
  ManualClock *clock = nullptr;
  int mode = 0; // 1 = cancel via engine, 2 = advance clock past deadline
};

EngineSamplerHook *g_engine_sampler_hook = nullptr;

void run_engine_sampler_hook() noexcept {
  if (g_engine_sampler_hook == nullptr) {
    return;
  }
  if (g_engine_sampler_hook->mode == 1 &&
      g_engine_sampler_hook->engine != nullptr) {
    g_engine_sampler_hook->engine->cancel(g_engine_sampler_hook->id);
  } else if (g_engine_sampler_hook->mode == 2 &&
             g_engine_sampler_hook->clock != nullptr) {
    g_engine_sampler_hook->clock->advance(std::chrono::seconds(5));
  }
}

void test_cancel_before_transfer_blocks_submit() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::prepare);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::prepare, 5s));
  eng.cancel(handle.value().id());
  // Release immediately after recording the control: the worker's serialized
  // prepared-to-submit decision must still see the cancellation.
  rig.barrier->release(MockBarrier::prepare);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::cancelled));
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
  CHECK(barrier_telemetry_clean(*rig.barrier));
}

void test_deadline_before_transfer_blocks_submit() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::prepare);
  const Deadline deadline = clock->now() + 50ms;
  auto handle = eng.submit(make_spec({1, 2}, 1, deadline));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::prepare, 5s));
  clock->advance(100ms);
  rig.barrier->release(MockBarrier::prepare);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::deadline));
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

void test_shutdown_before_transfer_blocks_submit() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::prepare);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::prepare, 5s));
  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::shutdown));
  rig.barrier->release(MockBarrier::prepare);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(final_telemetry_clean(eng));
}

void test_live_control_after_sampling_engine(bool deadline_mode) {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::estimate);
  auto handle =
      eng.submit(make_spec({1, 2}, 1, clock->now() + std::chrono::seconds(1)));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::estimate, 5s));
  EngineSamplerHook hook;
  hook.engine = &eng;
  hook.id = handle.value().id();
  hook.clock = clock.get();
  hook.mode = deadline_mode ? 2 : 1;
  g_engine_sampler_hook = &hook;
  edgellm::execution::set_post_sampler_hook_for_test(&run_engine_sampler_hook);
  rig.barrier->release(MockBarrier::estimate);

  CHECK(poll_terminal(eng, handle.value(),
                      deadline_mode ? edgellm::EndReason::deadline
                                    : edgellm::EndReason::cancelled));
  edgellm::execution::set_post_sampler_hook_for_test(nullptr);
  g_engine_sampler_hook = nullptr;
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  CHECK(EngineAccess::wait_owner_idle(eng, 5s));
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

void test_estimate_growth_rejected_before_reserve() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->grow_second_estimate.store(true);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(rig.barrier->estimate_calls.load() >= 2);
  CHECK(rig.barrier->reserve_calls.load() == 0);
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  CHECK(backend_is_clean(eng));
  rig.barrier->grow_second_estimate.store(false);
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
    CHECK(poll_terminal(eng, fresh.value(), edgellm::EndReason::max_tokens));
  }
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

// A staged batch whose estimate exceeds the application limit is refused by
// the owner before any physical reserve or submit; the worker's owned metadata
// must be released before the next request is admitted.
void test_staged_budget_rejection() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->inflate_first_estimate.store(true);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(EngineAccess::wait_owner_idle(eng, 5s));
  // The rejected batch's metadata is released before the successor starts;
  // nothing was physically reserved or submitted.
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
  CHECK(rig.barrier->reserve_calls.load() == 0);
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
    CHECK(poll_terminal(eng, fresh.value(), edgellm::EndReason::max_tokens));
  }
  CHECK(EngineAccess::wait_owner_idle(eng, 5s));
  CHECK(tracker.releases.load() == 2 && tracker.unmatched.load() == 0);
  CHECK(rig.barrier->reserve_calls.load() == 1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

void test_mailbox_overflow_retains_candidate_charge() {
  auto clock = std::make_shared<ManualClock>();
  RawLimits raw = test_limits();
  raw.mailbox_tokens = 1;
  const std::uint64_t kStartup = host_baseline_bytes(raw, 16) + kMockLoadBytes;
  Rig rig = make_wrapped_engine(clock, raw);
  Engine &eng = *rig.engine;
  EngineAccess::set_record_transitions(eng, true);
  rig.barrier->set_pause(MockBarrier::before_retire);
  auto handle = eng.submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
  // Arm the second step's estimate barrier, let the first source close succeed,
  // then install the persistent refusal before the overflow step commits.
  rig.barrier->rearm(MockBarrier::estimate);
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(rig.barrier->wait_entered(MockBarrier::estimate, 5s));
  rig.barrier->close_refuse_budget.store(1000);
  rig.barrier->release(MockBarrier::estimate);
  CHECK(wait_for(
      [&] {
        for (const auto &record : EngineAccess::take_transitions(eng)) {
          if (record.action == edgellm::ActionKind::Overflow) {
            return true;
          }
        }
        return false;
      },
      5s));
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::slow_reader));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  // The discarded overflow candidate's 768 bytes stay charged through the
  // refused close, together with the source prefix's 512 bytes.
  const std::uint64_t expected =
      kStartup + estimate_bytes(2) + estimate_bytes(3);
  CHECK(total_resident(eng) == expected);
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  rig.barrier->close_refuse_budget.store(0);
  CHECK(wait_for([&] { return total_resident(eng) == kStartup; }, 5s));
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

void test_shutdown_sequence_close_refusal_retries() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->close_refuse_budget.store(1000);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  CHECK(total_resident(eng) == kDefaultHostAllowance + estimate_bytes(2));
  CHECK(EngineAccess::residency(eng).retained_bytes == estimate_bytes(2));
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  rig.barrier->close_refuse_budget.store(0);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(final_telemetry_clean(eng));
}

void test_result_close_refusal_blocks_reuse_and_shutdown() {
  auto clock = std::make_shared<ManualClock>();
  {
    Rig rig = make_wrapped_engine(clock);
    Engine &eng = *rig.engine;
    rig.barrier->result_refuse_budget.store(1000);
    auto handle = eng.submit(make_spec({1, 2}, 2));
    CHECK(handle.has_value());
    if (!handle) {
      return;
    }
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(
        wait_for([&] { return rig.barrier->result_refusals.load() >= 1; }, 5s));
    // Cleanup is refused; no second step may dispatch or reuse the range.
    auto blocked = eng.poll(handle.value(), 100ms);
    CHECK(!blocked.has_value());
    if (!blocked) {
      CHECK(blocked.error().code() == StatusCode::timeout);
    }
    CHECK(!EngineAccess::diagnostics(eng).quarantined);
    // The unreleased logits buffer stays charged as a resident EXECUTION
    // allocation until the worker reports its physical release.
    const std::uint64_t held =
        kDefaultHostAllowance + estimate_bytes(2) + kMockLogitsBytes;
    CHECK(wait_for([&] { return total_resident(eng) == held; }, 5s));
    {
      const edgellm::LedgerSnapshot snapshot =
          EngineAccess::ledger_snapshot(eng);
      CHECK(snapshot.resident == held);
      CHECK(snapshot.pending == 0 && snapshot.retiring == 0);
      CHECK(snapshot.class_resident_bytes[static_cast<std::size_t>(
                edgellm::AllocationClass::execution)] == kMockLogitsBytes);
    }
    rig.barrier->result_refuse_budget.store(0);
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
    CHECK(wait_for([&] { return total_resident(eng) == kDefaultHostAllowance; },
                   5s));
    CHECK(eng.shutdown(10s).has_value());
    CHECK(final_telemetry_clean(eng));
  }
  {
    // Refusing the result close through shutdown must return timeout, retain
    // the source sequence and both charges, and complete on retry.
    Rig rig = make_wrapped_engine(clock);
    Engine &eng = *rig.engine;
    rig.barrier->result_refuse_budget.store(1000);
    auto handle = eng.submit(make_spec({1, 2}, 1));
    CHECK(handle.has_value());
    if (!handle) {
      return;
    }
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
    CHECK(
        wait_for([&] { return rig.barrier->result_refusals.load() >= 1; }, 5s));
    auto first = eng.shutdown(100ms);
    CHECK(!first.has_value());
    if (!first) {
      CHECK(first.error().code() == StatusCode::timeout);
    }
    CHECK(EngineAccess::residency(eng).retained_bytes ==
          estimate_bytes(2) + kMockLogitsBytes);
    const edgellm::LedgerSnapshot held = EngineAccess::ledger_snapshot(eng);
    CHECK(held.resident ==
          kDefaultHostAllowance + estimate_bytes(2) + kMockLogitsBytes);
    CHECK(held.pending == 0 && held.retiring == 0);
    CHECK(held.class_resident_bytes[static_cast<std::size_t>(
              edgellm::AllocationClass::execution)] == kMockLogitsBytes);
    rig.barrier->result_refuse_budget.store(0);
    CHECK(eng.shutdown(10s).has_value());
    const edgellm::LedgerSnapshot released = EngineAccess::ledger_snapshot(eng);
    CHECK(released.resident == kDefaultHostBaseline);
    CHECK(released.pending == 0 && released.retiring == 0);
    CHECK(released.class_resident_bytes[static_cast<std::size_t>(
              edgellm::AllocationClass::execution)] == 0);
    CHECK(final_telemetry_clean(eng));
  }
}

void test_prepare_failure_unwinds() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::fail_prepare);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(rig.barrier->reserve_calls.load() == 1);
  CHECK(rig.barrier->submit_calls.load() == 0);
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  CHECK(backend_is_clean(eng));
  auto fresh = eng.submit(make_spec({1, 2}, 1));
  CHECK(fresh.has_value());
  if (fresh) {
    CHECK(poll_token(eng, fresh.value()).has_value());
    CHECK(poll_terminal(eng, fresh.value(), edgellm::EndReason::max_tokens));
  }
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

// Sequence close refusal reported as IO_ERROR or INVALID_ARGUMENT is still a
// refusal: the physical sequence and its resident charge stay owned until the
// close succeeds, dispatch is blocked, and shutdown times out in the meantime.
void test_sequence_close_refusal_status_retained(ellm_status status) {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->close_refuse_status.store(status);
  rig.barrier->close_refuse_budget.store(1000);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  CHECK(total_resident(eng) == kDefaultHostAllowance + estimate_bytes(2));
  CHECK(EngineAccess::residency(eng).retained_bytes == estimate_bytes(2));
  auto first_shutdown = eng.shutdown(100ms);
  CHECK(!first_shutdown.has_value());
  if (!first_shutdown) {
    CHECK(first_shutdown.error().code() == StatusCode::timeout);
  }
  CHECK(total_resident(eng) == kDefaultHostAllowance + estimate_bytes(2));
  CHECK(EngineAccess::residency(eng).retained_bytes == estimate_bytes(2));
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  rig.barrier->close_refuse_budget.store(0);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(final_telemetry_clean(eng));
  CHECK(barrier_telemetry_clean(*rig.barrier));
}

// With a refused displaced-source close, no next step may be claimed until the
// retirement resolves; the second requested token must not arrive early.
void test_unresolved_retirement_blocks_next_claim() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->close_refuse_budget.store(1000);
  auto handle = eng.submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  auto blocked = eng.poll(handle.value(), 100ms);
  CHECK(!blocked.has_value());
  if (!blocked) {
    CHECK(blocked.error().code() == StatusCode::timeout);
  }
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(total_resident(eng) == kDefaultHostAllowance + estimate_bytes(2));
  rig.barrier->close_refuse_budget.store(0);
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(final_telemetry_clean(eng));
}

// Failed prepare retains its candidate reservation charge while worker cleanup
// is refused, and releases it only after the close succeeds.
void test_failed_prepare_retains_charge_until_cleanup() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::fail_prepare);
  rig.barrier->close_refuse_budget.store(1000);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  CHECK(rig.barrier->reserve_calls.load() == 1);
  CHECK(rig.barrier->submit_calls.load() == 0);
  // Failed prepare materialized no resident allocation: the unused balance is
  // refunded once even though pinned children await cleanup.
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  rig.barrier->close_refuse_budget.store(0);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(final_telemetry_clean(eng));
}

// A pre-submit abort whose unsubmitted cleanup is refused keeps its charge
// until the retained candidate close succeeds.
void test_abort_cleanup_refusal_retains_charge() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::prepare);
  rig.barrier->close_refuse_budget.store(1000);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::prepare, 5s));
  eng.cancel(handle.value().id());
  rig.barrier->release(MockBarrier::prepare);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::cancelled));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  CHECK(rig.barrier->submit_calls.load() == 0);
  // Pre-submit cancel materialized no KV root: the unused balance is refunded
  // once and only the pinned children wait for cleanup.
  CHECK(total_resident(eng) == kDefaultHostAllowance);
  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  rig.barrier->close_refuse_budget.store(0);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(final_telemetry_clean(eng));
}

// A completed error with no result keeps the worker-pinned 512-byte candidate
// charge until cleanup succeeds instead of returning it at the abort.
void test_no_result_abort_retains_candidate_charge() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::completion_error_no_result);
  rig.barrier->close_refuse_budget.store(1000);
  auto bad = eng.submit(make_spec({1, 2}, 1));
  CHECK(bad.has_value());
  if (!bad) {
    return;
  }
  CHECK(poll_terminal(eng, bad.value(), edgellm::EndReason::failed));
  CHECK(wait_for([&] { return rig.barrier->close_refusals.load() >= 1; }, 5s));
  CHECK(total_resident(eng) == kDefaultHostAllowance + estimate_bytes(2));
  CHECK(EngineAccess::residency(eng).retained_bytes == estimate_bytes(2));
  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  rig.barrier->close_refuse_budget.store(0);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(final_telemetry_clean(eng));
}

// A quarantined command keeps the full grant (resident, peak, margin and the
// writer slot) until verified teardown; plain drain and failed teardown change
// nothing.
void test_quarantine_preserves_peak() {
  constexpr std::uint64_t kMargin = 4;
  constexpr std::uint64_t kCandidate = 512;
  constexpr std::uint64_t kScratch = (260 + 2 * 32) * 4;
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->estimate_margin.store(kMargin);
  rig.barrier->fault.store(MockBarrier::drop_event_after_accept);
  rig.barrier->set_pause(MockBarrier::submit_after);
  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::submit_after, 5s));
  const auto check_held = [&] {
    CHECK(total_resident(eng) == kDefaultHostAllowance + kCandidate);
    CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == kScratch + kMargin);
    CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  };
  check_held();
  rig.barrier->release(MockBarrier::submit_after);
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  check_held();
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);

  auto plain = EngineAccess::plain_drain(eng);
  CHECK(plain.has_value() && !plain.value());
  check_held();

  rig.barrier->teardown_mode.store(0);
  (void)eng.shutdown(100ms);
  check_held();

  rig.barrier->teardown_mode.store(2);
  (void)eng.shutdown(100ms);
  check_held();
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);

  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == 0);
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
  CHECK(final_telemetry_clean(eng));
}

// Device loss after the first committed token retains both the committed
// prefix and the quarantined candidate's full grant until verified teardown.
void test_quarantine_after_first_token() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->poll_device_lost_after_submits.store(2);
  rig.barrier->fault.store(MockBarrier::poll_device_lost);
  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  CHECK(poll_token(eng, live.value()).has_value());
  CHECK(poll_terminal(eng, live.value(), edgellm::EndReason::failed));
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  CHECK(EngineAccess::diagnostics(eng).successful_restarts == 0);
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  const std::uint32_t submits_at_quarantine = rig.barrier->submit_calls.load();
  CHECK(submits_at_quarantine == 2);
  auto rejected = eng.submit(make_spec({4}, 1));
  CHECK(!rejected.has_value());
  CHECK(rig.barrier->submit_calls.load() == submits_at_quarantine);

  const auto check_held = [&] {
    CHECK(total_resident(eng) ==
          kDefaultHostAllowance + estimate_bytes(2) + estimate_bytes(3));
    CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == (260 + 32) * 4);
    CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  };
  check_held();
  auto plain = EngineAccess::plain_drain(eng);
  CHECK(plain.has_value() && !plain.value());
  check_held();
  rig.barrier->teardown_mode.store(0);
  (void)eng.shutdown(100ms);
  check_held();

  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == 0);
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(final_telemetry_clean(eng));
}

// A reply whose event is lost after a successful readback leaves the returned
// candidate and plan owned by the quarantine hold; neither may be closed until
// verified teardown.
void test_returned_candidate_without_event() {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(MockBarrier::none);
  const auto clear_reply_event =
      [](edgellm::execution::FencedReply &reply) noexcept {
        reply.event = edgellm::execution::EventHandle{};
        if (reply.candidate && *reply.candidate && g_barrier != nullptr) {
          g_barrier->tracked_candidate_handle.store(reply.candidate->get());
        }
      };
  edgellm::execution::set_reply_hook_for_test(clear_reply_event);
  auto live = eng.submit(make_spec({1, 2}, 1));
  CHECK(live.has_value());
  if (!live) {
    edgellm::execution::set_reply_hook_for_test(nullptr);
    return;
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  const auto no_early_release = [&] {
    CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);
    CHECK(rig.barrier->candidate_close_attempts.load() == 0);
  };
  no_early_release();

  auto plain = EngineAccess::plain_drain(eng);
  CHECK(plain.has_value() && !plain.value());
  no_early_release();
  rig.barrier->teardown_mode.store(2);
  (void)eng.shutdown(100ms);
  no_early_release();

  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  edgellm::execution::set_reply_hook_for_test(nullptr);
  CHECK(tracker.releases.load() == 1 && tracker.unmatched.load() == 0);
  CHECK(rig.barrier->candidate_close_attempts.load() >= 1);
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == 0);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(final_telemetry_clean(eng));
}

void test_long_pending_without_cancel() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->pending_polls.store(2001);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value(), 10s).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(!EngineAccess::diagnostics(eng).quarantined);
  CHECK(EngineAccess::diagnostics(eng).successful_restarts == 0);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(final_telemetry_clean(eng));
}

void test_long_pending_with_cancel() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->pending_polls.store(2001);
  auto handle = eng.submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(wait_for([&] { return rig.barrier->poll_calls.load() >= 1; }, 5s));
  eng.cancel(handle.value().id());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::cancelled));
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  CHECK(total_resident(eng) > kDefaultHostAllowance);
  auto first_shutdown = eng.shutdown(100ms);
  CHECK(!first_shutdown.has_value());
  if (!first_shutdown) {
    CHECK(first_shutdown.error().code() == StatusCode::timeout);
  }
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  CHECK(final_telemetry_clean(eng));
}

enum class InflightControl {
  cancel,
  repeated_cancel,
  deadline,
  detach,
  shutdown
};

void run_inflight_control_through_poll_timeout(InflightControl kind) {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::poll);
  rig.barrier->set_pause(MockBarrier::poll_after_timeout);
  rig.barrier->timeout_polls.store(2);
  EngineAccess::set_record_transitions(eng, true);
  const Deadline deadline =
      kind == InflightControl::deadline ? clock->now() + 50ms : Deadline::max();
  auto handle = eng.submit(make_spec({1, 2}, 2, deadline));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(rig.barrier->wait_entered(MockBarrier::poll, 5s));
  const std::uint64_t charged_at_inflight = total_resident(eng);
  const std::uint64_t peak_at_inflight =
      EngineAccess::budget_reserved_peak_bytes(eng);
  CHECK(charged_at_inflight > kDefaultHostAllowance);
  CHECK(peak_at_inflight > 0);
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);

  const RequestId id = handle.value().id();
  bool terminal_polled = false;
  std::vector<edgellm::TransitionRecord> consumed_transitions;
  if (kind == InflightControl::cancel) {
    eng.cancel(id);
    terminal_polled =
        poll_terminal(eng, handle.value(), edgellm::EndReason::cancelled);
  } else if (kind == InflightControl::repeated_cancel) {
    eng.cancel(id);
    eng.cancel(id);
    terminal_polled =
        poll_terminal(eng, handle.value(), edgellm::EndReason::cancelled);
  } else if (kind == InflightControl::deadline) {
    clock->advance(100ms);
    terminal_polled =
        poll_terminal(eng, handle.value(), edgellm::EndReason::deadline);
  } else if (kind == InflightControl::detach) {
    handle.value().reset();
    CHECK(wait_for(
        [&] {
          auto now = EngineAccess::take_transitions(eng);
          consumed_transitions.insert(consumed_transitions.end(), now.begin(),
                                      now.end());
          return !consumed_transitions.empty();
        },
        5s));
  } else {
    auto first = eng.shutdown(100ms);
    CHECK(!first.has_value());
    if (!first) {
      CHECK(first.error().code() == StatusCode::timeout);
    }
    terminal_polled =
        poll_terminal(eng, handle.value(), edgellm::EndReason::shutdown);
  }

  if (kind != InflightControl::detach) {
    CHECK(terminal_polled);
  }
  rig.barrier->release(MockBarrier::poll);
  CHECK(rig.barrier->wait_entered(MockBarrier::poll_after_timeout, 5s));
  CHECK(rig.barrier->timeouts_returned.load() == 2);
  CHECK(rig.barrier->poll_calls.load() >= 3);
  // After real call-status TIMEOUTs and before the matching fence, the lease,
  // charge and held peak stay unchanged.
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  CHECK(total_resident(eng) == charged_at_inflight);
  CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == peak_at_inflight);
  rig.barrier->release(MockBarrier::poll_after_timeout);
  if (kind != InflightControl::shutdown) {
    CHECK(EngineAccess::wait_owner_idle(eng, 5s));
  }
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(EngineAccess::residency(eng).retained_bytes == 0);
  CHECK(total_resident(eng) == kDefaultHostBaseline);
  CHECK(EngineAccess::budget_reserved_peak_bytes(eng) == 0);
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  {
    // Exactly one control terminal publication (the InFlight -> Draining
    // transition) and one lease release (the fenced Draining -> Cancelled
    // transition); no token publication (Progress) was recorded.
    std::vector<edgellm::TransitionRecord> records =
        std::move(consumed_transitions);
    auto tail = EngineAccess::take_transitions(eng);
    records.insert(records.end(), tail.begin(), tail.end());
    const edgellm::ActionKind expected_control =
        kind == InflightControl::deadline   ? edgellm::ActionKind::Deadline
        : kind == InflightControl::shutdown ? edgellm::ActionKind::Shutdown
                                            : edgellm::ActionKind::Cancel;
    std::uint32_t controls = 0;
    std::uint32_t fences = 0;
    std::uint32_t progress = 0;
    for (const auto &record : records) {
      if (record.action == expected_control &&
          record.from == edgellm::Phase::InFlight &&
          record.to == edgellm::Phase::Draining) {
        ++controls;
      }
      if (record.action == edgellm::ActionKind::Fence &&
          record.from == edgellm::Phase::Draining &&
          record.to == edgellm::Phase::Cancelled) {
        ++fences;
      }
      if (record.action == edgellm::ActionKind::Progress ||
          record.action == edgellm::ActionKind::LastStep) {
        ++progress;
      }
    }
    CHECK(controls == 1 && fences == 1 && progress == 0);
  }
  CHECK(final_telemetry_clean(eng));
}

void test_session_owned_by_worker_thread() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(eng.shutdown(10s).has_value());
  std::lock_guard<std::mutex> lock(rig.barrier->thread_mutex);
  CHECK(rig.barrier->open_thread.has_value());
  CHECK(rig.barrier->exec_thread.has_value());
  CHECK(rig.barrier->cleanup_thread.has_value());
  if (rig.barrier->open_thread && rig.barrier->exec_thread &&
      rig.barrier->cleanup_thread) {
    CHECK(rig.barrier->open_thread.value() == rig.barrier->exec_thread.value());
    CHECK(rig.barrier->open_thread.value() ==
          rig.barrier->cleanup_thread.value());
    CHECK(rig.barrier->open_thread.value() != std::this_thread::get_id());
  }
  CHECK(!rig.barrier->release_off_owner_thread);
  CHECK(barrier_telemetry_clean(*rig.barrier));
  CHECK(final_telemetry_clean(eng));
}

void test_legacy_profile_rejected_at_negotiation() {
  auto clock = std::make_shared<ManualClock>();
  BackendRegistry registry = builtins();
  auto barrier = std::make_unique<MockBarrier>();
  CHECK(register_wrapped_mock(registry, *barrier, "mock_legacy", true)
            .has_value());
  auto limits = edgellm::EngineLimits::from(test_limits());
  CHECK(limits.has_value());
  if (!limits) {
    return;
  }
  auto config = BackendConfig::make(
      std::move(registry), "mock_legacy", make_source(), dense_request(),
      /*application_bytes=*/std::uint64_t{1} << 26, 16, std::nullopt);
  CHECK(config.has_value());
  if (!config) {
    return;
  }
  auto engine = EngineAccess::start_backend(std::move(limits).value(), clock,
                                            std::move(config).value());
  CHECK(!engine.has_value());
  if (!engine) {
    CHECK(engine.error().code() == StatusCode::unsupported_capability);
  }
  CHECK(barrier->reserve_calls.load() == 0);
  CHECK(barrier->submit_calls.load() == 0);
  CHECK(barrier->estimate_calls.load() == 0);
  CHECK(!barrier->release_off_owner_thread);
}

void check_destruction_without_proof(int fault, int teardown_mode) {
  auto clock = std::make_shared<ManualClock>();
  PlanReleaseTracker tracker;
  PlanReleaseScope scope(tracker);
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fault.store(fault);
  rig.barrier->teardown_mode.store(teardown_mode);
  auto live = eng.submit(make_spec({1, 2}, 1));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  CHECK(EngineAccess::residency(eng).outstanding_leases == 1);
  CHECK(EngineAccess::residency(eng).retained_bytes > 0);
  const std::uint32_t successes_before = rig.barrier->release_ok.load();
  rig.engine.reset();
  // Without proof no release may succeed; forced destruction keeps the
  // quarantined owners, batch metadata and borrowed storage alive and must not
  // hang.
  CHECK(rig.barrier->release_ok.load() == successes_before);
  CHECK(tracker.releases.load() == 0 && tracker.unmatched.load() == 0);
  {
    std::lock_guard<std::mutex> lock(rig.barrier->telemetry_mutex);
    CHECK(rig.barrier->telemetry_seen);
    const ellm_telemetry &telemetry = rig.barrier->last_telemetry;
    const bool retained =
        telemetry.live_sequences != 0 || telemetry.live_plans != 0 ||
        telemetry.live_events != 0 || telemetry.live_results != 0 ||
        telemetry.live_reservations != 0;
    CHECK(retained);
  }
}

void test_destruction_after_quarantine_timeout() {
  // Lost event with proof withheld, the same event after the built-in mock
  // drain ran without destruction proof, and completion-time device loss with
  // proof withheld. None may release a single backend handle.
  check_destruction_without_proof(MockBarrier::drop_event_after_accept, 0);
  check_destruction_without_proof(MockBarrier::drop_event_after_accept, 3);
  check_destruction_without_proof(MockBarrier::completion_error_device_lost, 0);
}

// T-M2-04.transaction: an accepted 20-byte candidate whose backend change
// report claims 21 bytes is a ledger reconciliation violation. It suppresses
// emission, records the true exposure separately from bounded reservations,
// keeps the unresolved grant pending for verified teardown and stops admission.
void test_ledger_violation_contains() {
  constexpr std::uint64_t kCandidateEstimate = 20;
  constexpr std::uint64_t kReportedExposure = 21;
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->force_estimate_resident.store(kCandidateEstimate);
  rig.barrier->report_kv_capacity.store(kReportedExposure);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  auto event = eng.poll(handle.value(), 5s);
  CHECK(event.has_value());
  if (event) {
    CHECK(std::holds_alternative<TerminalEvent>(event.value()));
    const auto *terminal = std::get_if<TerminalEvent>(&event.value());
    if (terminal) {
      CHECK(terminal->reason() == edgellm::EndReason::failed);
    }
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  const EngineAccess::Diagnostics diagnostics = EngineAccess::diagnostics(eng);
  CHECK(!diagnostics.admission_open);
  CHECK(diagnostics.ledger_violations == 1);
  CHECK(diagnostics.recorded_exposure_bytes == kReportedExposure);
  // The bounded reservation holds only the approved grant pending; the true
  // over-cap exposure is recorded separately and no root was published.
  const edgellm::LedgerSnapshot snapshot = EngineAccess::ledger_snapshot(eng);
  CHECK(snapshot.resident == kDefaultHostAllowance);
  CHECK(snapshot.pending == kCandidateEstimate + (260 + 2 * 32) * 4);
  CHECK(snapshot.held_slots == 1);
  CHECK(snapshot.slots == 1);
  CHECK(snapshot.retiring == 0);
  // The rejected request emitted nothing and a successor is refused.
  auto rejected = eng.submit(make_spec({3}, 1));
  CHECK(!rejected.has_value());
  // Verified teardown settles the held grant once and returns the baseline.
  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::ledger_snapshot(eng).resident == kDefaultHostBaseline);
  CHECK(EngineAccess::ledger_snapshot(eng).pending == 0);
}

// A recoverable Retry after a committed prefix releases the displaced root's
// charge with its physical close, so the replay's replacement allocation can
// reuse the freed backend slot under a new generation without a ledger
// generation conflict.
void test_recoverable_replay_after_committed_prefix() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->result_invalid_source_after_submits.store(2);
  rig.barrier->fault.store(MockBarrier::result_invalid_source);
  auto handle = eng.submit(
      make_spec(std::vector<TokenId>(kCanonical.begin(), kCanonical.end()), 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  const auto first = poll_token(eng, handle.value());
  const auto second = poll_token(eng, handle.value());
  CHECK(first.has_value() && *first == 258);
  CHECK(second.has_value() && *second == 259);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  const EngineAccess::Diagnostics diagnostics = EngineAccess::diagnostics(eng);
  CHECK(diagnostics.successful_restarts == 1);
  CHECK(diagnostics.ledger_violations == 0);
  CHECK(!diagnostics.quarantined);
  CHECK(diagnostics.admission_open);
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::ledger_snapshot(eng).resident == kDefaultHostBaseline);
}

// A single-request-slot engine must be able to decode past its first token:
// the ledger slot limit covers retained roots plus one transient candidate.
void test_single_slot_engine_decodes() {
  auto clock = std::make_shared<ManualClock>();
  RawLimits raw = test_limits();
  raw.slots = 1;
  Rig rig = make_wrapped_engine(clock, raw);
  Engine &eng = *rig.engine;
  auto handle = eng.submit(
      make_spec(std::vector<TokenId>(kCanonical.begin(), kCanonical.end()), 2));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  const auto first = poll_token(eng, handle.value());
  const auto second = poll_token(eng, handle.value());
  CHECK(first.has_value() && *first == 258);
  CHECK(second.has_value() && *second == 259);
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(backend_is_clean(eng));
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::ledger_snapshot(eng).resident ==
        host_baseline_bytes(raw, 16));
}

// A missing KV allocation fact or a malformed/misattributed/oversized change
// record in an accepted step reply is a reconciliation violation: output is
// suppressed before publication and the engine enters containment.
void test_step_report_violations_suppress_output() {
  for (int mode = 1; mode <= 4; ++mode) {
    auto clock = std::make_shared<ManualClock>();
    Rig rig = make_wrapped_engine(clock);
    Engine &eng = *rig.engine;
    rig.barrier->report_fault.store(mode);
    auto handle = eng.submit(make_spec({1, 2}, 1));
    CHECK(handle.has_value());
    if (!handle) {
      return;
    }
    auto event = eng.poll(handle.value(), 5s);
    CHECK(event.has_value());
    if (event) {
      CHECK(std::holds_alternative<TerminalEvent>(event.value()));
      const auto *terminal = std::get_if<TerminalEvent>(&event.value());
      if (terminal) {
        CHECK(terminal->reason() == edgellm::EndReason::failed);
      }
    }
    CHECK(wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; },
                   5s));
    (void)EngineAccess::wait_owner_idle(eng, 5s);
    const EngineAccess::Diagnostics diagnostics =
        EngineAccess::diagnostics(eng);
    CHECK(!diagnostics.admission_open);
    CHECK(diagnostics.ledger_violations == 1);
    rig.barrier->teardown_mode.store(1);
    CHECK(eng.shutdown(10s).has_value());
    CHECK(EngineAccess::ledger_snapshot(eng).resident == kDefaultHostBaseline);
    CHECK(EngineAccess::ledger_snapshot(eng).pending == 0);
  }
}

// A stale KV allocation report whose subject serial does not name the active
// step epoch must not authorize token publication: the engine suppresses
// output, records one violation and enters containment.
void test_stale_kv_subject_serial_contains() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->report_kv_subject_serial_delta.store(100);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  auto event = eng.poll(handle.value(), 5s);
  CHECK(event.has_value());
  if (event) {
    CHECK(std::holds_alternative<TerminalEvent>(event.value()));
    const auto *terminal = std::get_if<TerminalEvent>(&event.value());
    if (terminal) {
      CHECK(terminal->reason() == edgellm::EndReason::failed);
    }
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  const EngineAccess::Diagnostics diagnostics = EngineAccess::diagnostics(eng);
  CHECK(!diagnostics.admission_open);
  CHECK(diagnostics.ledger_violations == 1);
  rig.barrier->report_kv_subject_serial_delta.store(0);
  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::ledger_snapshot(eng).resident == kDefaultHostBaseline);
  CHECK(EngineAccess::ledger_snapshot(eng).pending == 0);
}

// A failed staging change report must abort the staged command and enter
// containment before any advance: zero submits and zero tokens.
void test_staging_report_failure_blocks_advance() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->fail_changes_after_estimate.store(true);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  auto event = eng.poll(handle.value(), 5s);
  CHECK(event.has_value());
  if (event) {
    CHECK(std::holds_alternative<TerminalEvent>(event.value()));
    const auto *terminal = std::get_if<TerminalEvent>(&event.value());
    if (terminal) {
      CHECK(terminal->reason() == edgellm::EndReason::failed);
    }
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  CHECK(rig.barrier->submit_calls.load() == 0);
  const EngineAccess::Diagnostics diagnostics = EngineAccess::diagnostics(eng);
  CHECK(!diagnostics.admission_open);
  CHECK(diagnostics.ledger_violations == 1);
  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::ledger_snapshot(eng).resident == kDefaultHostBaseline);
  CHECK(EngineAccess::ledger_snapshot(eng).pending == 0);
}

// An execution physical-release record whose subject or capacity does not
// match its preceding allocation must not drop the execution charge or
// authorize publication: output is suppressed and containment is entered.
void test_execution_release_validation_contains() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  rig.barrier->tamper_execution_release.store(true);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  auto event = eng.poll(handle.value(), 5s);
  CHECK(event.has_value());
  if (event) {
    CHECK(std::holds_alternative<TerminalEvent>(event.value()));
    const auto *terminal = std::get_if<TerminalEvent>(&event.value());
    if (terminal) {
      CHECK(terminal->reason() == edgellm::EndReason::failed);
    }
  }
  CHECK(
      wait_for([&] { return EngineAccess::diagnostics(eng).quarantined; }, 5s));
  (void)EngineAccess::wait_owner_idle(eng, 5s);
  const EngineAccess::Diagnostics diagnostics = EngineAccess::diagnostics(eng);
  CHECK(!diagnostics.admission_open);
  CHECK(diagnostics.ledger_violations == 1);
  rig.barrier->tamper_execution_release.store(false);
  rig.barrier->teardown_mode.store(1);
  CHECK(eng.shutdown(10s).has_value());
  CHECK(EngineAccess::ledger_snapshot(eng).resident == kDefaultHostBaseline);
  CHECK(EngineAccess::ledger_snapshot(eng).pending == 0);
}

// A refused model or device release during shutdown must not drop the model
// weight charges: the worker reports the closure outcome, charges stay held
// while either closure is refused, and the drain retries until both succeed.
void test_shutdown_release_refusal_keeps_charges() {
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock);
  Engine &eng = *rig.engine;
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle) {
    return;
  }
  CHECK(poll_token(eng, handle.value()).has_value());
  CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  CHECK(wait_for([&] { return total_resident(eng) == kDefaultHostAllowance; },
                 5s));
  rig.barrier->model_refuse_budget.store(1000);
  rig.barrier->device_refuse_budget.store(1000);

  auto first = eng.shutdown(100ms);
  CHECK(!first.has_value());
  if (!first) {
    CHECK(first.error().code() == StatusCode::timeout);
  }
  {
    const edgellm::LedgerSnapshot snapshot = EngineAccess::ledger_snapshot(eng);
    CHECK(snapshot.resident == kDefaultHostAllowance);
    CHECK(snapshot.pending == 0 && snapshot.retiring == 0);
    CHECK(snapshot.class_resident_bytes[static_cast<std::size_t>(
              edgellm::AllocationClass::host)] ==
          kDefaultHostBaseline + kMockLoadBytes);
  }

  // The model release may succeed on retry while the device release is still
  // refused: the weight charge remains held until both closures are reported.
  rig.barrier->model_refuse_budget.store(0);
  auto second = eng.shutdown(100ms);
  CHECK(!second.has_value());
  if (!second) {
    CHECK(second.error().code() == StatusCode::timeout);
  }
  CHECK(EngineAccess::diagnostics(eng).ledger_violations == 0);
  {
    const edgellm::LedgerSnapshot snapshot = EngineAccess::ledger_snapshot(eng);
    CHECK(snapshot.resident == kDefaultHostAllowance);
    CHECK(snapshot.pending == 0 && snapshot.retiring == 0);
    CHECK(snapshot.class_resident_bytes[static_cast<std::size_t>(
              edgellm::AllocationClass::host)] ==
          kDefaultHostBaseline + kMockLoadBytes);
  }

  rig.barrier->device_refuse_budget.store(0);
  CHECK(eng.shutdown(15s).has_value());
  const edgellm::LedgerSnapshot released = EngineAccess::ledger_snapshot(eng);
  CHECK(released.resident == kDefaultHostBaseline);
  CHECK(released.pending == 0 && released.retiring == 0);
  CHECK(released.class_resident_bytes[static_cast<std::size_t>(
            edgellm::AllocationClass::host)] == kDefaultHostBaseline);
  CHECK(EngineAccess::diagnostics(eng).ledger_violations == 0);
  CHECK(final_telemetry_clean(eng));
}

void run_transaction_matrix() {
  test_ledger_violation_contains();
  test_step_report_violations_suppress_output();
  test_stale_kv_subject_serial_contains();
  test_staging_report_failure_blocks_advance();
  test_execution_release_validation_contains();
  test_shutdown_release_refusal_keeps_charges();
}

edgellm::PressureSample pressure_sample(std::uint64_t footprint) {
  edgellm::PressureSample sample;
  sample.fresh = true;
  sample.footprint_available = true;
  sample.footprint_bytes = footprint;
  sample.pressure_available = true;
  sample.pressure = edgellm::PressureLevel::normal;
  return sample;
}

bool wait_pressure_paused(Engine &eng, bool paused) {
  return wait_for(
      [&] { return EngineAccess::pressure_diagnostics(eng).paused == paused; },
      5s);
}

// T-M2-04.pressure: admission hysteresis (89/90/89/71/70/69), typed
// backpressure before any ID, OS pressure below low and resume strictly below
// the low watermark.
void test_pressure_admission_hysteresis() {
  const edgellm::PressureLimits limits{90, 70};
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock, test_limits(), limits);
  Engine &eng = *rig.engine;
  CHECK(EngineAccess::pressure_diagnostics(eng).configured);

  const auto expect_paused = [&](const edgellm::PressureSample &sample,
                                 bool paused) {
    auto injected = EngineAccess::inject_pressure_sample(eng, sample);
    CHECK(injected.has_value());
    CHECK(wait_pressure_paused(eng, paused));
    const auto diagnostics = EngineAccess::pressure_diagnostics(eng);
    CHECK(diagnostics.paused == paused);
    if (paused) {
      auto refused = eng.submit(make_spec({1, 2}, 1));
      CHECK(!refused.has_value());
      if (!refused) {
        CHECK(refused.error().code() == StatusCode::backpressure);
      }
    }
  };

  expect_paused(pressure_sample(89), false);
  expect_paused(pressure_sample(90), true);
  expect_paused(pressure_sample(89), true);
  expect_paused(pressure_sample(71), true);
  expect_paused(pressure_sample(70), true);
  expect_paused(pressure_sample(69), false);

  // OS warning pressure below the low watermark still pauses admission.
  auto warning = pressure_sample(10);
  warning.pressure = edgellm::PressureLevel::warning;
  expect_paused(warning, true);
  // Missing recovery data (stale or unavailable footprint) never resumes.
  auto stale = pressure_sample(10);
  stale.fresh = false;
  expect_paused(stale, true);
  auto unavailable = pressure_sample(10);
  unavailable.footprint_available = false;
  unavailable.footprint_bytes = 0;
  expect_paused(unavailable, true);
  expect_paused(pressure_sample(10), false);

  // After recovery a normal request is admitted and completes.
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (handle) {
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  }
  CHECK(eng.shutdown(10s).has_value());
}

// Preemption replay: interrupt after one token, replay the retained history,
// and produce exactly the uninterrupted token stream with one terminal.
void test_pressure_replay_preemption() {
  std::vector<TokenId> uninterrupted;
  {
    auto clock = std::make_shared<ManualClock>();
    Rig baseline = make_wrapped_engine(clock);
    auto handle = baseline.engine->submit(make_spec({1, 2}, 2));
    CHECK(handle.has_value());
    if (!handle) {
      return;
    }
    for (int i = 0; i < 2; ++i) {
      auto token = poll_token(*baseline.engine, handle.value());
      CHECK(token.has_value());
      if (token) {
        uninterrupted.push_back(*token);
      }
    }
    CHECK(poll_terminal(*baseline.engine, handle.value(),
                        edgellm::EndReason::max_tokens));
    CHECK(baseline.engine->shutdown(10s).has_value());
  }
  CHECK(uninterrupted.size() == 2);

  const edgellm::PressureLimits limits{90, 70};
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock, test_limits(), limits);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::before_retire);
  auto submitted = eng.submit(make_spec({1, 2}, 2));
  CHECK(submitted.has_value());
  if (!submitted) {
    return;
  }
  RequestHandle &handle = submitted.value();
  const RequestId id = handle.id();
  CHECK(EngineAccess::designate_low_priority(eng, id, 3).has_value());
  auto first = poll_token(eng, handle);
  CHECK(first.has_value() && *first == uninterrupted[0]);
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));

  // Inject high pressure while the owner will see the request Runnable after
  // the retire reply.
  CHECK(EngineAccess::inject_pressure_sample(eng, pressure_sample(95))
            .has_value());
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(wait_pressure_paused(eng, true));
  CHECK(wait_for(
      [&] { return EngineAccess::pressure_diagnostics(eng).preempted == 1; },
      5s));
  const auto diagnostics = EngineAccess::pressure_diagnostics(eng);
  CHECK(diagnostics.last_victim == id);
  CHECK(!diagnostics.no_victim);
  CHECK(diagnostics.stage_outcomes[0] == 2);
  CHECK(diagnostics.stage_outcomes[1] == 2);
  CHECK(diagnostics.stage_outcomes[2] == 2);
  CHECK(diagnostics.stage_outcomes[3] == 1);
  CHECK(diagnostics.reclaimed_bytes > 0);
  // Admission is paused and the preempted request emits no second token while
  // pressure persists.
  auto refused = eng.submit(make_spec({3}, 1));
  CHECK(!refused.has_value());
  if (!refused) {
    CHECK(refused.error().code() == StatusCode::backpressure);
  }
  CHECK(!poll_token(eng, handle, 20ms).has_value());
  // Repeated pressure samples do not preempt twice or emit output.
  const std::uint64_t samples_before =
      EngineAccess::pressure_diagnostics(eng).samples;
  for (int i = 0; i < 3; ++i) {
    CHECK(EngineAccess::inject_pressure_sample(eng, pressure_sample(95))
              .has_value());
    CHECK(wait_for(
        [&] {
          return EngineAccess::pressure_diagnostics(eng).samples >=
                 samples_before + static_cast<std::uint64_t>(i + 1);
        },
        5s));
    CHECK(!poll_token(eng, handle, 10ms).has_value());
  }
  CHECK(EngineAccess::pressure_diagnostics(eng).preempted == 1);

  // Recovery strictly below low resumes admission and replays the retained
  // history without repeating the first token.
  CHECK(EngineAccess::inject_pressure_sample(eng, pressure_sample(50))
            .has_value());
  CHECK(wait_pressure_paused(eng, false));
  auto second = poll_token(eng, handle);
  CHECK(second.has_value() && *second == uninterrupted[1]);
  CHECK(poll_terminal(eng, handle, edgellm::EndReason::max_tokens));
  CHECK(EngineAccess::diagnostics(eng).duplicate_terminals == 0);
  CHECK(eng.shutdown(10s).has_value());
}

// Cancellation while paused still publishes the control terminal, and no
// victim is selected without an explicit low-priority designation.
void test_pressure_cancel_while_paused_and_no_victim() {
  const edgellm::PressureLimits limits{90, 70};
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock, test_limits(), limits);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::before_retire);
  auto submitted = eng.submit(make_spec({1, 2}, 2));
  CHECK(submitted.has_value());
  if (!submitted) {
    return;
  }
  RequestHandle &handle = submitted.value();
  CHECK(poll_token(eng, handle).has_value());
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
  CHECK(EngineAccess::inject_pressure_sample(eng, pressure_sample(95))
            .has_value());
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(wait_pressure_paused(eng, true));
  CHECK(wait_for(
      [&] { return EngineAccess::pressure_diagnostics(eng).samples >= 1; },
      5s));
  const auto diagnostics = EngineAccess::pressure_diagnostics(eng);
  CHECK(diagnostics.no_victim);
  CHECK(diagnostics.preempted == 0);
  CHECK(diagnostics.stage_outcomes[3] == 3);
  // The non-designated request continues and completes while admission stays
  // paused for new work.
  CHECK(poll_token(eng, handle).has_value());
  CHECK(poll_terminal(eng, handle, edgellm::EndReason::max_tokens));

  // Cancellation while paused publishes the control terminal: resume, then
  // preempt a designated low-priority request on a pressure sample and cancel
  // it while admission remains paused.
  CHECK(EngineAccess::inject_pressure_sample(eng, pressure_sample(50))
            .has_value());
  CHECK(wait_pressure_paused(eng, false));
  rig.barrier->rearm(MockBarrier::before_retire);
  auto live = eng.submit(make_spec({1, 2}, 2));
  CHECK(live.has_value());
  if (!live) {
    return;
  }
  RequestHandle second = std::move(live).value();
  CHECK(EngineAccess::designate_low_priority(eng, second.id(), 1).has_value());
  CHECK(poll_token(eng, second).has_value());
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
  CHECK(EngineAccess::inject_pressure_sample(eng, pressure_sample(95))
            .has_value());
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(wait_pressure_paused(eng, true));
  CHECK(wait_for(
      [&] { return EngineAccess::pressure_diagnostics(eng).preempted == 1; },
      5s));
  eng.cancel(second.id());
  CHECK(poll_terminal(eng, second, edgellm::EndReason::cancelled));
  CHECK(eng.shutdown(10s).has_value());
}

// A preempted victim does not resume before its closed root is acknowledged.
void test_pressure_no_resume_before_close_ack() {
  const edgellm::PressureLimits limits{90, 70};
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock, test_limits(), limits);
  Engine &eng = *rig.engine;
  rig.barrier->set_pause(MockBarrier::before_retire);
  auto submitted = eng.submit(make_spec({1, 2}, 2));
  CHECK(submitted.has_value());
  if (!submitted) {
    return;
  }
  RequestHandle &handle = submitted.value();
  CHECK(EngineAccess::designate_low_priority(eng, handle.id(), 1).has_value());
  CHECK(poll_token(eng, handle).has_value());
  CHECK(rig.barrier->wait_entered(MockBarrier::before_retire, 5s));
  // Arm the refusal before the first pressure observation: the first sample
  // arrives after the first step's displaced close has completed, then every
  // sample recovers below low while the preemption close is still refused.
  auto once = std::make_shared<std::atomic<bool>>(false);
  MockBarrier *barrier_ptr = rig.barrier;
  EngineAccess::set_pressure_sample_source(eng, [once, barrier_ptr]() {
    if (!once->exchange(true)) {
      barrier_ptr->close_refuse_budget.store(1000);
      return pressure_sample(95);
    }
    return pressure_sample(50);
  });
  rig.barrier->release(MockBarrier::before_retire);
  CHECK(wait_pressure_paused(eng, true));
  CHECK(wait_for(
      [&] { return EngineAccess::pressure_diagnostics(eng).preempted == 1; },
      5s));
  // Recover pressure while the close is still refused: admission reopens but
  // the preempted request does not resume until the close is acknowledged.
  CHECK(wait_pressure_paused(eng, false));
  CHECK(!poll_token(eng, handle, 30ms).has_value());
  rig.barrier->close_refuse_budget.store(0);
  auto second = poll_token(eng, handle, 5s);
  CHECK(second.has_value());
  CHECK(poll_terminal(eng, handle, edgellm::EndReason::max_tokens));
  CHECK(eng.shutdown(10s).has_value());
}

// The owner wakes at the bounded sampling deadline while idle, observes the
// source, and resumes admission once a fresh normal sample falls below low.
void test_pressure_idle_wake() {
  const edgellm::PressureLimits limits{90, 70};
  auto clock = std::make_shared<ManualClock>();
  Rig rig = make_wrapped_engine(clock, test_limits(), limits);
  Engine &eng = *rig.engine;
  auto calls = std::make_shared<std::atomic<int>>(0);
  EngineAccess::set_pressure_sample_source(eng, [calls]() {
    const int call = calls->fetch_add(1) + 1;
    if (call <= 3) {
      return pressure_sample(95);
    }
    return pressure_sample(40);
  });
  // No request exists: the owner still samples on the bounded idle deadline.
  CHECK(wait_for(
      [&] {
        return EngineAccess::pressure_diagnostics(eng).samples >= 4 &&
               !EngineAccess::pressure_diagnostics(eng).paused;
      },
      5s));
  CHECK(calls->load() >= 4);
  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (handle) {
    CHECK(poll_token(eng, handle.value()).has_value());
    CHECK(poll_terminal(eng, handle.value(), edgellm::EndReason::max_tokens));
  }
  CHECK(eng.shutdown(10s).has_value());
}

void run_pressure_matrix() {
  test_pressure_admission_hysteresis();
  test_pressure_replay_preemption();
  test_pressure_cancel_while_paused_and_no_victim();
  test_pressure_no_resume_before_close_ack();
  test_pressure_idle_wake();
}

void run_engine_matrix() {
  const auto run = [](const char *, void (*fn)()) { fn(); };
  test_real_backend_steps("mock", 258, 259, /*wrap=*/true);
  test_real_backend_steps("cpu_ref", 173, 93, /*wrap=*/false);
  run("test_pause_before_transfer", &test_pause_before_transfer);
  run("test_pause_after_acceptance", &test_pause_after_acceptance);
  run("test_pause_during_poll", &test_pause_during_poll);
  run("test_pause_after_fence", &test_pause_after_fence);
  run("test_pause_before_retire", &test_pause_before_retire);
  run("test_pause_at_estimate", &test_pause_at_estimate);
  run("test_control_bound_to_its_request", &test_control_bound_to_its_request);
  run("test_reserve_failure_resolves_stream",
      &test_reserve_failure_resolves_stream);
  run("test_estimate_failure_is_pre_submit",
      &test_estimate_failure_is_pre_submit);
  run("test_explicit_rejection_rolls_back",
      &test_explicit_rejection_rolls_back);
  run("test_wrong_epoch_payload_fails_closed",
      &test_wrong_epoch_payload_fails_closed);
  run("test_stale_generation_payload_fails_closed",
      &test_stale_generation_payload_fails_closed);
  run("test_duplicate_result_fails_closed",
      &test_duplicate_result_fails_closed);
  run("test_mailbox_overflow_terminal", &test_mailbox_overflow_terminal);
  run("test_close_refusal_retries", &test_close_refusal_retries);
  run("test_replaced_charge_retained_until_close_ack",
      &test_replaced_charge_retained_until_close_ack);
  run("test_budget_charge_includes_host_allowance",
      &test_budget_charge_includes_host_allowance);
  run("test_recoverable_invalid_source_replays",
      &test_recoverable_invalid_source_replays);
  run("test_recoverable_replay_after_committed_prefix",
      &test_recoverable_replay_after_committed_prefix);
  run("test_single_slot_engine_decodes", &test_single_slot_engine_decodes);
  run("test_small_application_limit_fails_typed",
      &test_small_application_limit_fails_typed);
  run("test_shutdown_during_pending", &test_shutdown_during_pending);
  run("test_cancel_before_transfer_blocks_submit",
      &test_cancel_before_transfer_blocks_submit);
  run("test_deadline_before_transfer_blocks_submit",
      &test_deadline_before_transfer_blocks_submit);
  run("test_shutdown_before_transfer_blocks_submit",
      &test_shutdown_before_transfer_blocks_submit);
  run("test_live_control_after_sampling_engine_cancel",
      [] { test_live_control_after_sampling_engine(false); });
  run("test_live_control_after_sampling_engine_deadline",
      [] { test_live_control_after_sampling_engine(true); });
  run("test_estimate_growth_rejected_before_reserve",
      &test_estimate_growth_rejected_before_reserve);
  run("test_staged_budget_rejection", &test_staged_budget_rejection);
  run("test_mailbox_overflow_retains_candidate_charge",
      &test_mailbox_overflow_retains_candidate_charge);
  run("test_shutdown_sequence_close_refusal_retries",
      &test_shutdown_sequence_close_refusal_retries);
  run("test_result_close_refusal_blocks_reuse_and_shutdown",
      &test_result_close_refusal_blocks_reuse_and_shutdown);
  run("test_prepare_failure_unwinds", &test_prepare_failure_unwinds);
  run("test_sequence_close_refusal_io_error_retained", [] {
    test_sequence_close_refusal_status_retained(ELLM_STATUS_IO_ERROR);
  });
  run("test_sequence_close_refusal_invalid_argument_retained", [] {
    test_sequence_close_refusal_status_retained(ELLM_STATUS_INVALID_ARGUMENT);
  });
  run("test_unresolved_retirement_blocks_next_claim",
      &test_unresolved_retirement_blocks_next_claim);
  run("test_failed_prepare_retains_charge_until_cleanup",
      &test_failed_prepare_retains_charge_until_cleanup);
  run("test_abort_cleanup_refusal_retains_charge",
      &test_abort_cleanup_refusal_retains_charge);
  run("test_no_result_abort_retains_candidate_charge",
      &test_no_result_abort_retains_candidate_charge);
  run("test_long_pending_without_cancel", &test_long_pending_without_cancel);
  run("test_long_pending_with_cancel", &test_long_pending_with_cancel);
  run("test_inflight_cancel_through_timeout", [] {
    run_inflight_control_through_poll_timeout(InflightControl::cancel);
  });
  run("test_inflight_repeated_cancel_through_timeout", [] {
    run_inflight_control_through_poll_timeout(InflightControl::repeated_cancel);
  });
  run("test_inflight_deadline_through_timeout", [] {
    run_inflight_control_through_poll_timeout(InflightControl::deadline);
  });
  run("test_inflight_detach_through_timeout", [] {
    run_inflight_control_through_poll_timeout(InflightControl::detach);
  });
  run("test_inflight_shutdown_through_timeout", [] {
    run_inflight_control_through_poll_timeout(InflightControl::shutdown);
  });
  run("test_session_owned_by_worker_thread",
      &test_session_owned_by_worker_thread);
  run("test_legacy_profile_rejected_at_negotiation",
      &test_legacy_profile_rejected_at_negotiation);
  run("test_destruction_after_quarantine_timeout",
      &test_destruction_after_quarantine_timeout);
}

void run_quarantine_matrix() {
  const auto run = [](const char *, void (*fn)()) { fn(); };
  run("test_event_lost_after_write", &test_event_lost_after_write);
  run("test_exception_after_acceptance_quarantines",
      &test_exception_after_acceptance_quarantines);
  run("test_post_accept_worker_exception_quarantines",
      &test_post_accept_worker_exception_quarantines);
  run("test_foreign_event_quarantines", &test_foreign_event_quarantines);
  run("test_stale_event_from_prior_generation",
      &test_stale_event_from_prior_generation);
  run("test_device_loss_quarantines", &test_device_loss_quarantines);
  run("test_completion_error_device_lost_quarantines",
      &test_completion_error_device_lost_quarantines);
  run("test_read_result_device_lost_quarantines", [] {
    test_readback_device_lost_quarantines(MockBarrier::read_result_device_lost,
                                          "read_result");
  });
  run("test_read_selection_device_lost_quarantines", [] {
    test_readback_device_lost_quarantines(
        MockBarrier::read_selection_device_lost, "read_selection");
  });
  run("test_completed_error_without_result",
      &test_completed_error_without_result);
  run("test_partial_write_fails_closed", &test_partial_write_fails_closed);
  run("test_invalid_source_fails_closed", &test_invalid_source_fails_closed);
  run("test_read_failure_no_publication", &test_read_failure_no_publication);
  run("test_sample_failure_no_publication",
      &test_sample_failure_no_publication);
  run("test_quarantine_preserves_peak", &test_quarantine_preserves_peak);
  run("test_quarantine_after_first_token", &test_quarantine_after_first_token);
  run("test_returned_candidate_without_event",
      &test_returned_candidate_without_event);
}

} // namespace

int main(int argc, char **argv) {
  std::string mode;
  std::string trace_path;
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    if (arg == "--trace" && index + 1 < argc) {
      trace_path = argv[++index];
    } else {
      mode = arg;
    }
  }

  // With only `--trace <path>`, run the complete engine and quarantine matrix
  // and emit one bounded JSONL observation per owner-visible boundary.
  if (!trace_path.empty()) {
    edgellm::test::trace::Writer writer(trace_path);
    if (!writer.open()) {
      std::fprintf(stderr, "cannot open trace %s\n", trace_path.c_str());
      return 1;
    }
    g_trace = &writer;
    run_engine_matrix();
    run_quarantine_matrix();
    g_trace = nullptr;
    writer.close();
    if (!writer.ok()) {
      std::fprintf(stderr, "trace write failed or exceeded the bound: %s\n",
                   trace_path.c_str());
      return 1;
    }
    std::printf("engine_transaction trace: %zu observations -> %s\n",
                writer.count(), trace_path.c_str());
    if (failures != 0) {
      std::fprintf(stderr, "engine_transaction trace: %d failures\n", failures);
      return 1;
    }
    return 0;
  }

  if (mode == "engine") {
    run_engine_matrix();
  } else if (mode == "quarantine") {
    run_quarantine_matrix();
  } else if (mode == "transaction") {
    run_transaction_matrix();
  } else if (mode == "pressure") {
    run_pressure_matrix();
  } else {
    std::fprintf(
        stderr,
        "usage: %s <engine|quarantine|transaction|pressure|--trace PATH>\n",
        argv[0]);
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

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

// T-M2-05.faults: finite mock capacity and scripted transaction failures
// through the real registered mock dispatch table. An external Simulation is
// bound on the opening thread, consumed once by open_device, and retains its
// observation snapshot after device close.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>

#include "m205_results.hpp"
#include "mock/faults.hpp"
#include "mock/memory.hpp"
#include "test_support.hpp"

namespace {

using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::Result;
using edgellm::StatusCode;
using edgellm::mock::BackingId;
using edgellm::mock::CommandKey;
using edgellm::mock::DeviceSnapshot;
using edgellm::mock::Fault;
using edgellm::mock::FaultRule;
using edgellm::mock::FaultScript;
using edgellm::mock::Phase;
using edgellm::mock::PhysicalBudget;
using edgellm::mock::ScopedSimulationBinding;
using edgellm::mock::Simulation;
using edgellm::mock::SimulationLimits;

edgellm::Json g_faults = edgellm::Json::object();

template <typename Desc> Desc make_desc() {
  Desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(Desc));
  return desc;
}

template <typename T> void init_output_header(T &value) {
  value.header.abi_version = ELLM_ABI_VERSION;
  value.header.struct_size = static_cast<std::uint32_t>(sizeof(T));
}

[[nodiscard]] BackendRegistry make_registry() {
  BackendRegistry registry;
  if (auto registered = edgellm::register_builtins(registry); !registered) {
    std::terminate();
  }
  return registry;
}

[[nodiscard]] ModelSource make_source() {
  auto source = ModelSource::from_paths(
      edgellm::test::source_path("fixtures/tiny-gqa/manifest.json"),
      edgellm::test::source_path("fixtures/tiny-gqa"));
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

[[nodiscard]] ProfileRequest dense_request() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 64;
  request.context = 64;
  request.required_features = ELLM_FEATURE_DENSE;
  return request;
}

[[nodiscard]] std::shared_ptr<Simulation>
make_simulation(std::uint64_t device_bytes,
                std::initializer_list<FaultRule> rules = {}) {
  std::vector<FaultRule> list(rules);
  auto script =
      FaultScript::from(std::span<const FaultRule>(list.data(), list.size()));
  if (!script) {
    std::terminate();
  }
  auto simulation = Simulation::from(SimulationLimits{device_bytes},
                                     std::move(script).value());
  if (!simulation) {
    std::terminate();
  }
  return simulation.value();
}

[[nodiscard]] ellm_handle create_sequence(const ellm_backend_api &api,
                                          const BackendSession &session) {
  ellm_create_sequence_desc desc = make_desc<ellm_create_sequence_desc>();
  desc.model = session.model();
  ellm_profile_row profile = session.profile().actual;
  desc.profile = &profile;
  ellm_handle out = ELLM_HANDLE_INVALID;
  desc.sequence_out = &out;
  CHECK(api.create_sequence(&desc) == ELLM_STATUS_OK);
  return out;
}

[[nodiscard]] ellm_status release_raw(const ellm_backend_api &api,
                                      ellm_handle handle) {
  if (handle == ELLM_HANDLE_INVALID) {
    return ELLM_STATUS_OK;
  }
  ellm_release_desc desc = make_desc<ellm_release_desc>();
  desc.handle = handle;
  desc.kind = ellm_handle_kind(handle);
  return api.release(&desc);
}

struct StepFixture {
  std::array<std::int32_t, 8> tokens{};
  std::array<std::uint32_t, 8> positions{};
  ellm_batch_item item{};
  ellm_batch_desc batch{};
};

void init_step(StepFixture &fixture, ellm_handle model, ellm_handle source,
               std::uint64_t epoch, std::uint32_t prior_kv, std::uint32_t query,
               std::uint32_t slot = 1, std::uint32_t generation = 1) {
  fixture = StepFixture{};
  for (std::uint32_t index = 0; index < query; ++index) {
    fixture.tokens[index] = 100 + static_cast<std::int32_t>(index);
    fixture.positions[index] = prior_kv + index;
  }
  fixture.item.request.slot = slot;
  fixture.item.request.generation = generation;
  fixture.item.epoch = epoch;
  fixture.item.prior_kv = prior_kv;
  fixture.item.query_count = query;
  fixture.item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
  fixture.item.token_range = {0, query};
  fixture.item.position_range = {0, query};
  fixture.item.sequence_state = source;
  fixture.batch = make_desc<ellm_batch_desc>();
  fixture.batch.model = model;
  fixture.batch.layout_id = ELLM_LAYOUT_DENSE;
  fixture.batch.mode = ELLM_STATE_MODE_DENSE;
  fixture.batch.items = &fixture.item;
  fixture.batch.item_count = 1;
  fixture.batch.tokens = fixture.tokens.data();
  fixture.batch.token_count = query;
  fixture.batch.positions = fixture.positions.data();
  fixture.batch.position_count = query;
}

struct StepDriver {
  StepFixture fixture;
  ellm_handle candidate = ELLM_HANDLE_INVALID;
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_handle event = ELLM_HANDLE_INVALID;
  ellm_handle result = ELLM_HANDLE_INVALID;
  ellm_memory_estimate estimate{};
  ellm_status estimate_status = ELLM_STATUS_OK;
  ellm_status reserve_status = ELLM_STATUS_OK;
  ellm_status prepare_status = ELLM_STATUS_OK;
  ellm_status submit_status = ELLM_STATUS_OK;
  std::uint32_t outcome = ELLM_TX_UNPROVEN;
};

// Estimate -> reserve -> prepare (optional stop after reserve).
bool prepare_step(const ellm_backend_api &api, const BackendSession &session,
                  ellm_handle source, std::uint64_t epoch,
                  std::uint32_t prior_kv, std::uint32_t query,
                  StepDriver &driver, bool do_prepare = true,
                  std::uint32_t slot = 1, std::uint32_t generation = 1) {
  init_step(driver.fixture, session.model(), source, epoch, prior_kv, query,
            slot, generation);
  driver.candidate = create_sequence(api, session);
  init_output_header(driver.estimate);
  ellm_estimate_desc estimate = make_desc<ellm_estimate_desc>();
  estimate.model = session.model();
  estimate.batch = &driver.fixture.batch;
  estimate.estimate_out = &driver.estimate;
  driver.estimate_status = api.estimate(&estimate);
  if (driver.estimate_status != ELLM_STATUS_OK) {
    return false;
  }
  ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
  reserve.model = session.model();
  reserve.batch = &driver.fixture.batch;
  reserve.estimate = &driver.estimate;
  reserve.reservation_out = &driver.reservation;
  driver.reserve_status = api.reserve(&reserve);
  if (driver.reserve_status != ELLM_STATUS_OK || !do_prepare) {
    return driver.reserve_status == ELLM_STATUS_OK;
  }
  ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
  prepare.model = session.model();
  prepare.reservation = driver.reservation;
  prepare.batch = &driver.fixture.batch;
  prepare.epoch = epoch;
  prepare.plan_out = &driver.plan;
  driver.prepare_status = api.prepare(&prepare);
  return driver.prepare_status == ELLM_STATUS_OK;
}

ellm_status submit_step(const ellm_backend_api &api, StepDriver &driver) {
  ellm_tx_submit_desc tx{};
  tx.base.header.abi_version = ELLM_ABI_VERSION;
  tx.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
  tx.base.plan = driver.plan;
  tx.base.event_out = &driver.event;
  tx.tag = ELLM_TX_SUBMIT;
  tx.reserved = 0;
  tx.candidate = driver.candidate;
  tx.outcome_out = &driver.outcome;
  driver.submit_status = api.submit(&tx.base);
  return driver.submit_status;
}

ellm_status poll_call(const ellm_backend_api &api, ellm_handle event,
                      ellm_completion &completion) {
  init_output_header(completion);
  ellm_poll_desc poll = make_desc<ellm_poll_desc>();
  poll.event = event;
  poll.timeout_ns = 0;
  poll.completion_out = &completion;
  return api.poll(&poll);
}

// Drives one accepted event to its terminal completion with a bounded loop.
bool poll_terminal(const ellm_backend_api &api, ellm_handle event,
                   ellm_completion &completion) {
  for (int attempt = 0; attempt < 16; ++attempt) {
    if (poll_call(api, event, completion) != ELLM_STATUS_OK) {
      return false;
    }
    if (completion.completion_state != ELLM_COMPLETION_PENDING) {
      return true;
    }
  }
  return false;
}

ellm_status read_row(const ellm_backend_api &api, ellm_handle result,
                     ellm_result_item &row) {
  ellm_result_desc out{};
  init_output_header(out);
  std::array<ellm_result_item, 1> rows{};
  out.item_capacity = 1;
  out.items = rows.data();
  ellm_read_result_desc read = make_desc<ellm_read_result_desc>();
  read.result = result;
  read.items_out = &out;
  const ellm_status status = api.read_result(&read);
  if (status == ELLM_STATUS_OK && out.item_count > 0) {
    row = rows[0];
  }
  return status;
}

void release_driver(const ellm_backend_api &api, StepDriver &driver,
                    bool keep_candidate = false) {
  CHECK(release_raw(api, driver.result) == ELLM_STATUS_OK);
  CHECK(release_raw(api, driver.event) == ELLM_STATUS_OK);
  CHECK(release_raw(api, driver.plan) == ELLM_STATUS_OK);
  CHECK(release_raw(api, driver.reservation) == ELLM_STATUS_OK);
  if (!keep_candidate) {
    CHECK(release_raw(api, driver.candidate) == ELLM_STATUS_OK);
  }
  driver.result = ELLM_HANDLE_INVALID;
  driver.event = ELLM_HANDLE_INVALID;
  driver.plan = ELLM_HANDLE_INVALID;
  driver.reservation = ELLM_HANDLE_INVALID;
}

// ---------------------------------------------------------------------------
// Replacement peak: old root live + candidate replacement + simultaneous
// scratch and logits. For q=2, prior=2: model 64 + plan 80 + old root
// 256*2 + candidate 256*4 + scratch 128*2 + logits 1040 = 2976 bytes.
// ---------------------------------------------------------------------------

constexpr std::uint64_t kModelBytes = 64;
constexpr std::uint64_t kPlanBytes = 8 * 2 + 64;
constexpr std::uint64_t kOldRootBytes = 256 * 2;
constexpr std::uint64_t kCandidateBytes = 256 * 4;
constexpr std::uint64_t kScratchBytes = 128 * 2;
constexpr std::uint64_t kLogitsBytes = 1040;
constexpr std::uint64_t kPeakFull = kModelBytes + kPlanBytes + kOldRootBytes +
                                    kCandidateBytes + kScratchBytes +
                                    kLogitsBytes;

void run_replacement_case(std::uint64_t cap, bool expect_allocated) {
  BackendRegistry registry = make_registry();
  auto simulation = make_simulation(cap);
  const ModelSource source = make_source();
  const ProfileRequest request = dense_request();
  const std::array<ProfileRequest, 1> choices{request};
  ScopedSimulationBinding binding(simulation);
  auto opened = registry.open("mock", source, choices);
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();
  const ellm_handle source_seq = create_sequence(api, session);

  // Step 1 prefill: prior 0, query 2 -> old root (candidate 1).
  StepDriver first;
  CHECK(prepare_step(api, session, source_seq, 1, 0, 2, first));
  CHECK(submit_step(api, first) == ELLM_STATUS_OK);
  CHECK(first.outcome == ELLM_TX_ACCEPTED);
  ellm_completion completion{};
  CHECK(poll_terminal(api, first.event, completion));
  CHECK(completion.completion_state == ELLM_COMPLETION_OK);
  first.result = completion.result;
  release_driver(api, first, /*keep_candidate=*/true);
  const ellm_handle old_root = first.candidate;
  const std::uint64_t before_second = simulation->snapshot().live_bytes;
  CHECK(before_second == kModelBytes + kOldRootBytes);

  // Step 2 replacement: prior 2, query 2.
  StepDriver second;
  CHECK(prepare_step(api, session, old_root, 2, 2, 2, second, true, 2, 1));
  const ellm_status submit_status = submit_step(api, second);
  if (expect_allocated) {
    CHECK(submit_status == ELLM_STATUS_OK);
  } else {
    CHECK(submit_status == ELLM_STATUS_RESOURCE_EXHAUSTED);
  }
  const bool allocated = second.submit_status == ELLM_STATUS_OK &&
                         second.outcome == ELLM_TX_ACCEPTED;
  CHECK(allocated == expect_allocated);
  const DeviceSnapshot snapshot = simulation->snapshot();
  CHECK(snapshot.peak_bytes <= cap);
  CHECK(snapshot.limit_bytes == cap);
  if (expect_allocated) {
    CHECK(snapshot.peak_bytes == kPeakFull);
    CHECK(snapshot.refused_allocations == 0);
    CHECK(snapshot.live_bytes == kPeakFull);
    ellm_completion replaced{};
    CHECK(poll_terminal(api, second.event, replaced));
    CHECK(replaced.completion_state == ELLM_COMPLETION_OK);
    second.result = replaced.result;
    release_driver(api, second);
  } else {
    CHECK(second.submit_status == ELLM_STATUS_RESOURCE_EXHAUSTED);
    CHECK(second.outcome == ELLM_TX_NO_WORK);
    CHECK(snapshot.refused_allocations == 1);
    // The old root survives the refused replacement.
    CHECK(snapshot.live_bytes == kModelBytes + kPlanBytes + kOldRootBytes);
    CHECK(snapshot.handles_by_kind[2] >= 2); // old and candidate sequences
    release_driver(api, second);
  }
  CHECK(release_raw(api, old_root) == ELLM_STATUS_OK);
  CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
  CHECK(session.close().has_value());
  const DeviceSnapshot closed = simulation->snapshot();
  CHECK(closed.live_bytes == 0);
  CHECK(!closed.any_handles());
}

void test_replacement_peak() {
  run_replacement_case(kPeakFull, /*expect_allocated=*/true);
  run_replacement_case(kPeakFull - 1, /*expect_allocated=*/false);
  g_faults["replacement_peak_bytes"] = kPeakFull;
  g_faults["cap_accepted_at"] = kPeakFull;
  g_faults["cap_refused_at"] = kPeakFull - 1;
}

// ---------------------------------------------------------------------------
// Checked capacity arithmetic, aliases, refused release retry, partial
// failure refund and exact-cap boundaries.
// ---------------------------------------------------------------------------

void test_capacity_and_retry() {
  // PhysicalBudget: checked capacity before growth, alias charged once,
  // duplicate/unknown releases rejected.
  {
    PhysicalBudget budget(100);
    CHECK(budget.acquire({1, 1}, 20).has_value());
    CHECK(budget.acquire({1, 1}, 20).has_value()); // alias charged once
    CHECK(budget.live_bytes() == 20);
    CHECK(budget.alias_charges() == 1);
    CHECK(budget.acquire({2, 1}, 80).has_value());
    CHECK(budget.live_bytes() == 100);
    CHECK(budget.peak_bytes() == 100);
    CHECK(!budget.acquire({3, 1}, 1).has_value());
    CHECK(budget.live_bytes() == 100);
    CHECK(budget.refused_allocations() == 1);
    CHECK(!budget.release({9, 1}).has_value());
    CHECK(budget.refused_releases() == 1);
    CHECK(budget.release({1, 1}).has_value());
    CHECK(budget.live_bytes() == 80);
    CHECK(!budget.release({1, 1}).has_value());
    CHECK(budget.double_releases() == 1);
    CHECK(budget.acquire({4, 1}, 20).has_value());
    CHECK(!budget.acquire({5, 1}, 1).has_value());
  }

  // Refused release retains the charge; retry after acknowledgement releases.
  {
    BackendRegistry registry = make_registry();
    const CommandKey key{2, 1};
    auto simulation = make_simulation(
        1u << 20, {FaultRule{key, Phase::release, Fault::refused_close, true}});
    const ModelSource source = make_source();
    const ProfileRequest request = dense_request();
    const std::array<ProfileRequest, 1> choices{request};
    ScopedSimulationBinding binding(simulation);
    auto opened = registry.open("mock", source, choices);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    const ellm_backend_api &api = session.domain().api();
    const ellm_handle source_seq = create_sequence(api, session);
    StepDriver step;
    CHECK(prepare_step(api, session, source_seq, 1, 0, 2, step, true, 1, 1));
    CHECK(submit_step(api, step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(api, step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    step.result = completion.result;
    const std::uint64_t live_before = simulation->snapshot().live_bytes;
    CHECK(release_raw(api, step.result) == ELLM_STATUS_RESOURCE_EXHAUSTED);
    const DeviceSnapshot refused = simulation->snapshot();
    CHECK(refused.refused_closes == 1);
    CHECK(refused.live_bytes == live_before);
    CHECK(release_raw(api, step.result) == ELLM_STATUS_OK);
    const DeviceSnapshot retried = simulation->snapshot();
    CHECK(retried.live_bytes == live_before - kLogitsBytes);
    step.result = ELLM_HANDLE_INVALID;
    CHECK(release_raw(api, step.event) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.plan) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.reservation) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.candidate) == ELLM_STATUS_OK);
    CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
    CHECK(session.close().has_value());
    CHECK(simulation->snapshot().live_bytes == 0);
    CHECK(!simulation->snapshot().any_handles());
  }

  // OOM fault fails after the first successful allocation and refunds only
  // after its physical release; no candidate escapes.
  {
    BackendRegistry registry = make_registry();
    const CommandKey key{2, 1};
    auto simulation = make_simulation(
        1u << 20, {FaultRule{key, Phase::submit, Fault::oom, true}});
    const ModelSource source = make_source();
    const ProfileRequest request = dense_request();
    const std::array<ProfileRequest, 1> choices{request};
    ScopedSimulationBinding binding(simulation);
    auto opened = registry.open("mock", source, choices);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    const ellm_backend_api &api = session.domain().api();
    const ellm_handle source_seq = create_sequence(api, session);
    StepDriver step;
    CHECK(prepare_step(api, session, source_seq, 1, 0, 2, step));
    const std::uint64_t live_before = simulation->snapshot().live_bytes;
    CHECK(submit_step(api, step) == ELLM_STATUS_RESOURCE_EXHAUSTED);
    CHECK(step.outcome == ELLM_TX_NO_WORK);
    const DeviceSnapshot snapshot = simulation->snapshot();
    CHECK(snapshot.live_bytes == live_before);
    CHECK(snapshot.fault_hits == 1);
    CHECK(snapshot.physical_releases >= 1);
    CHECK(snapshot.peak_bytes > live_before); // candidate allocated then freed
    // The candidate sequence was not advanced by the failed attempt.
    CHECK(release_raw(api, step.candidate) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.plan) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.reservation) == ELLM_STATUS_OK);
    CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
    CHECK(session.close().has_value());
    CHECK(simulation->snapshot().live_bytes == 0);
  }
  g_faults["refused_release_retry"] = true;
  g_faults["partial_failure_refund"] = true;
}

// ---------------------------------------------------------------------------
// Scripted fault families through the real dispatch table.
// ---------------------------------------------------------------------------

struct SessionFixture {
  BackendRegistry registry;
  std::shared_ptr<Simulation> simulation;
  std::optional<BackendSession> session;
  ellm_handle source = ELLM_HANDLE_INVALID;

  bool open(std::uint64_t cap, std::initializer_list<FaultRule> rules = {}) {
    registry = make_registry();
    simulation = make_simulation(cap, rules);
    const ModelSource source_model = make_source();
    const ProfileRequest request = dense_request();
    const std::array<ProfileRequest, 1> choices{request};
    {
      ScopedSimulationBinding binding(simulation);
      auto opened = registry.open("mock", source_model, choices);
      if (!opened) {
        return false;
      }
      session.emplace(std::move(opened).value());
    }
    const ellm_backend_api &api = session->domain().api();
    source = create_sequence(api, *session);
    return true;
  }

  bool close() {
    const ellm_backend_api &api = session->domain().api();
    (void)release_raw(api, source);
    return session->close().has_value();
  }

  const ellm_backend_api &api() const { return session->domain().api(); }
};

void test_fault_families() {
  // Failed prepare: no plan allocation escapes.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(1u << 20, {FaultRule{key, Phase::prepare,
                                            Fault::failed_prepare, true}}));
    StepDriver step;
    CHECK(!prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0,
                        2, step, /*do_prepare=*/true));
    CHECK(step.prepare_status == ELLM_STATUS_RESOURCE_EXHAUSTED);
    CHECK(step.plan == ELLM_HANDLE_INVALID);
    CHECK(fixture.simulation->snapshot().fault_hits == 1);
    CHECK(fixture.simulation->snapshot().live_bytes == kModelBytes);
    CHECK(release_raw(fixture.api(), step.candidate) == ELLM_STATUS_OK);
    CHECK(release_raw(fixture.api(), step.reservation) == ELLM_STATUS_OK);
    CHECK(fixture.close());
  }
  // Explicit no-work submit.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(1u << 20, {FaultRule{key, Phase::submit,
                                            Fault::submit_no_work, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) ==
          ELLM_STATUS_UNSUPPORTED_CAPABILITY);
    CHECK(step.outcome == ELLM_TX_NO_WORK);
    CHECK(step.event == ELLM_HANDLE_INVALID);
    CHECK(fixture.simulation->snapshot().live_bytes ==
          kModelBytes + kPlanBytes);
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Cancelled submit is an explicit no-work rejection.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::cancelled, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_CANCELLED);
    CHECK(step.outcome == ELLM_TX_NO_WORK);
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Delayed readiness: no result until the scheduled fence.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::delayed_ready, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    CHECK(step.outcome == ELLM_TX_ACCEPTED);
    int pending = 0;
    ellm_completion completion{};
    bool terminal = false;
    for (int attempt = 0; attempt < 12; ++attempt) {
      CHECK(poll_call(fixture.api(), step.event, completion) == ELLM_STATUS_OK);
      if (completion.completion_state == ELLM_COMPLETION_PENDING) {
        CHECK(completion.result == ELLM_HANDLE_INVALID);
        ++pending;
        continue;
      }
      terminal = true;
      break;
    }
    CHECK(terminal);
    CHECK(pending >= 4); // three delayed polls plus the scripted pending step
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    step.result = completion.result;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Repeated poll timeout: call-level timeouts do not advance the fence.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::poll_timeout, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    int timeouts = 0;
    for (int attempt = 0; attempt < 8; ++attempt) {
      ellm_completion completion{};
      const ellm_status status =
          poll_call(fixture.api(), step.event, completion);
      if (status == ELLM_STATUS_TIMEOUT) {
        ++timeouts;
        continue;
      }
      CHECK(status == ELLM_STATUS_OK);
    }
    CHECK(timeouts == 3);
    ellm_completion completion{};
    CHECK(poll_terminal(fixture.api(), step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    step.result = completion.result;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Fenced partial write: completion error, preserved disposition and a
  // partial processed count; the candidate is not advanced.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::partial_write, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(fixture.api(), step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_ERROR);
    CHECK(completion.operation_status == ELLM_STATUS_IO_ERROR);
    CHECK(completion.result != ELLM_HANDLE_INVALID);
    ellm_result_item row{};
    CHECK(read_row(fixture.api(), completion.result, row) == ELLM_STATUS_OK);
    CHECK(row.state_disposition == ELLM_STATE_PRESERVED);
    CHECK(row.processed_count == 1);
    step.result = completion.result;
    // The candidate is still an empty private destination (prior_kv == 0):
    // a follow-up plan using it as source with prior_kv 0 is accepted.
    StepDriver follow;
    CHECK(prepare_step(fixture.api(), *fixture.session, step.candidate, 2, 0, 1,
                       follow, true, 3, 1));
    CHECK(submit_step(fixture.api(), follow) == ELLM_STATUS_OK);
    CHECK(follow.outcome == ELLM_TX_ACCEPTED);
    ellm_completion follow_completion{};
    CHECK(poll_terminal(fixture.api(), follow.event, follow_completion));
    CHECK(follow_completion.completion_state == ELLM_COMPLETION_OK);
    follow.result = follow_completion.result;
    release_driver(fixture.api(), follow);
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Bad processed count, generation and epoch are visible in read_result.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20,
        {FaultRule{key, Phase::submit, Fault::bad_processed_count, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(fixture.api(), step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    ellm_result_item row{};
    CHECK(read_row(fixture.api(), completion.result, row) == ELLM_STATUS_OK);
    CHECK(row.processed_count == 3);
    step.result = completion.result;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(1u << 20, {FaultRule{key, Phase::submit,
                                            Fault::bad_generation, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(fixture.api(), step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    ellm_result_item row{};
    CHECK(read_row(fixture.api(), completion.result, row) == ELLM_STATUS_OK);
    CHECK(row.request.generation == 2);
    step.result = completion.result;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::bad_epoch, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(fixture.api(), step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    ellm_result_item row{};
    CHECK(read_row(fixture.api(), completion.result, row) == ELLM_STATUS_OK);
    CHECK(row.epoch == 2);
    step.result = completion.result;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Lost event stays pending; the explicit teardown proves destruction.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::lost_event, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    for (int attempt = 0; attempt < 4; ++attempt) {
      ellm_completion completion{};
      CHECK(poll_call(fixture.api(), step.event, completion) == ELLM_STATUS_OK);
      CHECK(completion.completion_state == ELLM_COMPLETION_PENDING);
      CHECK(completion.result == ELLM_HANDLE_INVALID);
    }
    CHECK(fixture.simulation->snapshot().active_leases == 1);
    ellm_tx_teardown_desc teardown{};
    teardown.base.header.abi_version = ELLM_ABI_VERSION;
    teardown.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc));
    teardown.base.device = fixture.session->device();
    teardown.base.timeout_ns = 0;
    teardown.tag = ELLM_TX_TEARDOWN;
    teardown.reserved = 0;
    std::uint32_t destroyed = 0;
    teardown.destroyed_out = &destroyed;
    CHECK(fixture.api().drain(&teardown.base) == ELLM_STATUS_OK);
    CHECK(destroyed == 1);
    CHECK(fixture.simulation->snapshot().active_leases == 0);
    step.event = ELLM_HANDLE_INVALID;
    step.result = ELLM_HANDLE_INVALID;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Device loss retains owners until the verified teardown.
  {
    SessionFixture fixture;
    const CommandKey key{2, 1};
    CHECK(fixture.open(
        1u << 20, {FaultRule{key, Phase::submit, Fault::device_lost, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(fixture.api(), step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_ERROR);
    CHECK(completion.operation_status == ELLM_STATUS_DEVICE_LOST);
    CHECK(completion.result == ELLM_HANDLE_INVALID);
    ellm_tx_teardown_desc teardown{};
    teardown.base.header.abi_version = ELLM_ABI_VERSION;
    teardown.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc));
    teardown.base.device = fixture.session->device();
    teardown.base.timeout_ns = 0;
    teardown.tag = ELLM_TX_TEARDOWN;
    teardown.reserved = 0;
    std::uint32_t destroyed = 0;
    teardown.destroyed_out = &destroyed;
    CHECK(fixture.api().drain(&teardown.base) == ELLM_STATUS_OK);
    CHECK(destroyed == 1);
    step.event = ELLM_HANDLE_INVALID;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  // Failed teardown reports no proof; the retry after acknowledgement
  // succeeds.
  {
    SessionFixture fixture;
    CHECK(fixture.open(1u << 20, {FaultRule{CommandKey{}, Phase::teardown,
                                            Fault::failed_teardown, true}}));
    StepDriver step;
    CHECK(prepare_step(fixture.api(), *fixture.session, fixture.source, 1, 0, 2,
                       step));
    CHECK(submit_step(fixture.api(), step) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_call(fixture.api(), step.event, completion) == ELLM_STATUS_OK);
    CHECK(completion.completion_state == ELLM_COMPLETION_PENDING);
    ellm_tx_teardown_desc teardown{};
    teardown.base.header.abi_version = ELLM_ABI_VERSION;
    teardown.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc));
    teardown.base.device = fixture.session->device();
    teardown.base.timeout_ns = 0;
    teardown.tag = ELLM_TX_TEARDOWN;
    teardown.reserved = 0;
    std::uint32_t destroyed = 0;
    teardown.destroyed_out = &destroyed;
    CHECK(fixture.api().drain(&teardown.base) == ELLM_STATUS_IO_ERROR);
    CHECK(destroyed == 0);
    CHECK(fixture.simulation->snapshot().active_leases == 1);
    CHECK(fixture.api().drain(&teardown.base) == ELLM_STATUS_OK);
    CHECK(destroyed == 1);
    CHECK(fixture.simulation->snapshot().active_leases == 0);
    step.event = ELLM_HANDLE_INVALID;
    release_driver(fixture.api(), step);
    CHECK(fixture.close());
  }
  g_faults["fault_families"] = edgellm::Json::array(
      {"failed_prepare", "submit_no_work", "cancelled", "delayed_ready",
       "poll_timeout", "partial_write", "bad_processed_count", "bad_generation",
       "bad_epoch", "lost_event", "device_lost", "failed_teardown",
       "refused_close"});
}

// ---------------------------------------------------------------------------
// A resolved duplicate from an old completion cannot settle a successor, and
// unknown/stale live identities fail closed without touching the successor.
// ---------------------------------------------------------------------------

void test_stale_after_reuse() {
  BackendRegistry registry = make_registry();
  auto simulation = make_simulation(1u << 20);
  const ModelSource source = make_source();
  const ProfileRequest request = dense_request();
  const std::array<ProfileRequest, 1> choices{request};
  std::optional<ellm_handle> old_event;
  std::optional<ellm_handle> old_result;
  std::optional<ellm_handle> old_candidate;
  std::uint64_t successor_before = 0;
  std::uint64_t successor_after = 0;
  std::uint64_t successor_leases = 0;
  {
    ScopedSimulationBinding binding(simulation);
    auto opened = registry.open("mock", source, choices);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    const ellm_backend_api &api = session.domain().api();
    const ellm_handle source_seq = create_sequence(api, session);

    StepDriver first;
    CHECK(prepare_step(api, session, source_seq, 1, 0, 2, first));
    CHECK(submit_step(api, first) == ELLM_STATUS_OK);
    ellm_completion completion{};
    CHECK(poll_terminal(api, first.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    first.result = completion.result;
    old_event = first.event;
    old_result = first.result;
    old_candidate = first.candidate;
    release_driver(api, first, /*keep_candidate=*/true);

    // Successor command is live while a delayed copy of the old resolved
    // completion is fed to the real identity checks.
    StepDriver successor;
    CHECK(prepare_step(api, session, *old_candidate, 2, 2, 2, successor, true,
                       2, 2));
    CHECK(submit_step(api, successor) == ELLM_STATUS_OK);
    CHECK(successor.outcome == ELLM_TX_ACCEPTED);
    const DeviceSnapshot before = simulation->snapshot();
    successor_before = before.live_bytes;
    successor_leases = before.active_leases;
    CHECK(successor_leases == 1);
    ellm_completion stale{};
    CHECK(poll_call(api, *old_event, stale) == ELLM_STATUS_INVALID_ARGUMENT);
    ellm_result_item row{};
    CHECK(read_row(api, *old_result, row) == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(release_raw(api, *old_result) == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(release_raw(api, *old_result) == ELLM_STATUS_INVALID_ARGUMENT);
    const DeviceSnapshot after = simulation->snapshot();
    successor_after = after.live_bytes;
    CHECK(successor_before == successor_after);
    CHECK(successor_leases == 1);
    CHECK(after.active_leases == 1);

    // Finish the successor cleanly.
    CHECK(poll_terminal(api, successor.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    successor.result = completion.result;
    release_driver(api, successor);
    CHECK(release_raw(api, *old_candidate) == ELLM_STATUS_OK);
    CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
    CHECK(session.close().has_value());
  }
  CHECK(successor_before == successor_after && successor_leases == 1);
  CHECK(simulation->snapshot().live_bytes == 0);
  CHECK(!simulation->snapshot().any_handles());
  edgellm::Json stale = edgellm::Json::object();
  stale["successor_before"] = successor_before;
  stale["successor_after"] = successor_after;
  stale["successor_leases"] = successor_leases;
  stale["ok"] = successor_before == successor_after && successor_leases == 1;
  g_faults["stale_after_reuse"] = std::move(stale);
}

// ---------------------------------------------------------------------------
// Two simultaneous sessions bind distinct scripts and caps on their own
// opening threads; a failed open clears the scoped binding.
// ---------------------------------------------------------------------------

void test_two_sessions_and_binding() {
  // Failed open clears the binding: a later valid open is an ordinary mock.
  {
    BackendRegistry registry = make_registry();
    auto simulation = make_simulation(
        1, {FaultRule{CommandKey{2, 1}, Phase::submit, Fault::oom, true}});
    const auto descriptor = registry.find("mock");
    CHECK(descriptor.has_value());
    if (descriptor) {
      ScopedSimulationBinding binding(simulation);
      ellm_open_device_desc bad = make_desc<ellm_open_device_desc>();
      bad.device_out = nullptr;
      CHECK(descriptor.value().api.open_device(&bad) ==
            ELLM_STATUS_INVALID_ARGUMENT);
    }
    // The binding was consumed by the failed open, so this ordinary session
    // ignores the simulation cap and fault script.
    auto source = make_source();
    const ProfileRequest request = dense_request();
    const std::array<ProfileRequest, 1> choices{request};
    auto opened = registry.open("mock", source, choices);
    CHECK(opened.has_value());
    if (opened) {
      BackendSession &session = opened.value();
      const ellm_backend_api &api = session.domain().api();
      const ellm_handle source_seq = create_sequence(api, session);
      StepDriver step;
      CHECK(prepare_step(api, session, source_seq, 1, 0, 2, step));
      CHECK(submit_step(api, step) == ELLM_STATUS_OK);
      CHECK(step.outcome == ELLM_TX_ACCEPTED); // cap 1 did not apply
      ellm_completion completion{};
      CHECK(poll_terminal(api, step.event, completion));
      CHECK(completion.completion_state == ELLM_COMPLETION_OK);
      step.result = completion.result;
      release_driver(api, step);
      CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
      CHECK(session.close().has_value());
    }
    CHECK(simulation->snapshot().fault_hits == 0);
  }

  // Two threads, two simulations with distinct scripts and caps.
  std::shared_ptr<Simulation> first;
  std::shared_ptr<Simulation> second;
  std::thread worker_a([&]() {
    BackendRegistry registry = make_registry();
    const CommandKey key{2, 1};
    first = make_simulation(1u << 20,
                            {FaultRule{key, Phase::submit, Fault::oom, true}});
    auto source = make_source();
    const ProfileRequest request = dense_request();
    const std::array<ProfileRequest, 1> choices{request};
    ScopedSimulationBinding binding(first);
    auto opened = registry.open("mock", source, choices);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    const ellm_backend_api &api = session.domain().api();
    const ellm_handle source_seq = create_sequence(api, session);
    StepDriver step;
    CHECK(prepare_step(api, session, source_seq, 1, 0, 2, step));
    CHECK(submit_step(api, step) == ELLM_STATUS_RESOURCE_EXHAUSTED);
    CHECK(step.outcome == ELLM_TX_NO_WORK);
    CHECK(release_raw(api, step.candidate) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.plan) == ELLM_STATUS_OK);
    CHECK(release_raw(api, step.reservation) == ELLM_STATUS_OK);
    CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
    CHECK(session.close().has_value());
  });
  std::thread worker_b([&]() {
    BackendRegistry registry = make_registry();
    second = make_simulation(kPeakFull); // enough for one step, no fault
    auto source = make_source();
    const ProfileRequest request = dense_request();
    const std::array<ProfileRequest, 1> choices{request};
    ScopedSimulationBinding binding(second);
    auto opened = registry.open("mock", source, choices);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    const ellm_backend_api &api = session.domain().api();
    const ellm_handle source_seq = create_sequence(api, session);
    StepDriver step;
    CHECK(prepare_step(api, session, source_seq, 1, 0, 2, step));
    CHECK(submit_step(api, step) == ELLM_STATUS_OK);
    CHECK(step.outcome == ELLM_TX_ACCEPTED);
    ellm_completion completion{};
    CHECK(poll_terminal(api, step.event, completion));
    CHECK(completion.completion_state == ELLM_COMPLETION_OK);
    step.result = completion.result;
    release_driver(api, step);
    CHECK(release_raw(api, source_seq) == ELLM_STATUS_OK);
    CHECK(session.close().has_value());
  });
  worker_a.join();
  worker_b.join();
  CHECK(first && second);
  if (first && second) {
    CHECK(first->snapshot().fault_hits == 1);
    CHECK(second->snapshot().fault_hits == 0);
    CHECK(first->snapshot().live_bytes == 0);
    CHECK(second->snapshot().live_bytes == 0);
    edgellm::Json sessions = edgellm::Json::object();
    sessions["a_fault_hits"] = first->snapshot().fault_hits;
    sessions["b_fault_hits"] = second->snapshot().fault_hits;
    sessions["binding_cleared_on_failed_open"] = true;
    g_faults["two_sessions"] = std::move(sessions);
  }
}

} // namespace

int main() {
  test_replacement_peak();
  test_capacity_and_retry();
  test_fault_families();
  test_stale_after_reuse();
  test_two_sessions_and_binding();
  const bool ok = edgellm::test::failures == 0;
  g_faults["schema"] = 1;
  g_faults["case"] = "T-M2-05.faults";
  g_faults["ok"] = ok;
  g_faults["check_failures"] = edgellm::test::failures;
  edgellm::test::m205::write_result("faults", g_faults);
  if (edgellm::test::failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", edgellm::test::failures);
    return 1;
  }
  std::printf("T-M2-05.faults ok\n");
  return 0;
}

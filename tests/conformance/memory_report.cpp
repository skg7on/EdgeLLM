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

// T-M2-04.report: the ELLM_FEATURE_MEMORY_REPORT extension reuses the telemetry
// slot without disturbing legacy telemetry. quote_load returns a bounded
// estimate before materialization, changes reports ordered, scoped allocation
// facts that preserve across failed calls and after handle close until
// acknowledged, and sample marks unavailable observations explicitly. Per-
// allocation records distinguish two equal-sized KV roots. MemoryReport::from
// copies validated facts into bounded storage and rejects malformed, stale,
// replayed or unowned input.

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>

#include "execution/memory_report.hpp"
#include "test_support.hpp"

namespace {

using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::MemoryReport;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::StatusCode;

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

[[nodiscard]] ProfileRequest dense_request(std::uint32_t required) {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 64;
  request.context = 64;
  request.required_features = required;
  return request;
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

[[nodiscard]] edgellm::Result<BackendSession>
open_session(BackendRegistry &registry, const char *id,
             std::uint32_t required = ELLM_FEATURE_DENSE) {
  auto source = make_source();
  const ProfileRequest request = dense_request(required);
  const std::array<ProfileRequest, 1> choices{request};
  return registry.open(id, source, std::span<const ProfileRequest>(choices));
}

[[nodiscard]] BackendRegistry make_registry() {
  BackendRegistry registry;
  if (auto registered = edgellm::register_builtins(registry); !registered) {
    std::terminate();
  }
  return registry;
}

[[nodiscard]] ellm_memory_report_desc make_report(ellm_handle device,
                                                  std::uint32_t tag) {
  ellm_memory_report_desc desc{};
  desc.base.header.abi_version = ELLM_ABI_VERSION;
  desc.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  desc.base.device = device;
  desc.base.telemetry_out = nullptr;
  desc.tag = tag;
  desc.reserved = 0;
  return desc;
}

[[nodiscard]] ellm_status
query_changes(const ellm_backend_api &api, ellm_handle device,
              std::uint64_t acknowledged, ellm_memory_change *buffer,
              std::uint64_t capacity, std::uint64_t *count_out) {
  ellm_memory_report_desc desc =
      make_report(device, ELLM_MEMORY_REPORT_CHANGES);
  desc.acknowledged_serial = acknowledged;
  desc.changes = buffer;
  desc.change_capacity = capacity;
  desc.change_count_out = count_out;
  return api.telemetry(&desc.base);
}

[[nodiscard]] ellm_status fetch_changes(const ellm_backend_api &api,
                                        ellm_handle device,
                                        std::uint64_t acknowledged,
                                        std::vector<ellm_memory_change> &out) {
  out.clear();
  std::uint64_t count = 0;
  ellm_status status =
      query_changes(api, device, acknowledged, nullptr, 0, &count);
  if (status == ELLM_STATUS_OK) {
    return status;
  }
  if (status != ELLM_STATUS_RESOURCE_EXHAUSTED) {
    return status;
  }
  out.resize(static_cast<std::size_t>(count));
  status =
      query_changes(api, device, acknowledged, out.data(), out.size(), &count);
  out.resize(static_cast<std::size_t>(count));
  return status;
}

[[nodiscard]] std::uint64_t
acknowledge_all(const ellm_backend_api &api, ellm_handle device,
                std::uint64_t from,
                std::vector<ellm_memory_change> *records = nullptr) {
  std::vector<ellm_memory_change> batch;
  CHECK(fetch_changes(api, device, from, batch) == ELLM_STATUS_OK);
  std::uint64_t highest = from;
  for (const ellm_memory_change &change : batch) {
    if (change.serial > highest) {
      highest = change.serial;
    }
  }
  if (records != nullptr) {
    *records = std::move(batch);
  } else if (highest != from) {
    std::vector<ellm_memory_change> empty;
    CHECK(fetch_changes(api, device, highest, empty) == ELLM_STATUS_OK);
    CHECK(empty.empty());
  }
  return highest;
}

void release_handle(const ellm_backend_api &api, ellm_handle handle) {
  if (handle == ELLM_HANDLE_INVALID) {
    return;
  }
  ellm_release_desc desc = make_desc<ellm_release_desc>();
  desc.handle = handle;
  desc.kind = ellm_handle_kind(handle);
  CHECK(api.release(&desc) == ELLM_STATUS_OK);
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

struct BatchFixture {
  std::array<std::int32_t, 2> tokens{104, 105};
  std::array<std::uint32_t, 2> positions{0, 1};
  ellm_batch_item item{};
  ellm_batch_desc batch{};
};

[[nodiscard]] BatchFixture make_batch(ellm_handle model, ellm_handle sequence,
                                      std::uint64_t epoch) {
  BatchFixture fixture;
  fixture.item.request.slot = 1;
  fixture.item.request.generation = static_cast<std::uint32_t>(epoch);
  fixture.item.epoch = epoch;
  fixture.item.prior_kv = 0;
  fixture.item.query_count = 2;
  fixture.item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
  fixture.item.token_range = {0, 2};
  fixture.item.position_range = {0, 2};
  fixture.item.sequence_state = sequence;
  fixture.batch = make_desc<ellm_batch_desc>();
  fixture.batch.model = model;
  fixture.batch.layout_id = ELLM_LAYOUT_DENSE;
  fixture.batch.mode = ELLM_STATE_MODE_DENSE;
  fixture.batch.items = &fixture.item;
  fixture.batch.item_count = 1;
  fixture.batch.tokens = fixture.tokens.data();
  fixture.batch.token_count = fixture.tokens.size();
  fixture.batch.positions = fixture.positions.data();
  fixture.batch.position_count = fixture.positions.size();
  return fixture;
}

[[nodiscard]] ellm_memory_sample query_sample(const ellm_backend_api &api,
                                              ellm_handle device) {
  ellm_memory_sample sample{};
  init_output_header(sample);
  ellm_memory_report_desc desc = make_report(device, ELLM_MEMORY_REPORT_SAMPLE);
  desc.sample_out = &sample;
  CHECK(api.telemetry(&desc.base) == ELLM_STATUS_OK);
  return sample;
}

void test_quote_load(const char *id) {
  BackendRegistry registry = make_registry();
  auto opened = open_session(registry, id);
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();
  const ModelSource source = make_source();
  ellm_model_source abi_source = source.to_abi();
  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_memory_report_desc desc =
      make_report(session.device(), ELLM_MEMORY_REPORT_QUOTE_LOAD);
  desc.source = &abi_source;
  desc.estimate_out = &estimate;
  const ellm_status status = api.telemetry(&desc.base);
  CHECK(status == ELLM_STATUS_OK);
  if (id != std::string("mock")) {
    CHECK(estimate.resident_delta > 0);
  }
  CHECK(estimate.slots == 0);
  auto parsed = MemoryReport::from(desc);
  CHECK(parsed.has_value());
  if (parsed) {
    CHECK(parsed.value().kind() == MemoryReport::Kind::quote_load);
    CHECK(parsed.value().quote().extra_resident_bytes ==
          estimate.resident_delta);
    CHECK(parsed.value().manifest_path() == source.manifest_path());
    CHECK(parsed.value().fixture_path() == source.fixture_path());
  }

  // A missing or mismatched output header fails closed without writing.
  ellm_memory_report_desc bad =
      make_report(session.device(), ELLM_MEMORY_REPORT_QUOTE_LOAD);
  bad.source = &abi_source;
  ellm_memory_estimate short_estimate{};
  short_estimate.header.abi_version = ELLM_ABI_VERSION;
  short_estimate.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_header));
  bad.estimate_out = &short_estimate;
  CHECK(api.telemetry(&bad.base) == ELLM_STATUS_ABI_MISMATCH);
}

struct StepHandles {
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_handle candidate = ELLM_HANDLE_INVALID;
  ellm_handle event = ELLM_HANDLE_INVALID;
  ellm_handle result = ELLM_HANDLE_INVALID;
  ellm_memory_estimate estimate{};
};

// Runs one complete dense step and releases result -> event -> plan ->
// reservation, leaving the private candidate sequence alive for inspection.
[[nodiscard]] StepHandles run_step(const ellm_backend_api &api,
                                   const BackendSession &session,
                                   ellm_handle source, std::uint64_t epoch) {
  StepHandles out;
  BatchFixture fixture = make_batch(session.model(), source, epoch);
  init_output_header(out.estimate);
  ellm_estimate_desc estimate = make_desc<ellm_estimate_desc>();
  estimate.model = session.model();
  estimate.batch = &fixture.batch;
  estimate.estimate_out = &out.estimate;
  CHECK(api.estimate(&estimate) == ELLM_STATUS_OK);

  ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
  reserve.model = session.model();
  reserve.batch = &fixture.batch;
  reserve.estimate = &out.estimate;
  reserve.reservation_out = &out.reservation;
  CHECK(api.reserve(&reserve) == ELLM_STATUS_OK);

  ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
  prepare.model = session.model();
  prepare.reservation = out.reservation;
  prepare.batch = &fixture.batch;
  prepare.epoch = epoch;
  prepare.plan_out = &out.plan;
  CHECK(api.prepare(&prepare) == ELLM_STATUS_OK);

  out.candidate = create_sequence(api, session);
  CHECK(out.candidate != ELLM_HANDLE_INVALID);

  ellm_tx_submit_desc tx{};
  tx.base.header.abi_version = ELLM_ABI_VERSION;
  tx.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
  tx.base.plan = out.plan;
  tx.base.event_out = &out.event;
  tx.tag = ELLM_TX_SUBMIT;
  tx.reserved = 0;
  tx.candidate = out.candidate;
  std::uint32_t outcome = ELLM_TX_UNPROVEN;
  tx.outcome_out = &outcome;
  CHECK(api.submit(&tx.base) == ELLM_STATUS_OK);
  CHECK(outcome == ELLM_TX_ACCEPTED);

  ellm_completion completion{};
  for (int attempt = 0; attempt < 4; ++attempt) {
    init_output_header(completion);
    ellm_poll_desc poll = make_desc<ellm_poll_desc>();
    poll.event = out.event;
    poll.timeout_ns = 0;
    poll.completion_out = &completion;
    CHECK(api.poll(&poll) == ELLM_STATUS_OK);
    if (completion.completion_state != ELLM_COMPLETION_PENDING) {
      break;
    }
  }
  CHECK(completion.completion_state == ELLM_COMPLETION_OK);
  out.result = completion.result;
  CHECK(out.result != ELLM_HANDLE_INVALID);

  release_handle(api, out.result);
  release_handle(api, out.event);
  release_handle(api, out.plan);
  release_handle(api, out.reservation);
  out.result = ELLM_HANDLE_INVALID;
  out.event = ELLM_HANDLE_INVALID;
  out.plan = ELLM_HANDLE_INVALID;
  out.reservation = ELLM_HANDLE_INVALID;
  return out;
}

void test_changes_and_equal_size_replacement(const char *id) {
  BackendRegistry registry = make_registry();
  auto opened = open_session(registry, id, ELLM_FEATURE_DENSE);
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();
  const ellm_memory_sample baseline = query_sample(api, session.device());
  std::uint64_t acknowledged = acknowledge_all(api, session.device(), 0);

  const ellm_handle source = create_sequence(api, session);
  StepHandles first = run_step(api, session, source, 1);
  StepHandles second = run_step(api, session, source, 2);

  std::vector<ellm_memory_change> records;
  const std::uint64_t after_steps =
      acknowledge_all(api, session.device(), acknowledged, &records);
  acknowledged = after_steps;

  // Two distinct KV backing allocations of equal capacity (the old root and
  // its equal-size replacement). Aggregate counters cannot tell them apart.
  struct RootRecord {
    edgellm::AllocationId id{};
    std::uint64_t capacity_bytes = 0;
  };
  const ellm_memory_change *old_change = nullptr;
  const ellm_memory_change *replacement_change = nullptr;
  for (const ellm_memory_change &change : records) {
    if (change.kind != ELLM_MEMORY_CHANGE_ALLOCATION ||
        change.class_id != ELLM_MEMORY_CLASS_KV) {
      continue;
    }
    if (old_change == nullptr &&
        change.capacity_bytes == first.estimate.resident_delta) {
      old_change = &change;
    } else if (replacement_change == nullptr &&
               change.capacity_bytes == second.estimate.resident_delta) {
      replacement_change = &change;
    }
  }
  CHECK(old_change != nullptr && replacement_change != nullptr);
  if (old_change == nullptr || replacement_change == nullptr) {
    return;
  }
  const RootRecord old_root_record{
      edgellm::AllocationId{old_change->domain, old_change->arena,
                            old_change->index, old_change->generation},
      old_change->capacity_bytes};
  const RootRecord replacement_root_record{
      edgellm::AllocationId{
          replacement_change->domain, replacement_change->arena,
          replacement_change->index, replacement_change->generation},
      replacement_change->capacity_bytes};
  CHECK(old_root_record.id != replacement_root_record.id &&
        old_root_record.capacity_bytes ==
            replacement_root_record.capacity_bytes);
  const ellm_memory_change *old_root = old_change;
  const ellm_memory_change *replacement = replacement_change;

  // Releasing the first candidate frees exactly the old root while the equal
  // sized replacement keeps the aggregate byte count unchanged.
  const ellm_memory_sample before = query_sample(api, session.device());
  release_handle(api, first.candidate);
  // The aggregate byte count drops only by the old root's capacity even
  // though an equal-sized replacement of the same class remains live; the
  // records below are what prove which identity died.
  const ellm_memory_sample after = query_sample(api, session.device());
  CHECK(before.active_bytes >= first.estimate.resident_delta);
  CHECK(after.active_bytes ==
        before.active_bytes - first.estimate.resident_delta);
  std::vector<ellm_memory_change> released;
  acknowledged =
      acknowledge_all(api, session.device(), acknowledged, &released);
  bool old_released = false;
  bool replacement_released = false;
  for (const ellm_memory_change &change : released) {
    if (change.kind != ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE) {
      continue;
    }
    if (old_root != nullptr && change.index == old_root->index &&
        change.generation == old_root->generation) {
      old_released = true;
    }
    if (replacement != nullptr && change.index == replacement->index &&
        change.generation == replacement->generation) {
      replacement_released = true;
    }
  }
  CHECK(old_released);
  CHECK(!replacement_released);

  release_handle(api, second.candidate);
  release_handle(api, source);
  acknowledged = acknowledge_all(api, session.device(), acknowledged);
  const ellm_memory_sample drained = query_sample(api, session.device());
  CHECK(drained.active_bytes == baseline.active_bytes);
  (void)acknowledged;
}

void test_changes_preserved_and_preflight() {
  BackendRegistry registry = make_registry();
  auto opened = open_session(registry, "mock");
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();

  // Records already exist from the model load and one transaction.
  const ellm_handle source = create_sequence(api, session);
  StepHandles step = run_step(api, session, source, 1);

  // A short buffer reports the required count, refuses truncation and leaves
  // canaries and the change log untouched.
  std::uint64_t required = 0;
  CHECK(query_changes(api, session.device(), 0, nullptr, 0, &required) ==
        ELLM_STATUS_RESOURCE_EXHAUSTED);
  CHECK(required > 1);
  std::array<ellm_memory_change, 4> canaries{};
  for (ellm_memory_change &change : canaries) {
    std::memset(&change, 0xAB, sizeof(change));
  }
  std::uint64_t short_count = 0;
  CHECK(query_changes(api, session.device(), 0, canaries.data(), 1,
                      &short_count) == ELLM_STATUS_RESOURCE_EXHAUSTED);
  CHECK(short_count == required);
  const unsigned char *bytes =
      reinterpret_cast<const unsigned char *>(canaries.data());
  bool intact = true;
  for (std::size_t index = 0; index < sizeof(ellm_memory_change); ++index) {
    if (bytes[index] != 0xAB) {
      intact = false;
    }
  }
  CHECK(intact);

  // The failed call preserved the log: a correctly sized retry copies every
  // record once, in ascending serial order.
  std::vector<ellm_memory_change> batch;
  CHECK(fetch_changes(api, session.device(), 0, batch) == ELLM_STATUS_OK);
  CHECK(batch.size() == required);
  for (std::size_t index = 1; index < batch.size(); ++index) {
    CHECK(batch[index - 1].serial < batch[index].serial);
  }
  const std::uint64_t highest = batch.back().serial;

  // The same batch is replayed until the caller acknowledges it.
  std::vector<ellm_memory_change> replay;
  CHECK(fetch_changes(api, session.device(), 0, replay) == ELLM_STATUS_OK);
  CHECK(replay.size() == batch.size());

  // Acknowledging prunes only the acknowledged prefix.
  std::vector<ellm_memory_change> empty;
  CHECK(fetch_changes(api, session.device(), highest, empty) == ELLM_STATUS_OK);
  CHECK(empty.empty());

  // Changes after a handle closes stay available until acknowledged.
  release_handle(api, step.candidate);
  release_handle(api, source);
  std::vector<ellm_memory_change> closed;
  CHECK(fetch_changes(api, session.device(), highest, closed) ==
        ELLM_STATUS_OK);
  CHECK(!closed.empty());
  bool has_release = false;
  for (const ellm_memory_change &change : closed) {
    if (change.kind == ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE) {
      has_release = true;
    }
  }
  CHECK(has_release);
  const std::uint64_t newest = closed.back().serial;

  // An acknowledgement ahead of the recorded history is rejected.
  std::uint64_t count = 0;
  CHECK(query_changes(api, session.device(), newest + 100, nullptr, 0,
                      &count) == ELLM_STATUS_INVALID_ARGUMENT);
}

void test_gap_fails_closed() {
  BackendRegistry registry = make_registry();
  auto opened = open_session(registry, "mock");
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();
  const ellm_handle source = create_sequence(api, session);
  BatchFixture fixture = make_batch(session.model(), source, 1);

  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &fixture.batch;
  estimate_desc.estimate_out = &estimate;
  CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
  reserve.model = session.model();
  reserve.batch = &fixture.batch;
  reserve.estimate = &estimate;
  reserve.reservation_out = &reservation;
  CHECK(api.reserve(&reserve) == ELLM_STATUS_OK);

  // Prepare and release plans without acknowledging; each cycle adds an
  // allocation, a retire and a physical release. The bounded log overflows
  // and the oldest unacknowledged serials are lost.
  for (std::uint64_t epoch = 1; epoch <= 200; ++epoch) {
    ellm_handle plan = ELLM_HANDLE_INVALID;
    ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
    prepare.model = session.model();
    prepare.reservation = reservation;
    prepare.batch = &fixture.batch;
    prepare.epoch = epoch;
    prepare.plan_out = &plan;
    CHECK(api.prepare(&prepare) == ELLM_STATUS_OK);
    release_handle(api, plan);
  }

  std::uint64_t count = 0;
  CHECK(query_changes(api, session.device(), 0, nullptr, 0, &count) ==
        ELLM_STATUS_INTERNAL_INVARIANT);
  release_handle(api, reservation);
  release_handle(api, source);
}

void test_sample_availability(const char *id) {
  BackendRegistry registry = make_registry();
  auto opened = open_session(registry, id);
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();
  const ellm_memory_sample sample = query_sample(api, session.device());
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_ACTIVE) != 0);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_PEAK) != 0);
  CHECK(sample.active_bytes > 0);
  CHECK(sample.peak_bytes >= sample.active_bytes);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_SWAP) == 0);
  CHECK(sample.swap_bytes == 0);

  ellm_memory_report_desc desc =
      make_report(session.device(), ELLM_MEMORY_REPORT_SAMPLE);
  desc.sample_out = const_cast<ellm_memory_sample *>(&sample);
  auto parsed = MemoryReport::from(desc);
  CHECK(parsed.has_value());
  if (parsed) {
    CHECK(parsed.value().kind() == MemoryReport::Kind::sample);
    CHECK(parsed.value().sample().has(ELLM_MEMORY_SAMPLE_ACTIVE));
    CHECK(parsed.value().sample().active_bytes == sample.active_bytes);
  }
}

void test_memory_report_validation() {
  BackendRegistry registry = make_registry();
  auto opened = open_session(registry, "mock");
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  const ellm_backend_api &api = session.domain().api();
  const ellm_handle device = session.device();
  const std::uint32_t owner = ellm_handle_owner(device);

  // Two ordinary changes give a valid base batch to mutate.
  const ellm_handle source = create_sequence(api, session);
  StepHandles step = run_step(api, session, source, 1);
  std::vector<ellm_memory_change> records;
  CHECK(fetch_changes(api, device, 0, records) == ELLM_STATUS_OK);
  CHECK(records.size() >= 2);
  if (records.size() < 2) {
    return;
  }
  std::uint64_t count = records.size();
  ellm_memory_report_desc desc =
      make_report(device, ELLM_MEMORY_REPORT_CHANGES);
  desc.acknowledged_serial = 0;
  desc.changes = records.data();
  desc.change_capacity = records.size();
  desc.change_count_out = &count;

  auto valid = MemoryReport::from(desc);
  CHECK(valid.has_value());
  if (valid) {
    CHECK(valid.value().changes().size() == records.size());
    CHECK(valid.value().changes()[0].serial == records[0].serial);
    CHECK(valid.value().changes()[0].backing.generation ==
          records[0].generation);
  }

  const auto expect_code = [&](const ellm_memory_report_desc &value,
                               StatusCode code) {
    auto report = MemoryReport::from(value);
    CHECK(!report.has_value());
    if (!report) {
      CHECK(report.error().code() == code);
    }
  };

  // Header, tag, reserved word and device handle.
  {
    ellm_memory_report_desc bad = desc;
    bad.base.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_telemetry_desc));
    expect_code(bad, StatusCode::abi_mismatch);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.base.header.abi_version = 0x00020000u;
    expect_code(bad, StatusCode::abi_mismatch);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.reserved = 1;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.tag = 99;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.base.device = ELLM_HANDLE_INVALID;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.base.device = ellm_handle_make(ELLM_HANDLE_MODEL, owner, 1, 0);
    expect_code(bad, StatusCode::invalid_argument);
  }

  // Pointer/count pairs.
  {
    ellm_memory_report_desc bad = desc;
    bad.change_count_out = nullptr;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    std::uint64_t one = 1;
    bad.change_count_out = &one;
    bad.change_capacity = 0;
    bad.changes = nullptr;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.changes = nullptr;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    std::uint64_t too_many = MemoryReport::kMaxChanges + 1;
    bad.change_count_out = &too_many;
    bad.change_capacity = too_many;
    expect_code(bad, StatusCode::resource_exhausted);
  }

  // Replayed, stale or malformed records.
  {
    std::vector<ellm_memory_change> bad_records = records;
    bad_records[1].serial = bad_records[0].serial;
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    ellm_memory_report_desc bad = desc;
    bad.acknowledged_serial = records[0].serial;
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    std::vector<ellm_memory_change> bad_records = records;
    bad_records[0].generation = 0;
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    std::vector<ellm_memory_change> bad_records = records;
    bad_records[0].class_id = 9;
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    std::vector<ellm_memory_change> bad_records = records;
    bad_records[0].kind = 0;
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    std::vector<ellm_memory_change> bad_records = records;
    bad_records[0].reserved = 1;
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    std::vector<ellm_memory_change> bad_records = records;
    const std::uint32_t other_owner = owner == 250 ? 251 : owner + 1;
    bad_records[0].subject =
        ellm_handle_make(ELLM_HANDLE_DEVICE, other_owner, 1, 0);
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }
  {
    std::vector<ellm_memory_change> bad_records = records;
    bad_records[1].device_lifetime = bad_records[0].device_lifetime + 1;
    ellm_memory_report_desc bad = desc;
    bad.changes = bad_records.data();
    expect_code(bad, StatusCode::invalid_argument);
  }

  // Malformed sample observations: values behind unavailable flags and
  // unknown availability bits are rejected.
  {
    ellm_memory_sample sample = query_sample(api, device);
    ellm_memory_report_desc sample_desc =
        make_report(device, ELLM_MEMORY_REPORT_SAMPLE);
    sample_desc.sample_out = &sample;
    ellm_memory_sample bad = sample;
    bad.available |= 1u << 30;
    sample_desc.sample_out = &bad;
    expect_code(sample_desc, StatusCode::invalid_argument);
    bad = sample;
    bad.swap_bytes = 128; // SWAP availability bit is clear
    sample_desc.sample_out = &bad;
    expect_code(sample_desc, StatusCode::invalid_argument);
    bad = sample;
    bad.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_header));
    sample_desc.sample_out = &bad;
    expect_code(sample_desc, StatusCode::abi_mismatch);
  }

  // Quote descriptor validation.
  {
    const ModelSource source = make_source();
    ellm_model_source abi_source = source.to_abi();
    ellm_memory_estimate estimate{};
    init_output_header(estimate);
    ellm_memory_report_desc quote_desc =
        make_report(device, ELLM_MEMORY_REPORT_QUOTE_LOAD);
    quote_desc.source = &abi_source;
    quote_desc.estimate_out = &estimate;
    CHECK(api.telemetry(&quote_desc.base) == ELLM_STATUS_OK);
    CHECK(MemoryReport::from(quote_desc).has_value());
    ellm_memory_report_desc bad = quote_desc;
    bad.source = nullptr;
    expect_code(bad, StatusCode::invalid_argument);
    bad = quote_desc;
    bad.estimate_out = nullptr;
    expect_code(bad, StatusCode::invalid_argument);
  }

  release_handle(api, step.candidate);
  release_handle(api, source);
}

// Minimal unextended/lying backend table used for the negotiation checks.
namespace fake {

std::uint32_t g_feature_flags = ELLM_FEATURE_DENSE;
int g_load_calls = 0;

ellm_status open_device(const ellm_open_device_desc *desc) noexcept {
  if (desc == nullptr || desc->device_out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  *desc->device_out = ellm_handle_make(ELLM_HANDLE_DEVICE, 1, 1, 0);
  return ELLM_STATUS_OK;
}

ellm_status probe(const ellm_probe_desc *desc) noexcept {
  if (desc == nullptr || desc->count_out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  ellm_model_caps row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(row));
  row.state_mode = ELLM_STATE_MODE_DENSE;
  row.layout_id = ELLM_LAYOUT_DENSE;
  row.dtype = ELLM_DTYPE_F32;
  row.max_batch = 1;
  row.max_query = 64;
  row.max_context = 64;
  row.feature_flags = g_feature_flags;
  if (desc->capacity < 1) {
    *desc->count_out = 1;
    return ELLM_STATUS_RESOURCE_EXHAUSTED;
  }
  if (desc->profiles == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  desc->profiles[0] = row;
  *desc->count_out = 1;
  return ELLM_STATUS_OK;
}

ellm_status load_model(const ellm_load_model_desc *desc) noexcept {
  ++g_load_calls;
  if (desc == nullptr || desc->model_out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  *desc->model_out = ellm_handle_make(ELLM_HANDLE_MODEL, 1, 1, 0);
  return ELLM_STATUS_OK;
}

ellm_status model_caps(const ellm_model_caps_desc *desc) noexcept {
  if (desc == nullptr || desc->count_out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(row));
  row.caps.header.abi_version = ELLM_ABI_VERSION;
  row.caps.header.struct_size = static_cast<std::uint32_t>(sizeof(row.caps));
  row.caps.state_mode = ELLM_STATE_MODE_DENSE;
  row.caps.layout_id = ELLM_LAYOUT_DENSE;
  row.caps.dtype = ELLM_DTYPE_F32;
  row.caps.max_batch = 1;
  row.caps.max_query = 64;
  row.caps.max_context = 64;
  row.caps.feature_flags = g_feature_flags;
  row.vocab_size = 16;
  if (desc->capacity < 1) {
    *desc->count_out = 1;
    return ELLM_STATUS_RESOURCE_EXHAUSTED;
  }
  if (desc->profiles == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  desc->profiles[0] = row;
  *desc->count_out = 1;
  return ELLM_STATUS_OK;
}

ellm_status release(const ellm_release_desc *) noexcept {
  return ELLM_STATUS_OK;
}

template <typename Desc> ellm_status stub(const Desc *) noexcept {
  return ELLM_STATUS_OK;
}

ellm_status legacy_telemetry(const ellm_telemetry_desc *desc) noexcept {
  if (desc == nullptr || desc->telemetry_out == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (desc->header.struct_size !=
      static_cast<std::uint32_t>(sizeof(ellm_telemetry_desc))) {
    // An unextended backend rejects the memory-report extension.
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  ellm_telemetry &out = *desc->telemetry_out;
  if (ellm_check_header(&out.header, static_cast<std::uint32_t>(sizeof(
                                         ellm_telemetry))) != ELLM_STATUS_OK) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  out.live_devices = 1;
  return ELLM_STATUS_OK;
}

[[nodiscard]] ellm_backend_api table(std::uint32_t provided) {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<std::uint32_t>(sizeof(api));
  api.provided_features = provided;
  api.open_device = &open_device;
  api.probe = &probe;
  api.load_model = &load_model;
  api.model_caps = &model_caps;
  api.create_sequence = &stub<ellm_create_sequence_desc>;
  api.reserve = &stub<ellm_reserve_desc>;
  api.estimate = &stub<ellm_estimate_desc>;
  api.prepare = &stub<ellm_prepare_desc>;
  api.submit = &stub<ellm_submit_desc>;
  api.poll = &stub<ellm_poll_desc>;
  api.read_result = &stub<ellm_read_result_desc>;
  api.read_selection = &stub<ellm_read_selection_desc>;
  api.release = &release;
  api.telemetry = &legacy_telemetry;
  api.drain = &stub<ellm_drain_desc>;
  return api;
}

} // namespace fake

void test_feature_bits_and_legacy_telemetry() {
  // Legacy registration: the table does not provide the memory-report
  // extension. A legacy caller still opens and plain telemetry works; a
  // caller requiring the bit is refused before the model loads.
  {
    BackendRegistry registry;
    fake::g_feature_flags = ELLM_FEATURE_DENSE;
    fake::g_load_calls = 0;
    CHECK(registry
              .add(edgellm::BackendDescriptor{
                  .id = "unextended", .device = "cpu", .api = fake::table(0)})
              .has_value());
    auto legacy = open_session(registry, "unextended");
    CHECK(legacy.has_value());
    CHECK(fake::g_load_calls == 1);
    if (legacy) {
      ellm_telemetry telemetry{};
      init_output_header(telemetry);
      ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
      desc.device = legacy.value().device();
      desc.telemetry_out = &telemetry;
      CHECK(legacy.value().domain().api().telemetry(&desc) == ELLM_STATUS_OK);
      CHECK(telemetry.live_devices == 1);
    }
    const int before = fake::g_load_calls;
    auto governed =
        open_session(registry, "unextended",
                     ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT);
    CHECK(!governed.has_value());
    if (!governed) {
      CHECK(governed.error().code() == StatusCode::unsupported_capability);
    }
    CHECK(fake::g_load_calls == before);

    // First-fit negotiation skips an alternative whose required extension the
    // table cannot provide and selects a later compatible choice after load.
    auto probed = registry.open_device("unextended");
    CHECK(probed.has_value());
    if (probed) {
      const std::array<ProfileRequest, 2> alternatives{
          dense_request(ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT),
          dense_request(ELLM_FEATURE_DENSE)};
      const ModelSource load_source = make_source();
      auto selected = std::move(probed.value()).load(load_source, alternatives);
      CHECK(selected.has_value());
      if (selected) {
        CHECK(selected.value().profile().choice_index == 1);
      }
      CHECK(fake::g_load_calls == before + 1);
    }
  }

  // A profile row advertising an extension the table does not provide fails
  // closed before any model load.
  {
    BackendRegistry registry;
    fake::g_feature_flags = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT;
    fake::g_load_calls = 0;
    CHECK(registry
              .add(edgellm::BackendDescriptor{
                  .id = "lying", .device = "cpu", .api = fake::table(0)})
              .has_value());
    auto opened = open_session(registry, "lying", ELLM_FEATURE_DENSE);
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::internal_invariant);
    }
    CHECK(fake::g_load_calls == 0);
  }

  // Built-in tables provide the extension: a caller requiring the bit opens
  // successfully and the original telemetry operation still answers.
  {
    BackendRegistry registry = make_registry();
    auto opened = open_session(registry, "mock",
                               ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    ellm_telemetry telemetry{};
    init_output_header(telemetry);
    ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
    desc.device = opened.value().device();
    desc.telemetry_out = &telemetry;
    CHECK(opened.value().domain().api().telemetry(&desc) == ELLM_STATUS_OK);
    CHECK(telemetry.live_devices == 1 && telemetry.live_models == 1);
  }
}

} // namespace

int main() {
  test_quote_load("mock");
  test_quote_load("cpu_ref");
  test_changes_and_equal_size_replacement("mock");
  test_changes_and_equal_size_replacement("cpu_ref");
  test_changes_preserved_and_preflight();
  test_gap_fails_closed();
  test_sample_availability("mock");
  test_sample_availability("cpu_ref");
  test_memory_report_validation();
  test_feature_bits_and_legacy_telemetry();
  return edgellm::test::failures == 0 ? 0 : 1;
}

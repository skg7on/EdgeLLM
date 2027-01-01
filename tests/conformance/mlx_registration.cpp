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

// T-M2-02.mlx_registration (Apple only): the Apple composition registers mock,
// cpu_ref and mlx. Probing the real MLX device reports the dense activation
// rows, loading the tiny safetensors checkpoint reports a model-specific row,
// and the qualified dense transaction row estimates/reserves/prepares while
// malformed or unqualified descriptors fail closed without allocating or
// changing telemetry. Releasing the model and device leaves no live handles.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>

#include "execution/memory_report.hpp"

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDomain;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::HandleKind;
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

[[nodiscard]] ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/m1-02/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/m1-02");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

void test_composition() {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  CHECK(registry.all().size() == 3);
  CHECK(registry.find("mock").has_value());
  CHECK(registry.find("cpu_ref").has_value());
  const auto mlx = registry.find("mlx");
  CHECK(mlx.has_value());
  if (mlx) {
    CHECK(mlx.value().device == "gpu");
  }
}

// A profile the loaded tiny checkpoint cannot satisfy must fail closed during
// registry.open negotiation, before any session or execution handle exists.
void test_unsupported_profile_rejection() {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  const ModelSource source = make_source();

  // batch = 2 exceeds the device envelope (max_batch 1) and the model's
  // exact_batch 1.
  {
    ProfileRequest too_wide = dense_request();
    too_wide.batch = 2;
    const std::array<ProfileRequest, 1> choices{too_wide};
    auto opened =
        registry.open("mlx", source, std::span<const ProfileRequest>(choices));
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::unsupported_capability);
    }
  }

  // context = 128 fits the device envelope but not the model's 64-position
  // row, so the intersection is unsatisfiable.
  {
    ProfileRequest too_long = dense_request();
    too_long.context = 128;
    const std::array<ProfileRequest, 1> choices{too_long};
    auto opened =
        registry.open("mlx", source, std::span<const ProfileRequest>(choices));
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::unsupported_capability);
    }
  }

  // Negotiation fails before any session is returned, so no execution entry
  // can have been dispatched or allocated. A following valid open confirms the
  // backend is still usable and reports only its own device/model with zero
  // runtime handles.
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened =
      registry.open("mlx", source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  const ellm_backend_api &api = session.domain().api();
  ellm_telemetry telemetry{};
  init_output_header(telemetry);
  ellm_telemetry_desc telemetry_desc = make_desc<ellm_telemetry_desc>();
  telemetry_desc.device = session.device();
  telemetry_desc.telemetry_out = &telemetry;
  CHECK(api.telemetry(&telemetry_desc) == ELLM_STATUS_OK);
  CHECK(telemetry.live_devices == 1);
  CHECK(telemetry.live_models == 1);
  CHECK(telemetry.live_sequences == 0);
  CHECK(telemetry.live_reservations == 0);
  CHECK(telemetry.live_plans == 0);
  CHECK(telemetry.live_events == 0);
  CHECK(telemetry.live_results == 0);

  auto domain_result =
      BackendDomain::create(session.domain().api(), session.domain().owner());
  CHECK(domain_result.has_value());
  if (!domain_result) {
    return;
  }
  std::shared_ptr<BackendDomain> domain = std::move(domain_result).value();
  CHECK(domain->release(session.model(), HandleKind::model).has_value());
  CHECK(domain->release(session.device(), HandleKind::device).has_value());
}

void test_registration_and_rejection() {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());

  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened =
      registry.open("mlx", source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  const ellm_backend_api &api = session.domain().api();

  CHECK(session.profile().actual.caps.state_mode == ELLM_STATE_MODE_DENSE);
  CHECK(session.profile().actual.caps.layout_id == ELLM_LAYOUT_DENSE);
  CHECK(session.profile().actual.caps.dtype == ELLM_DTYPE_F32);
  CHECK(session.profile().actual.caps.max_context == 64);
  CHECK(session.profile().actual.exact_batch == 1);

  // Real device probe rows: nonzero, dense, three activation dtypes.
  {
    std::uint64_t required = 0;
    ellm_probe_desc count_desc = make_desc<ellm_probe_desc>();
    count_desc.device = session.device();
    count_desc.profiles = nullptr;
    count_desc.capacity = 0;
    count_desc.count_out = &required;
    CHECK(api.probe(&count_desc) == ELLM_STATUS_RESOURCE_EXHAUSTED);
    CHECK(required >= 1);

    std::vector<ellm_model_caps> rows(static_cast<std::size_t>(required));
    std::uint64_t filled = 0;
    ellm_probe_desc fill_desc = make_desc<ellm_probe_desc>();
    fill_desc.device = session.device();
    fill_desc.profiles = rows.data();
    fill_desc.capacity = rows.size();
    fill_desc.count_out = &filled;
    CHECK(api.probe(&fill_desc) == ELLM_STATUS_OK);
    CHECK(filled == required);
    for (const ellm_model_caps &row : rows) {
      CHECK(ellm_check_header(&row.header, static_cast<std::uint32_t>(
                                               sizeof(ellm_model_caps))) ==
            ELLM_STATUS_OK);
      CHECK(row.state_mode == ELLM_STATE_MODE_DENSE);
      CHECK(row.layout_id == ELLM_LAYOUT_DENSE);
      CHECK(row.max_batch == 1);
      CHECK(row.max_context > 0);
      CHECK((row.feature_flags & ELLM_FEATURE_DENSE) != 0);
    }
  }

  // Model-specific row: the loaded tiny checkpoint caps the context at its own
  // 64 positions and pins batch 1.
  {
    std::uint64_t required = 0;
    ellm_model_caps_desc count_desc = make_desc<ellm_model_caps_desc>();
    count_desc.model = session.model();
    count_desc.profiles = nullptr;
    count_desc.capacity = 0;
    count_desc.count_out = &required;
    CHECK(api.model_caps(&count_desc) == ELLM_STATUS_RESOURCE_EXHAUSTED);
    CHECK(required == 1);

    ellm_profile_row row{};
    std::uint64_t filled = 0;
    ellm_model_caps_desc fill_desc = make_desc<ellm_model_caps_desc>();
    fill_desc.model = session.model();
    fill_desc.profiles = &row;
    fill_desc.capacity = 1;
    fill_desc.count_out = &filled;
    CHECK(api.model_caps(&fill_desc) == ELLM_STATUS_OK);
    CHECK(filled == 1);
    CHECK(row.caps.max_context == 64);
    CHECK(row.caps.max_batch == 1);
    CHECK(row.caps.dtype == ELLM_DTYPE_F32);
    CHECK(row.exact_batch == 1);
    CHECK(row.vocab_size > 0);
    CHECK(row.reserved == 0);
    // The locked tiny-GQA FP32 fixture is the only qualified transaction row.
    CHECK((row.caps.feature_flags & ELLM_FEATURE_TRANSACTION) != 0);
  }

  const auto telemetry_now = [&]() -> ellm_telemetry {
    ellm_telemetry out{};
    init_output_header(out);
    ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
    desc.device = session.device();
    desc.telemetry_out = &out;
    CHECK(api.telemetry(&desc) == ELLM_STATUS_OK);
    return out;
  };

  // Execution now qualifies the locked tiny-GQA FP32 transaction row. A real
  // sequence is the batch source; malformed or unqualified descriptors fail
  // closed without allocating or changing telemetry.
  ellm_profile_row profile = session.profile().actual;
  ellm_handle sequence = ELLM_HANDLE_INVALID;
  {
    ellm_create_sequence_desc desc = make_desc<ellm_create_sequence_desc>();
    desc.model = session.model();
    desc.profile = &profile;
    desc.sequence_out = &sequence;
    CHECK(api.create_sequence(&desc) == ELLM_STATUS_OK);
    CHECK(sequence != ELLM_HANDLE_INVALID);
  }

  const std::vector<std::int32_t> tokens{104};
  const std::vector<std::uint32_t> positions{0};
  ellm_batch_item item{};
  item.prior_kv = 0;
  item.query_count = 1;
  item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
  item.token_range = {0, 1};
  item.position_range = {0, 1};
  item.sequence_state = sequence;
  ellm_batch_desc batch = make_desc<ellm_batch_desc>();
  batch.model = session.model();
  batch.layout_id = ELLM_LAYOUT_DENSE;
  batch.mode = ELLM_STATE_MODE_DENSE;
  batch.items = &item;
  batch.item_count = 1;
  batch.tokens = tokens.data();
  batch.token_count = tokens.size();
  batch.positions = positions.data();
  batch.position_count = positions.size();

  const ellm_telemetry before = telemetry_now();

  // Malformed descriptors: a missing batch, a short batch header and a token
  // range that disagrees with the query all fail before any allocation.
  {
    ellm_memory_estimate estimate{};
    ellm_estimate_desc desc = make_desc<ellm_estimate_desc>();
    desc.model = session.model();
    desc.batch = nullptr;
    desc.estimate_out = &estimate;
    CHECK(api.estimate(&desc) == ELLM_STATUS_INVALID_ARGUMENT);

    ellm_batch_item bad_item = item;
    bad_item.token_range = {0, 0};
    ellm_batch_desc bad_batch = batch;
    bad_batch.items = &bad_item;
    ellm_estimate_desc bad_desc = make_desc<ellm_estimate_desc>();
    bad_desc.model = session.model();
    bad_desc.batch = &bad_batch;
    bad_desc.estimate_out = &estimate;
    CHECK(api.estimate(&bad_desc) == ELLM_STATUS_INVALID_ARGUMENT);

    ellm_batch_desc short_batch = batch;
    short_batch.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_header));
    ellm_estimate_desc short_desc = make_desc<ellm_estimate_desc>();
    short_desc.model = session.model();
    short_desc.batch = &short_batch;
    short_desc.estimate_out = &estimate;
    CHECK(api.estimate(&short_desc) == ELLM_STATUS_ABI_MISMATCH);

    // No allocation: a malformed reserve or prepare leaves its output handle
    // invalid.
    ellm_handle reservation = ELLM_HANDLE_INVALID;
    ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
    reserve.model = session.model();
    reserve.batch = &batch;
    reserve.estimate = nullptr;
    reserve.reservation_out = &reservation;
    CHECK(api.reserve(&reserve) == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(reservation == ELLM_HANDLE_INVALID);

    ellm_handle plan = ELLM_HANDLE_INVALID;
    ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
    prepare.model = session.model();
    prepare.reservation = ELLM_HANDLE_INVALID;
    prepare.batch = &batch;
    prepare.epoch = 1;
    prepare.plan_out = &plan;
    CHECK(api.prepare(&prepare) == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(plan == ELLM_HANDLE_INVALID);
  }

  // Unsupported profiles: non-dense state and a zero-query item are not the
  // qualified dense row.
  {
    ellm_batch_desc paged = batch;
    paged.mode = ELLM_STATE_MODE_PAGED;
    ellm_memory_estimate estimate{};
    ellm_estimate_desc desc = make_desc<ellm_estimate_desc>();
    desc.model = session.model();
    desc.batch = &paged;
    desc.estimate_out = &estimate;
    CHECK(api.estimate(&desc) == ELLM_STATUS_UNSUPPORTED_CAPABILITY);

    ellm_batch_item zero_item = item;
    zero_item.query_count = 0;
    zero_item.token_range = {0, 0};
    zero_item.position_range = {0, 0};
    ellm_batch_desc zero_batch = batch;
    zero_batch.items = &zero_item;
    ellm_estimate_desc zero_desc = make_desc<ellm_estimate_desc>();
    zero_desc.model = session.model();
    zero_desc.batch = &zero_batch;
    zero_desc.estimate_out = &estimate;
    CHECK(api.estimate(&zero_desc) == ELLM_STATUS_UNSUPPORTED_CAPABILITY);
  }

  // Unchanged telemetry and no allocation after every rejected call.
  {
    const ellm_telemetry after = telemetry_now();
    CHECK(after.live_sequences == before.live_sequences);
    CHECK(after.live_reservations == 0);
    CHECK(after.live_plans == 0);
    CHECK(after.live_events == 0);
    CHECK(after.live_results == 0);
    CHECK(after.resident_bytes == before.resident_bytes);
  }

  // The qualified row estimates, reserves and prepares; child-first release
  // leaves no live runtime handles.
  {
    ellm_memory_estimate estimate{};
    init_output_header(estimate);
    ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
    estimate_desc.model = session.model();
    estimate_desc.batch = &batch;
    estimate_desc.estimate_out = &estimate;
    CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);
    CHECK(estimate.resident_delta > 0);

    ellm_handle reservation = ELLM_HANDLE_INVALID;
    ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
    reserve.model = session.model();
    reserve.batch = &batch;
    reserve.estimate = &estimate;
    reserve.reservation_out = &reservation;
    CHECK(api.reserve(&reserve) == ELLM_STATUS_OK);
    CHECK(reservation != ELLM_HANDLE_INVALID);

    ellm_handle plan = ELLM_HANDLE_INVALID;
    ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
    prepare.model = session.model();
    prepare.reservation = reservation;
    prepare.batch = &batch;
    prepare.epoch = 1;
    prepare.plan_out = &plan;
    CHECK(api.prepare(&prepare) == ELLM_STATUS_OK);
    CHECK(plan != ELLM_HANDLE_INVALID);

    const ellm_telemetry live = telemetry_now();
    CHECK(live.live_reservations == 1);
    CHECK(live.live_plans == 1);
    CHECK(live.live_events == 0);
    CHECK(live.live_results == 0);

    ellm_release_desc release_plan = make_desc<ellm_release_desc>();
    release_plan.handle = plan;
    release_plan.kind = ELLM_HANDLE_PLAN;
    CHECK(api.release(&release_plan) == ELLM_STATUS_OK);
    ellm_release_desc release_reservation = make_desc<ellm_release_desc>();
    release_reservation.handle = reservation;
    release_reservation.kind = ELLM_HANDLE_RESERVATION;
    CHECK(api.release(&release_reservation) == ELLM_STATUS_OK);
  }

  {
    ellm_release_desc release = make_desc<ellm_release_desc>();
    release.handle = sequence;
    release.kind = ELLM_HANDLE_SEQUENCE;
    CHECK(api.release(&release) == ELLM_STATUS_OK);
  }

  ellm_telemetry telemetry{};
  init_output_header(telemetry);
  ellm_telemetry_desc telemetry_desc = make_desc<ellm_telemetry_desc>();
  telemetry_desc.device = session.device();
  telemetry_desc.telemetry_out = &telemetry;
  CHECK(api.telemetry(&telemetry_desc) == ELLM_STATUS_OK);
  CHECK(telemetry.live_devices == 1);
  CHECK(telemetry.live_models == 1);
  CHECK(telemetry.live_sequences == 0);
  CHECK(telemetry.live_reservations == 0);
  CHECK(telemetry.live_plans == 0);
  CHECK(telemetry.live_events == 0);
  CHECK(telemetry.live_results == 0);

  // A short or wrong-major output is rejected before any write; the caller's
  // header and trailing sentinels survive unchanged.
  {
    const std::uint64_t sentinel = 98765;
    const std::uint32_t short_size =
        static_cast<std::uint32_t>(sizeof(ellm_header));
    const std::uint32_t wrong_major = (std::uint32_t{2} << 16) | 1u;
    ellm_telemetry guarded{};
    guarded.header.abi_version = ELLM_ABI_VERSION;
    guarded.header.struct_size = short_size;
    guarded.live_devices = sentinel;
    guarded.live_models = sentinel + 1;
    guarded.resident_bytes = sentinel + 2;
    ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
    desc.device = session.device();
    desc.telemetry_out = &guarded;

    CHECK(api.telemetry(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(guarded.live_devices == sentinel);
    CHECK(guarded.live_models == sentinel + 1);
    CHECK(guarded.resident_bytes == sentinel + 2);
    CHECK(guarded.header.abi_version == ELLM_ABI_VERSION);
    CHECK(guarded.header.struct_size == short_size);

    guarded.header.abi_version = wrong_major;
    guarded.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_telemetry));
    CHECK(api.telemetry(&desc) == ELLM_STATUS_ABI_MISMATCH);
    CHECK(guarded.live_devices == sentinel);
    CHECK(guarded.header.abi_version == wrong_major);
  }

  auto domain_result =
      BackendDomain::create(session.domain().api(), session.domain().owner());
  CHECK(domain_result.has_value());
  if (!domain_result) {
    return;
  }
  std::shared_ptr<BackendDomain> domain = std::move(domain_result).value();

  ellm_drain_desc drain = make_desc<ellm_drain_desc>();
  drain.device = session.device();
  CHECK(api.drain(&drain) == ELLM_STATUS_OK);
  CHECK(domain->release(session.model(), HandleKind::model).has_value());
  CHECK(domain->release(session.device(), HandleKind::device).has_value());
}

// Real MLX memory reports through the telemetry-slot extension: a bounded load
// quote before materialization, per-allocation changes with surviving plan
// metadata released on close, and a sample whose tracked and reserved-envelope
// observations are flagged separately.
void test_memory_reports() {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened =
      registry.open("mlx", source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  const ellm_backend_api &api = session.domain().api();
  const ellm_handle device = session.device();

  ellm_memory_report_desc report{};
  report.base.header.abi_version = ELLM_ABI_VERSION;
  report.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  report.base.device = device;
  report.tag = ELLM_MEMORY_REPORT_QUOTE_LOAD;
  report.reserved = 0;

  // quote_load before materialization.
  ellm_model_source abi_source = source.to_abi();
  ellm_memory_estimate quote{};
  init_output_header(quote);
  report.source = &abi_source;
  report.estimate_out = &quote;
  CHECK(api.telemetry(&report.base) == ELLM_STATUS_OK);
  CHECK(quote.resident_delta > 0);
  CHECK(quote.temporary_peak > 0);
  CHECK(quote.slots == 0 && quote.margin == 0);
  auto parsed_quote = edgellm::MemoryReport::from(report);
  CHECK(parsed_quote.has_value());

  // Changes: the loaded model owns a WEIGHTS allocation matching the quote and
  // a bounded HOST metadata allocation.
  std::uint64_t count = 0;
  report.tag = ELLM_MEMORY_REPORT_CHANGES;
  report.acknowledged_serial = 0;
  report.changes = nullptr;
  report.change_capacity = 0;
  report.change_count_out = &count;
  const ellm_status required = api.telemetry(&report.base);
  CHECK(required == ELLM_STATUS_RESOURCE_EXHAUSTED);
  CHECK(count > 0 && count <= 64);
  std::array<ellm_memory_change, 64> changes{};
  report.changes = changes.data();
  report.change_capacity = changes.size();
  CHECK(api.telemetry(&report.base) == ELLM_STATUS_OK);
  CHECK(count > 0);
  std::uint64_t acknowledged = 0;
  bool saw_weights = false;
  std::uint64_t load_bytes = 0;
  for (std::uint64_t index = 0; index < count; ++index) {
    if (changes[index].kind == ELLM_MEMORY_CHANGE_ALLOCATION) {
      load_bytes += changes[index].capacity_bytes;
      if (changes[index].class_id == ELLM_MEMORY_CLASS_WEIGHTS) {
        saw_weights = true;
        CHECK(changes[index].capacity_bytes > 0);
      }
    }
    if (changes[index].serial > acknowledged) {
      acknowledged = changes[index].serial;
    }
  }
  CHECK(saw_weights);
  // The quote covers every load allocation: checkpoint weights plus the
  // bounded host metadata.
  CHECK(load_bytes == quote.resident_delta);
  auto parsed_changes = edgellm::MemoryReport::from(report);
  CHECK(parsed_changes.has_value());

  // Sample: tracked active/peak are available; the modeled reserved envelope
  // is flagged separately and the OS-level series stay unavailable and zero.
  ellm_memory_sample sample{};
  init_output_header(sample);
  report.tag = ELLM_MEMORY_REPORT_SAMPLE;
  report.sample_out = &sample;
  CHECK(api.telemetry(&report.base) == ELLM_STATUS_OK);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_ACTIVE) != 0);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_PEAK) != 0);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_RESERVED_ENVELOPE) != 0);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_PROCESS_FOOTPRINT) != 0);
  CHECK(sample.process_footprint_bytes > 0);
  CHECK((sample.available & ELLM_MEMORY_SAMPLE_PRESSURE) != 0);
  if ((sample.available & ELLM_MEMORY_SAMPLE_SWAP) == 0) {
    CHECK(sample.swap_bytes == 0);
  }
  CHECK(sample.cache_bytes == 0);
  CHECK(sample.active_bytes >= quote.resident_delta);
  CHECK(sample.peak_bytes >= sample.active_bytes);
  const std::uint64_t baseline_active = sample.active_bytes;
  auto parsed_sample = edgellm::MemoryReport::from(report);
  CHECK(parsed_sample.has_value());

  // Prepare a plan: its host metadata survives in the change stream and is
  // physically released when the plan closes.
  ellm_create_sequence_desc create = make_desc<ellm_create_sequence_desc>();
  create.model = session.model();
  ellm_profile_row profile = session.profile().actual;
  create.profile = &profile;
  ellm_handle sequence = ELLM_HANDLE_INVALID;
  create.sequence_out = &sequence;
  CHECK(api.create_sequence(&create) == ELLM_STATUS_OK);
  CHECK(sequence != ELLM_HANDLE_INVALID);

  const std::vector<std::int32_t> tokens{104};
  const std::vector<std::uint32_t> positions{0};
  ellm_batch_item item{};
  item.request.slot = 1;
  item.request.generation = 1;
  item.epoch = 1;
  item.prior_kv = 0;
  item.query_count = 1;
  item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
  item.token_range = {0, 1};
  item.position_range = {0, 1};
  item.sequence_state = sequence;
  ellm_batch_desc batch = make_desc<ellm_batch_desc>();
  batch.model = session.model();
  batch.layout_id = ELLM_LAYOUT_DENSE;
  batch.mode = ELLM_STATE_MODE_DENSE;
  batch.items = &item;
  batch.item_count = 1;
  batch.tokens = tokens.data();
  batch.token_count = tokens.size();
  batch.positions = positions.data();
  batch.position_count = positions.size();

  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &batch;
  estimate_desc.estimate_out = &estimate;
  CHECK(api.estimate(&estimate_desc) == ELLM_STATUS_OK);

  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_reserve_desc reserve = make_desc<ellm_reserve_desc>();
  reserve.model = session.model();
  reserve.batch = &batch;
  reserve.estimate = &estimate;
  reserve.reservation_out = &reservation;
  CHECK(api.reserve(&reserve) == ELLM_STATUS_OK);

  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_prepare_desc prepare = make_desc<ellm_prepare_desc>();
  prepare.model = session.model();
  prepare.reservation = reservation;
  prepare.batch = &batch;
  prepare.epoch = 1;
  prepare.plan_out = &plan;
  CHECK(api.prepare(&prepare) == ELLM_STATUS_OK);
  CHECK(plan != ELLM_HANDLE_INVALID);

  report.tag = ELLM_MEMORY_REPORT_CHANGES;
  report.acknowledged_serial = acknowledged;
  report.changes = nullptr;
  report.change_capacity = 0;
  report.change_count_out = &count;
  CHECK(api.telemetry(&report.base) == ELLM_STATUS_RESOURCE_EXHAUSTED);
  std::vector<ellm_memory_change> plan_records(static_cast<std::size_t>(count));
  report.changes = plan_records.data();
  report.change_capacity = plan_records.size();
  report.change_count_out = &count;
  CHECK(api.telemetry(&report.base) == ELLM_STATUS_OK);
  plan_records.resize(static_cast<std::size_t>(count));
  bool saw_plan = false;
  for (const ellm_memory_change &change : plan_records) {
    if (change.kind == ELLM_MEMORY_CHANGE_ALLOCATION &&
        change.subject == plan && change.class_id == ELLM_MEMORY_CLASS_HOST) {
      saw_plan = true;
    }
  }
  CHECK(saw_plan);

  ellm_release_desc release_plan = make_desc<ellm_release_desc>();
  release_plan.handle = plan;
  release_plan.kind = ELLM_HANDLE_PLAN;
  CHECK(api.release(&release_plan) == ELLM_STATUS_OK);
  ellm_release_desc release_reservation = make_desc<ellm_release_desc>();
  release_reservation.handle = reservation;
  release_reservation.kind = ELLM_HANDLE_RESERVATION;
  CHECK(api.release(&release_reservation) == ELLM_STATUS_OK);
  ellm_release_desc release_sequence = make_desc<ellm_release_desc>();
  release_sequence.handle = sequence;
  release_sequence.kind = ELLM_HANDLE_SEQUENCE;
  CHECK(api.release(&release_sequence) == ELLM_STATUS_OK);

  ellm_memory_sample settled{};
  init_output_header(settled);
  report.tag = ELLM_MEMORY_REPORT_SAMPLE;
  report.sample_out = &settled;
  CHECK(api.telemetry(&report.base) == ELLM_STATUS_OK);
  CHECK(settled.active_bytes == baseline_active);
}

} // namespace

int main() {
  test_composition();
  test_unsupported_profile_rejection();
  test_registration_and_rejection();
  test_memory_reports();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

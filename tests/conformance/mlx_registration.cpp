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
// and every execution entry rejects before allocation until a fenced completion
// path exists. Releasing the model and device leaves no live handles.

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
  }

  // Execution is unavailable: estimate, reserve and prepare reject before any
  // allocation, and no reservation handle is written.
  ellm_batch_item item{};
  item.query_count = 1;
  item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
  item.token_range = {0, 0};
  item.position_range = {0, 0};
  ellm_batch_desc batch = make_desc<ellm_batch_desc>();
  batch.model = session.model();
  batch.layout_id = ELLM_LAYOUT_DENSE;
  batch.mode = ELLM_STATE_MODE_DENSE;
  batch.items = &item;
  batch.item_count = 1;

  {
    ellm_memory_estimate estimate{};
    ellm_estimate_desc desc = make_desc<ellm_estimate_desc>();
    desc.model = session.model();
    desc.batch = &batch;
    desc.estimate_out = &estimate;
    CHECK(api.estimate(&desc) == ELLM_STATUS_UNSUPPORTED_CAPABILITY);
  }
  {
    ellm_handle reservation = ELLM_HANDLE_INVALID;
    ellm_reserve_desc desc = make_desc<ellm_reserve_desc>();
    desc.model = session.model();
    desc.batch = &batch;
    desc.estimate = nullptr;
    desc.reservation_out = &reservation;
    CHECK(api.reserve(&desc) == ELLM_STATUS_UNSUPPORTED_CAPABILITY);
    CHECK(reservation == ELLM_HANDLE_INVALID);
  }
  {
    ellm_handle plan = ELLM_HANDLE_INVALID;
    ellm_prepare_desc desc = make_desc<ellm_prepare_desc>();
    desc.model = session.model();
    desc.reservation = ELLM_HANDLE_INVALID;
    desc.batch = &batch;
    desc.epoch = 1;
    desc.plan_out = &plan;
    CHECK(api.prepare(&desc) == ELLM_STATUS_UNSUPPORTED_CAPABILITY);
    CHECK(plan == ELLM_HANDLE_INVALID);
  }

  // A real sequence can be created and released even though execution is not
  // available.
  {
    ellm_profile_row profile = session.profile().actual;
    ellm_handle sequence = ELLM_HANDLE_INVALID;
    ellm_create_sequence_desc desc = make_desc<ellm_create_sequence_desc>();
    desc.model = session.model();
    desc.profile = &profile;
    desc.sequence_out = &sequence;
    CHECK(api.create_sequence(&desc) == ELLM_STATUS_OK);
    CHECK(sequence != ELLM_HANDLE_INVALID);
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

} // namespace

int main() {
  test_composition();
  test_unsupported_profile_rejection();
  test_registration_and_rejection();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

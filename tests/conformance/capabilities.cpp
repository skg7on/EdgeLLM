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

// T-M2-02.profiles: a complete execution profile is the pairwise intersection
// of the device probe rows and the loaded model's profile rows, never a
// device-only or model-only match. Every categorical field must agree, numeric
// ceilings become pairwise minima, and feature bits are intersected. Only an
// unsupported profile advances to the next caller-supplied choice; a bad row
// or an I/O/probe failure never retries another backend, clamps a value or
// mixes rows. Opening a session stops before any execution dispatch.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <common/abi_guard.hpp>
#include <common/handle_table.hpp>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>
#include <execution/descriptors.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDescriptor;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::CheckedBatch;
using edgellm::HandleKind;
using edgellm::ModelSource;
using edgellm::NegotiatedProfile;
using edgellm::ProfileRequest;
using edgellm::StatusCode;
using edgellm::backend::HandleTable;
using edgellm::backend::OwnerIdAllocator;

constexpr std::size_t kSlots = 32;

static_assert(!std::is_copy_constructible_v<BackendSession>);
static_assert(!std::is_copy_assignable_v<BackendSession>);
static_assert(std::is_nothrow_move_constructible_v<BackendSession>);
static_assert(std::is_nothrow_move_assignable_v<BackendSession>);
static_assert(std::is_nothrow_destructible_v<BackendSession>);

// One scripted backend with its own live-record table and independent counters
// for every dispatch-table entry. All thunks are exception-guarded exactly like
// a real backend.
struct TestBackend {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::vector<ellm_model_caps> device_rows;
  std::vector<ellm_profile_row> model_rows;

  std::uint32_t open_calls = 0;
  std::uint32_t probe_calls = 0;
  std::uint32_t load_calls = 0;
  std::uint32_t caps_calls = 0;
  std::uint32_t create_sequence_calls = 0;
  std::uint32_t reserve_calls = 0;
  std::uint32_t estimate_calls = 0;
  std::uint32_t prepare_calls = 0;
  std::uint32_t submit_calls = 0;
  std::uint32_t poll_calls = 0;
  std::uint32_t read_result_calls = 0;
  std::uint32_t read_selection_calls = 0;
  std::uint32_t release_calls = 0;
  std::uint32_t release_dispatches = 0;
  std::uint32_t telemetry_calls = 0;
  std::uint32_t drain_calls = 0;

  ellm_status open_status = ELLM_STATUS_OK;
  ellm_status probe_status = ELLM_STATUS_OK;
  ellm_status load_status = ELLM_STATUS_OK;
  ellm_status caps_status = ELLM_STATUS_OK;

  bool probe_grow_once = false;
  bool caps_grow_once = false;
  bool open_owner_zero = false;

  std::uint64_t last_manifest_size = 0;
  std::uint64_t last_fixture_size = 0;

  explicit TestBackend(OwnerIdAllocator::Lease value)
      : lease(value), table(value.owner, value.generation_base, kSlots) {}

  [[nodiscard]] bool execution_dispatched() const noexcept {
    return create_sequence_calls != 0 || reserve_calls != 0 ||
           estimate_calls != 0 || prepare_calls != 0 || submit_calls != 0;
  }
};

template <std::size_t I> TestBackend &backend() {
  static TestBackend instance = []() -> TestBackend {
    auto lease = OwnerIdAllocator::process().acquire();
    if (!lease) {
      std::fprintf(stderr, "FATAL: owner id allocation failed\n");
      std::terminate();
    }
    return TestBackend{lease.value()};
  }();
  return instance;
}

template <std::size_t I> void reset() {
  TestBackend &b = backend<I>();
  b.device_rows.clear();
  b.model_rows.clear();
  b.open_calls = 0;
  b.probe_calls = 0;
  b.load_calls = 0;
  b.caps_calls = 0;
  b.create_sequence_calls = 0;
  b.reserve_calls = 0;
  b.estimate_calls = 0;
  b.prepare_calls = 0;
  b.submit_calls = 0;
  b.poll_calls = 0;
  b.read_result_calls = 0;
  b.read_selection_calls = 0;
  b.release_calls = 0;
  b.release_dispatches = 0;
  b.telemetry_calls = 0;
  b.drain_calls = 0;
  b.open_status = ELLM_STATUS_OK;
  b.probe_status = ELLM_STATUS_OK;
  b.load_status = ELLM_STATUS_OK;
  b.caps_status = ELLM_STATUS_OK;
  b.probe_grow_once = false;
  b.caps_grow_once = false;
  b.open_owner_zero = false;
  b.last_manifest_size = 0;
  b.last_fixture_size = 0;
}

void reset_all() {
  reset<0>();
  reset<1>();
}

template <typename Desc, typename Body>
ellm_status guarded(TestBackend &b, const Desc *desc, Body &&body) noexcept {
  return edgellm::guard_thunk([&]() -> ellm_status {
    if (desc == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (ellm_check_header(&desc->header, static_cast<std::uint32_t>(
                                             sizeof(Desc))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    return std::invoke(std::forward<Body>(body), b);
  });
}

// Writes up to `capacity` rows. A zero-capacity count query reports the
// required count. `grow_once` scripts one larger-count resource_exhausted so
// the bounded collector's single retry is observable.
template <typename Row>
ellm_status fill_rows(const std::vector<Row> &source, Row *out,
                      std::uint64_t capacity, std::uint64_t *count_out,
                      bool &grow_once) {
  if (grow_once && capacity > 0) {
    grow_once = false;
    *count_out = capacity + 1;
    return ELLM_STATUS_RESOURCE_EXHAUSTED;
  }
  if (out == nullptr || capacity < source.size()) {
    *count_out = source.size();
    return source.empty() ? ELLM_STATUS_OK : ELLM_STATUS_RESOURCE_EXHAUSTED;
  }
  std::copy(source.begin(), source.end(), out);
  *count_out = source.size();
  return ELLM_STATUS_OK;
}

template <std::size_t I>
ellm_status open_device_thunk(const ellm_open_device_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.open_calls;
    if (b.open_status != ELLM_STATUS_OK) {
      return b.open_status;
    }
    if (desc->device_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (b.open_owner_zero) {
      // A nonzero handle whose owner bits are zero: the core cannot build a
      // domain for it and must release it through this table.
      *desc->device_out = ellm_handle_make(ELLM_HANDLE_DEVICE, 0, 1, 0);
      return *desc->device_out == ELLM_HANDLE_INVALID
                 ? ELLM_STATUS_INTERNAL_INVARIANT
                 : ELLM_STATUS_OK;
    }
    auto handle = b.table.allocate(HandleKind::device);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->device_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status probe_thunk(const ellm_probe_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.probe_calls;
    if (b.probe_status != ELLM_STATUS_OK) {
      return b.probe_status;
    }
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    return fill_rows(b.device_rows, desc->profiles, desc->capacity,
                     desc->count_out, b.probe_grow_once);
  });
}

template <std::size_t I>
ellm_status load_model_thunk(const ellm_load_model_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.load_calls;
    if (b.load_status != ELLM_STATUS_OK) {
      return b.load_status;
    }
    if (desc->model_out == nullptr || desc->source == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    b.last_manifest_size = desc->source->manifest_path_size;
    b.last_fixture_size = desc->source->fixture_path_size;
    auto handle = b.table.allocate(HandleKind::model, desc->device);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->model_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status model_caps_thunk(const ellm_model_caps_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.caps_calls;
    if (b.caps_status != ELLM_STATUS_OK) {
      return b.caps_status;
    }
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->model, HandleKind::model); !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    return fill_rows(b.model_rows, desc->profiles, desc->capacity,
                     desc->count_out, b.caps_grow_once);
  });
}

template <std::size_t I>
ellm_status release_thunk(const ellm_release_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.release_dispatches;
    if (desc->kind != ellm_handle_kind(desc->handle)) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto released = b.table.release(desc->handle);
    if (!released) {
      return edgellm::to_abi_status(released.error().code());
    }
    ++b.release_calls;
    return ELLM_STATUS_OK;
  });
}

// Every remaining operation only counts; negotiation must never reach one.
#define EDGELLM_COUNTING_STUB(name, field)                                     \
  template <std::size_t I>                                                     \
  ellm_status name##_thunk(const ellm_##name##_desc *desc) noexcept {          \
    return guarded(backend<I>(), desc, [](TestBackend &b) -> ellm_status {     \
      ++b.field;                                                               \
      return ELLM_STATUS_UNSUPPORTED_CAPABILITY;                               \
    });                                                                        \
  }

EDGELLM_COUNTING_STUB(create_sequence, create_sequence_calls)
EDGELLM_COUNTING_STUB(reserve, reserve_calls)
EDGELLM_COUNTING_STUB(estimate, estimate_calls)
EDGELLM_COUNTING_STUB(prepare, prepare_calls)
EDGELLM_COUNTING_STUB(submit, submit_calls)
EDGELLM_COUNTING_STUB(poll, poll_calls)
EDGELLM_COUNTING_STUB(read_result, read_result_calls)
EDGELLM_COUNTING_STUB(read_selection, read_selection_calls)
EDGELLM_COUNTING_STUB(telemetry, telemetry_calls)
EDGELLM_COUNTING_STUB(drain, drain_calls)

#undef EDGELLM_COUNTING_STUB

template <std::size_t I> ellm_backend_api api_for() {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_backend_api));
  api.provided_features = 0;
  api.open_device = &open_device_thunk<I>;
  api.probe = &probe_thunk<I>;
  api.load_model = &load_model_thunk<I>;
  api.model_caps = &model_caps_thunk<I>;
  api.create_sequence = &create_sequence_thunk<I>;
  api.reserve = &reserve_thunk<I>;
  api.estimate = &estimate_thunk<I>;
  api.prepare = &prepare_thunk<I>;
  api.submit = &submit_thunk<I>;
  api.poll = &poll_thunk<I>;
  api.read_result = &read_result_thunk<I>;
  api.read_selection = &read_selection_thunk<I>;
  api.release = &release_thunk<I>;
  api.telemetry = &telemetry_thunk<I>;
  api.drain = &drain_thunk<I>;
  return api;
}

template <std::size_t I> const ellm_backend_api &api_ref() {
  static const ellm_backend_api api = api_for<I>();
  return api;
}

// --- Row and request builders ---------------------------------------------

ellm_model_caps make_caps(std::uint32_t mode, std::uint32_t layout,
                          std::uint32_t dtype, std::uint32_t batch,
                          std::uint32_t query, std::uint32_t context,
                          std::uint32_t page_span, std::uint32_t features,
                          std::uint64_t memory = 0) {
  ellm_model_caps caps{};
  caps.header.abi_version = ELLM_ABI_VERSION;
  caps.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  caps.state_mode = mode;
  caps.layout_id = layout;
  caps.dtype = dtype;
  caps.max_batch = batch;
  caps.max_query = query;
  caps.max_context = context;
  caps.page_span = page_span;
  caps.feature_flags = features;
  caps.device_memory_limit = memory;
  return caps;
}

ellm_profile_row make_row(const ellm_model_caps &caps,
                          std::uint32_t exact_batch = 0,
                          std::uint32_t exact_query = 0,
                          std::uint32_t vocab_size = 260) {
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  row.caps = caps;
  row.exact_batch = exact_batch;
  row.exact_query = exact_query;
  row.vocab_size = vocab_size;
  row.reserved = 0;
  return row;
}

ellm_model_caps dense_caps(std::uint32_t batch, std::uint32_t query,
                           std::uint32_t context,
                           std::uint32_t dtype = ELLM_DTYPE_F16,
                           std::uint32_t features = ELLM_FEATURE_DENSE,
                           std::uint64_t memory = 0) {
  return make_caps(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, dtype, batch,
                   query, context, 0, features, memory);
}

ellm_model_caps paged_caps(std::uint32_t batch, std::uint32_t query,
                           std::uint32_t context, std::uint32_t page_span,
                           std::uint32_t dtype = ELLM_DTYPE_F16) {
  return make_caps(ELLM_STATE_MODE_PAGED, ELLM_LAYOUT_PAGED, dtype, batch,
                   query, context, page_span, ELLM_FEATURE_PAGED);
}

ProfileRequest make_request(std::uint32_t mode, std::uint32_t layout,
                            std::uint32_t dtype, std::uint32_t page_span,
                            std::uint32_t batch, std::uint32_t query,
                            std::uint32_t context, std::uint32_t features) {
  ProfileRequest request;
  request.state_mode = mode;
  request.layout_id = layout;
  request.dtype = dtype;
  request.page_span = page_span;
  request.batch = batch;
  request.query = query;
  request.context = context;
  request.required_features = features;
  return request;
}

ProfileRequest dense_request(std::uint32_t batch, std::uint32_t query,
                             std::uint32_t context,
                             std::uint32_t features = ELLM_FEATURE_DENSE) {
  return make_request(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, ELLM_DTYPE_F16,
                      0, batch, query, context, features);
}

ProfileRequest paged_request(std::uint32_t page_span, std::uint32_t batch,
                             std::uint32_t query, std::uint32_t context) {
  return make_request(ELLM_STATE_MODE_PAGED, ELLM_LAYOUT_PAGED, ELLM_DTYPE_F16,
                      page_span, batch, query, context, ELLM_FEATURE_PAGED);
}

ModelSource make_source() {
  auto created = ModelSource::from_paths("model.json", "fixture.bin");
  if (!created) {
    std::terminate();
  }
  return std::move(created).value();
}

BackendRegistry make_registry(std::string_view id = "test") {
  BackendRegistry registry;
  const auto added = registry.add(BackendDescriptor{
      .id = std::string(id), .device = "cpu", .api = api_ref<0>()});
  CHECK(added.has_value());
  return registry;
}

edgellm::Result<NegotiatedProfile> select_one(const TestBackend &b,
                                              const ProfileRequest &request) {
  return NegotiatedProfile::select(
      std::span<const ellm_model_caps>(b.device_rows),
      std::span<const ellm_profile_row>(b.model_rows),
      std::span<const ProfileRequest>(&request, 1));
}

edgellm::Result<BackendSession> open_single(BackendRegistry &registry,
                                            const ModelSource &source,
                                            const ProfileRequest &request) {
  const std::array<ProfileRequest, 1> choices{request};
  return registry.open("test", source,
                       std::span<const ProfileRequest>(choices));
}

void expect_unsupported(const edgellm::Result<NegotiatedProfile> &result,
                        int line) {
  check(!result.has_value(), "select expected unsupported", line);
  if (!result.has_value()) {
    check(result.error().code() == StatusCode::unsupported_capability,
          "select error is unsupported_capability", line);
  }
}

#define EXPECT_UNSUPPORTED(result) expect_unsupported((result), __LINE__)

// --- Cases ----------------------------------------------------------------

void test_intersection_minima() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128, ELLM_DTYPE_F16,
                              ELLM_FEATURE_DENSE | ELLM_FEATURE_SNAPSHOT)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};

  const auto selected = select_one(b, dense_request(1, 8, 64));
  CHECK(selected.has_value());
  if (!selected) {
    return;
  }
  CHECK(selected.value().choice_index == 0);
  CHECK(selected.value().actual.caps.max_batch == 1);
  CHECK(selected.value().actual.caps.max_query == 8);
  CHECK(selected.value().actual.caps.max_context == 64);
  CHECK(selected.value().actual.caps.state_mode == ELLM_STATE_MODE_DENSE);
  CHECK(selected.value().actual.caps.layout_id == ELLM_LAYOUT_DENSE);
  CHECK(selected.value().actual.caps.dtype == ELLM_DTYPE_F16);
  // Features are intersected: the device advertises snapshot, the model does
  // not, so the effective row must not.
  CHECK(selected.value().actual.caps.feature_flags == ELLM_FEATURE_DENSE);

  // Requiring the device-only snapshot bit must fail closed.
  EXPECT_UNSUPPORTED(select_one(
      b, dense_request(1, 8, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_SNAPSHOT)));
}

// The red seam: a device-only matcher accepts a shape the loaded model
// forbids. Batch 2 fits the device ceiling (4) but not the model ceiling (1).
void test_model_ceiling_rejects_device_supported() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};

  EXPECT_UNSUPPORTED(select_one(b, dense_request(2, 8, 64)));
  EXPECT_UNSUPPORTED(select_one(b, dense_request(1, 9, 64)));
  EXPECT_UNSUPPORTED(select_one(b, dense_request(1, 8, 65)));
}

void test_shape_failures_through_open_dispatch_nothing() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const std::array<ProfileRequest, 3> rejected = {dense_request(2, 8, 64),
                                                  dense_request(1, 9, 64),
                                                  dense_request(1, 8, 65)};
  for (const ProfileRequest &request : rejected) {
    const auto opened = open_single(registry, source, request);
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::unsupported_capability);
    }
    CHECK(!b.execution_dispatched());
    CHECK(b.table.live_count() == 0);
  }
  // The device and model were opened, probed, loaded and then fully unwound.
  CHECK(b.open_calls == 3);
  CHECK(b.load_calls == 3);
  CHECK(b.release_calls == 6);
}

void test_categorical_fields_match_pairwise() {
  reset_all();
  auto &b = backend<0>();
  // No single row carries both layout DENSE and dtype BF16.
  b.device_rows = {dense_caps(4, 32, 128, ELLM_DTYPE_F16),
                   paged_caps(4, 32, 128, 16, ELLM_DTYPE_BF16)};
  b.model_rows = {make_row(dense_caps(4, 32, 128, ELLM_DTYPE_F16)),
                  make_row(paged_caps(4, 32, 128, 16, ELLM_DTYPE_BF16))};

  // DENSE/BF16 fails even though DENSE and BF16 each appear separately.
  EXPECT_UNSUPPORTED(select_one(
      b, make_request(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, ELLM_DTYPE_BF16,
                      0, 1, 1, 64, ELLM_FEATURE_DENSE)));

  const auto dense = select_one(b, dense_request(1, 1, 64));
  CHECK(dense.has_value());
  if (dense) {
    CHECK(dense.value().actual.caps.layout_id == ELLM_LAYOUT_DENSE);
    CHECK(dense.value().actual.caps.dtype == ELLM_DTYPE_F16);
  }

  const auto paged = select_one(
      b, make_request(ELLM_STATE_MODE_PAGED, ELLM_LAYOUT_PAGED, ELLM_DTYPE_BF16,
                      16, 1, 1, 64, ELLM_FEATURE_PAGED));
  CHECK(paged.has_value());
  if (paged) {
    CHECK(paged.value().actual.caps.layout_id == ELLM_LAYOUT_PAGED);
    CHECK(paged.value().actual.caps.dtype == ELLM_DTYPE_BF16);
    CHECK(paged.value().actual.caps.page_span == 16);
  }
}

void test_exact_shapes() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(4, 32, 128), 2, 8)};

  EXPECT_UNSUPPORTED(select_one(b, dense_request(1, 8, 64)));
  EXPECT_UNSUPPORTED(select_one(b, dense_request(2, 7, 64)));

  const auto exact = select_one(b, dense_request(2, 8, 64));
  CHECK(exact.has_value());
  if (exact) {
    CHECK(exact.value().actual.exact_batch == 2);
    CHECK(exact.value().actual.exact_query == 8);
  }
}

void test_unsupported_capabilities_dispatch_nothing() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const std::array<ProfileRequest, 7> rejected = {
      // Wrong dtype.
      make_request(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, ELLM_DTYPE_F32, 0,
                   1, 1, 64, ELLM_FEATURE_DENSE),
      // Wrong layout.
      make_request(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_PAGED, ELLM_DTYPE_F16, 0,
                   1, 1, 64, ELLM_FEATURE_DENSE),
      // Wrong mode.
      make_request(ELLM_STATE_MODE_OPAQUE, ELLM_LAYOUT_OPAQUE, ELLM_DTYPE_F16,
                   0, 1, 1, 64, ELLM_FEATURE_OPAQUE),
      // Ragged batch, snapshot, prefix sharing and device sampling each
      // require a feature the effective row does not carry.
      dense_request(1, 1, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_RAGGED_BATCH),
      dense_request(1, 1, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_SNAPSHOT),
      dense_request(1, 1, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_PREFIX_SHARING),
      dense_request(1, 1, 64,
                    ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING)};

  for (const ProfileRequest &request : rejected) {
    EXPECT_UNSUPPORTED(select_one(b, request));
    const auto opened = open_single(registry, source, request);
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::unsupported_capability);
    }
    CHECK(!b.execution_dispatched());
    CHECK(b.table.live_count() == 0);
  }

  // Caller violations are invalid_argument, not unsupported_capability.
  const std::array<ProfileRequest, 3> malformed = {
      make_request(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, ELLM_DTYPE_F16, 16,
                   1, 1, 64, ELLM_FEATURE_DENSE),      // dense page span
      dense_request(0, 1, 64),                         // zero batch
      dense_request(1, 1, 64, ELLM_FEATURE_SNAPSHOT)}; // omits dense bit
  for (const ProfileRequest &request : malformed) {
    const auto selected = select_one(b, request);
    CHECK(!selected.has_value());
    if (!selected) {
      CHECK(selected.error().code() == StatusCode::invalid_argument);
    }
    const auto opened = open_single(registry, source, request);
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::invalid_argument);
    }
  }
  CHECK(!b.execution_dispatched());
}

void test_page_span_must_match() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {paged_caps(4, 32, 128, 32)};
  b.model_rows = {make_row(paged_caps(4, 32, 128, 32))};

  EXPECT_UNSUPPORTED(select_one(b, paged_request(16, 1, 1, 64)));
  const auto exact = select_one(b, paged_request(32, 1, 1, 64));
  CHECK(exact.has_value());
  if (exact) {
    CHECK(exact.value().actual.caps.page_span == 32);
  }
}

void test_paged_falls_through_to_explicit_dense_choice() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const std::array<ProfileRequest, 2> choices = {paged_request(16, 1, 1, 64),
                                                 dense_request(1, 8, 64)};
  const auto selected = NegotiatedProfile::select(
      std::span<const ellm_model_caps>(b.device_rows),
      std::span<const ellm_profile_row>(b.model_rows), choices);
  CHECK(selected.has_value());
  if (selected) {
    CHECK(selected.value().choice_index == 1);
    CHECK(selected.value().actual.caps.layout_id == ELLM_LAYOUT_DENSE);
    CHECK(selected.value().actual.caps.max_batch == 1);
    CHECK(selected.value().actual.caps.max_query == 8);
    CHECK(selected.value().actual.caps.max_context == 64);
  }

  const auto opened =
      registry.open("test", source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (opened) {
    CHECK(opened.value().profile().choice_index == 1);
    CHECK(opened.value().profile().actual.caps.layout_id == ELLM_LAYOUT_DENSE);
  }
  CHECK(!b.execution_dispatched());
  CHECK(b.table.live_count() == 2);
}

void test_memory_limit_merge() {
  reset_all();
  auto &b = backend<0>();
  b.model_rows = {make_row(dense_caps(4, 32, 128))};

  b.device_rows = {
      dense_caps(4, 32, 128, ELLM_DTYPE_F16, ELLM_FEATURE_DENSE, 4096)};
  auto selected = select_one(b, dense_request(1, 1, 64));
  CHECK(selected.has_value());
  if (selected) {
    CHECK(selected.value().actual.caps.device_memory_limit == 4096);
  }

  b.device_rows = {
      dense_caps(4, 32, 128, ELLM_DTYPE_F16, ELLM_FEATURE_DENSE, 4096)};
  b.model_rows = {make_row(
      dense_caps(4, 32, 128, ELLM_DTYPE_F16, ELLM_FEATURE_DENSE, 2048))};
  selected = select_one(b, dense_request(1, 1, 64));
  CHECK(selected.has_value());
  if (selected) {
    CHECK(selected.value().actual.caps.device_memory_limit == 2048);
  }

  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(4, 32, 128))};
  selected = select_one(b, dense_request(1, 1, 64));
  CHECK(selected.has_value());
  if (selected) {
    CHECK(selected.value().actual.caps.device_memory_limit == 0);
  }
}

void test_unknown_id_does_not_dispatch() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const auto opened =
      registry.open("missing", source, std::span<const ProfileRequest>());
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::unsupported_capability);
  }
  CHECK(b.open_calls == 0);
  CHECK(b.probe_calls == 0);
  CHECK(b.load_calls == 0);
  CHECK(b.caps_calls == 0);
  CHECK(!b.execution_dispatched());
  CHECK(b.table.live_count() == 0);
}

void test_probe_failure_unwinds() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  b.probe_status = ELLM_STATUS_DEVICE_LOST;
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const auto opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::device_lost);
  }
  CHECK(b.load_calls == 0);
  CHECK(b.caps_calls == 0);
  CHECK(b.release_calls == 1); // device only
  CHECK(b.table.live_count() == 0);
  CHECK(!b.execution_dispatched());
}

// open_device can return a nonzero handle whose owner bits are zero. No domain
// can be built for it, so the core must release that raw device exactly once
// through the same dispatch table instead of leaking it.
void test_invalid_owner_releases_device() {
  reset_all();
  auto &b = backend<0>();
  b.open_owner_zero = true;
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const auto opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::internal_invariant);
  }
  CHECK(b.open_calls == 1);
  CHECK(b.release_dispatches == 1);
  CHECK(b.release_calls == 0);
  CHECK(b.probe_calls == 0);
  CHECK(b.load_calls == 0);
  CHECK(b.caps_calls == 0);
  CHECK(!b.execution_dispatched());
  CHECK(b.table.live_count() == 0);
}

void test_load_failure_unwinds() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  b.load_status = ELLM_STATUS_IO_ERROR;
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const auto opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::io_error);
  }
  CHECK(b.caps_calls == 0);
  CHECK(b.release_calls == 1); // device only
  CHECK(b.table.live_count() == 0);
  CHECK(!b.execution_dispatched());
}

void test_inconsistent_rows_fail_invariant() {
  reset_all();
  auto &b = backend<0>();
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  // A zero model ceiling is a backend defect, not an unsupported request.
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(0, 8, 64))};
  auto selected = select_one(b, dense_request(1, 1, 64));
  CHECK(!selected.has_value());
  if (!selected) {
    CHECK(selected.error().code() == StatusCode::internal_invariant);
  }
  auto opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::internal_invariant);
  }
  CHECK(b.table.live_count() == 0);

  // The same applies to a device row.
  b.device_rows = {dense_caps(0, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  selected = select_one(b, dense_request(1, 1, 64));
  CHECK(!selected.has_value());
  if (!selected) {
    CHECK(selected.error().code() == StatusCode::internal_invariant);
  }
  opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::internal_invariant);
  }
  CHECK(b.table.live_count() == 0);

  // A model row must name a positive vocabulary.
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64), 0, 0, 0)};
  selected = select_one(b, dense_request(1, 1, 64));
  CHECK(!selected.has_value());
  if (!selected) {
    CHECK(selected.error().code() == StatusCode::internal_invariant);
  }
  opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::internal_invariant);
  }
  CHECK(b.table.live_count() == 0);
  CHECK(!b.execution_dispatched());
}

void test_no_cross_backend_retry() {
  reset_all();
  auto &primary = backend<0>();
  auto &secondary = backend<1>();
  primary.device_rows = {dense_caps(4, 32, 128)};
  primary.model_rows = {make_row(dense_caps(1, 8, 64))};
  primary.load_status = ELLM_STATUS_IO_ERROR;
  secondary.device_rows = {dense_caps(4, 32, 128)};
  secondary.model_rows = {make_row(dense_caps(1, 8, 64))};

  BackendRegistry registry;
  CHECK(registry
            .add(BackendDescriptor{
                .id = "primary", .device = "cpu", .api = api_ref<0>()})
            .has_value());
  CHECK(registry
            .add(BackendDescriptor{
                .id = "secondary", .device = "cpu", .api = api_ref<1>()})
            .has_value());
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request(1, 1, 64)};

  const auto opened = registry.open("primary", source, choices);
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::io_error);
  }
  // No silent second attempt on "secondary".
  CHECK(secondary.open_calls == 0);
  CHECK(secondary.probe_calls == 0);
  CHECK(secondary.load_calls == 0);
  CHECK(secondary.caps_calls == 0);
  CHECK(secondary.release_calls == 0);
  CHECK(secondary.table.live_count() == 0);
  CHECK(primary.table.live_count() == 0);
}

void test_repeated_open_creates_no_state() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  {
    auto first = open_single(registry, source, dense_request(1, 8, 64));
    CHECK(first.has_value());
    auto second = open_single(registry, source, dense_request(1, 8, 64));
    CHECK(second.has_value());
    if (first && second) {
      CHECK(first.value().device() != second.value().device());
      CHECK(first.value().model() != second.value().model());
      CHECK(first.value().profile().choice_index == 0);
    }
    CHECK(b.open_calls == 2);
    // Each probe/model_caps is a count query plus one fill.
    CHECK(b.probe_calls == 4);
    CHECK(b.load_calls == 2);
    CHECK(b.caps_calls == 4);
    CHECK(b.table.live_count() == 4); // two devices and two models
    CHECK(!b.execution_dispatched());
  }
  // Sessions release model before device, exactly once each.
  CHECK(b.release_calls == 4);
  CHECK(b.table.live_count() == 0);
}

void test_bounded_row_growth_retries_once() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  b.probe_grow_once = true;
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const auto opened = open_single(registry, source, dense_request(1, 8, 64));
  CHECK(opened.has_value());
  // Count query, grow, one retry.
  CHECK(b.probe_calls == 3);
  if (opened) {
    CHECK(opened.value().profile().actual.caps.max_batch == 1);
  }
  CHECK(b.table.live_count() == 2);
}

void test_empty_device_rows_unsupported() {
  reset_all();
  auto &b = backend<0>();
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  const auto opened = open_single(registry, source, dense_request(1, 8, 64));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::unsupported_capability);
  }
  CHECK(b.load_calls == 0);
  CHECK(b.table.live_count() == 0);
}

void test_model_source_ownership() {
  auto empty_manifest = ModelSource::from_paths("", "fixture.bin");
  CHECK(!empty_manifest.has_value());
  if (!empty_manifest) {
    CHECK(empty_manifest.error().code() == StatusCode::invalid_argument);
  }
  auto empty_fixture = ModelSource::from_paths("model.json", "");
  CHECK(!empty_fixture.has_value());
  if (!empty_fixture) {
    CHECK(empty_fixture.error().code() == StatusCode::invalid_argument);
  }

  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();

  ModelSource source = make_source();
  CHECK(source.manifest_path() == "model.json");
  CHECK(source.fixture_path() == "fixture.bin");
  const ellm_model_source abi = source.to_abi();
  CHECK(abi.header.abi_version == ELLM_ABI_VERSION);
  CHECK(abi.header.struct_size == sizeof(ellm_model_source));
  CHECK(abi.manifest_path_size == source.manifest_path().size());
  CHECK(abi.fixture_path_size == source.fixture_path().size());

  const auto opened = open_single(registry, source, dense_request(1, 1, 64));
  CHECK(opened.has_value());
  CHECK(b.last_manifest_size == 10); // "model.json"
  CHECK(b.last_fixture_size == 11);  // "fixture.bin"
  CHECK(b.table.live_count() == 2);
}

ellm_batch_desc make_batch(ellm_handle model, std::uint32_t mode,
                           std::uint32_t layout, const ellm_batch_item *items,
                           std::uint64_t item_count) {
  ellm_batch_desc batch{};
  batch.header.abi_version = ELLM_ABI_VERSION;
  batch.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_batch_desc));
  batch.model = model;
  batch.layout_id = layout;
  batch.mode = mode;
  batch.items = items;
  batch.item_count = item_count;
  return batch;
}

// A device or model row may not advertise an operation the validated dispatch
// table cannot provide, including the slot-less transaction extension. The
// session must never be exposed.
void test_unprovided_optional_rows_reject_open() {
  reset_all();
  auto &b = backend<0>();
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();
  const std::array<std::uint32_t, 6> provided = {ELLM_FEATURE_SNAPSHOT,
                                                 ELLM_FEATURE_PREFIX_SHARING,
                                                 ELLM_FEATURE_COPY,
                                                 ELLM_FEATURE_ROLLBACK,
                                                 ELLM_FEATURE_DEVICE_SAMPLING,
                                                 ELLM_FEATURE_TRANSACTION};
  for (const std::uint32_t feature : provided) {
    // Device row advertises an operation the table lacks.
    b.device_rows = {
        dense_caps(1, 8, 64, ELLM_DTYPE_F16, ELLM_FEATURE_DENSE | feature)};
    b.model_rows = {make_row(dense_caps(1, 8, 64))};
    auto opened = open_single(registry, source, dense_request(1, 8, 64));
    CHECK(!opened.has_value());
    if (!opened) {
      CHECK(opened.error().code() == StatusCode::internal_invariant);
    }
    CHECK(!b.execution_dispatched());
    CHECK(b.table.live_count() == 0);

    // Model row advertises it instead; the device row stays plain.
    b.device_rows = {dense_caps(1, 8, 64)};
    b.model_rows = {make_row(
        dense_caps(1, 8, 64, ELLM_DTYPE_F16, ELLM_FEATURE_DENSE | feature))};
    auto model_side = open_single(registry, source, dense_request(1, 8, 64));
    CHECK(!model_side.has_value());
    if (!model_side) {
      CHECK(model_side.error().code() == StatusCode::internal_invariant);
    }
    CHECK(!b.execution_dispatched());
    CHECK(b.table.live_count() == 0);
  }
}

// A legacy profile that does not advertise the transaction extension cannot
// satisfy a caller that requires it. Negotiation fails before any reservation
// or execution dispatch, so the caller never reaches a transaction it cannot
// use.
void test_transaction_request_on_legacy_profile_fails_closed() {
  reset_all();
  auto &b = backend<0>();
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();
  b.device_rows = {dense_caps(2, 8, 64)};
  b.model_rows = {make_row(dense_caps(2, 8, 64))};

  auto opened = open_single(
      registry, source,
      dense_request(2, 8, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION));
  CHECK(!opened.has_value());
  if (!opened) {
    CHECK(opened.error().code() == StatusCode::unsupported_capability);
  }
  CHECK(b.reserve_calls == 0);
  CHECK(b.estimate_calls == 0);
  CHECK(b.table.live_count() == 0);
}

// Replacing a session must transfer ownership without closing the destination's
// old model/device in the wrong order. The moved-from source owns the old
// session and its destructor releases model then device; repeated replacement
// must not leak an owner ID.
void test_session_move_assignment_releases_source() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(2, 8, 64)};
  b.model_rows = {make_row(dense_caps(2, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  for (int round = 0; round < 4; ++round) {
    auto first = open_single(registry, source, dense_request(2, 8, 64));
    auto second = open_single(registry, source, dense_request(2, 8, 64));
    CHECK(first.has_value());
    CHECK(second.has_value());
    if (!first || !second) {
      return;
    }
    BackendSession destination = std::move(first).value();
    BackendSession source_session = std::move(second).value();
    const ellm_handle replacement_model = source_session.model();
    const ellm_handle replacement_device = source_session.device();
    const ellm_handle original_model = destination.model();
    const ellm_handle original_device = destination.device();
    CHECK(replacement_model != original_model);
    CHECK(replacement_device != original_device);

    destination = std::move(source_session);
    CHECK(destination.model() == replacement_model);
    CHECK(destination.device() == replacement_device);
    // Both sessions are still live: the moved-from source owns the original
    // handles until its destructor runs at the end of this iteration.
    CHECK(b.table.live_count() == 4);
  }
  CHECK(b.table.live_count() == 0);

  {
    auto reopened = open_single(registry, source, dense_request(2, 8, 64));
    CHECK(reopened.has_value());
  }
  CHECK(b.table.live_count() == 0);
}

// The negotiated exact batch/query ceilings survive selection and are enforced
// by both the profile-level and full-batch validators.
void test_exact_shapes_enforced_after_negotiation() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(4, 32, 128), 0, 8)};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  {
    auto opened = open_single(registry, source, dense_request(1, 8, 64));
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    CHECK(session.profile().actual.exact_query == 8);

    auto sequence = b.table.allocate(HandleKind::sequence, session.model());
    CHECK(sequence.has_value());
    if (!sequence) {
      return;
    }
    const ellm_handle sequence_handle = sequence.value();

    ellm_batch_item item{};
    item.request.slot = 1;
    item.request.generation = 1;
    item.epoch = 1;
    item.query_count = 1; // fits max_query 32 but violates exact_query 8
    item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
    item.token_range = {0, 1};
    item.position_range = {0, 1};
    item.sequence_state = sequence_handle;
    std::int32_t tokens[1] = {11};
    std::uint32_t positions[1] = {0};
    auto batch = make_batch(session.model(), ELLM_STATE_MODE_DENSE,
                            ELLM_LAYOUT_DENSE, &item, 1);
    batch.tokens = tokens;
    batch.token_count = 1;
    batch.positions = positions;
    batch.position_count = 1;

    auto profile = session.validate_batch(batch);
    CHECK(!profile.has_value());
    if (!profile) {
      CHECK(profile.error().code() == StatusCode::unsupported_capability);
    }
    auto checked = CheckedBatch::from(session, batch);
    CHECK(!checked.has_value());
    if (!checked) {
      CHECK(checked.error().code() == StatusCode::unsupported_capability);
    }
    CHECK(!b.execution_dispatched());

    CHECK(b.table.release(sequence_handle).has_value());
  }
  CHECK(b.table.live_count() == 0);
  CHECK(b.release_calls == 2);
}

// The negotiated exact batch count is enforced by the profile-level validator
// and therefore by CheckedBatch::from, without dispatching any execution call.
void test_exact_batch_enforced_after_negotiation() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(4, 32, 128), 2, 0)};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  {
    auto opened = open_single(registry, source, dense_request(2, 8, 64));
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();
    CHECK(session.profile().actual.exact_batch == 2);

    auto sequence = b.table.allocate(HandleKind::sequence, session.model());
    CHECK(sequence.has_value());
    if (!sequence) {
      return;
    }
    const ellm_handle sequence_handle = sequence.value();

    ellm_batch_item item{};
    item.request.slot = 1;
    item.request.generation = 1;
    item.epoch = 1;
    item.query_count = 8;
    item.emit_policy = ELLM_EMIT_NEXT_TOKEN;
    item.token_range = {0, 8};
    item.position_range = {0, 8};
    item.sequence_state = sequence_handle;
    std::array<std::int32_t, 8> tokens{11, 12, 13, 14, 15, 16, 17, 18};
    std::array<std::uint32_t, 8> positions{0, 1, 2, 3, 4, 5, 6, 7};
    // One item fits every numeric maximum but not the negotiated exact batch.
    auto batch = make_batch(session.model(), ELLM_STATE_MODE_DENSE,
                            ELLM_LAYOUT_DENSE, &item, 1);
    batch.tokens = tokens.data();
    batch.token_count = tokens.size();
    batch.positions = positions.data();
    batch.position_count = positions.size();

    auto profile = session.validate_batch(batch);
    CHECK(!profile.has_value());
    if (!profile) {
      CHECK(profile.error().code() == StatusCode::unsupported_capability);
    }
    auto checked = CheckedBatch::from(session, batch);
    CHECK(!checked.has_value());
    if (!checked) {
      CHECK(checked.error().code() == StatusCode::unsupported_capability);
    }
    CHECK(!b.execution_dispatched());

    CHECK(b.table.release(sequence_handle).has_value());
  }
  CHECK(b.table.live_count() == 0);
  CHECK(b.release_calls == 2);
}

void test_validate_batch_profile_level() {
  reset_all();
  auto &b = backend<0>();
  b.device_rows = {dense_caps(4, 32, 128)};
  b.model_rows = {make_row(dense_caps(1, 8, 64))};
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();

  {
    auto opened = open_single(registry, source, dense_request(1, 8, 64));
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    BackendSession &session = opened.value();

    auto sequence = b.table.allocate(HandleKind::sequence, session.model());
    CHECK(sequence.has_value());
    const ellm_handle sequence_handle =
        sequence ? sequence.value() : ELLM_HANDLE_INVALID;

    // The item must outlive the descriptor; callers own it.
    const auto valid_batch = [&](ellm_batch_item &item, std::uint32_t prior_kv,
                                 std::uint32_t query_count) {
      item = ellm_batch_item{};
      item.sequence_state = sequence_handle;
      item.prior_kv = prior_kv;
      item.query_count = query_count;
      return make_batch(session.model(), ELLM_STATE_MODE_DENSE,
                        ELLM_LAYOUT_DENSE, &item, 1);
    };

    {
      ellm_batch_item item{};
      const auto batch = valid_batch(item, 0, 1);
      CHECK(session.validate_batch(batch).has_value());
    }
    {
      ellm_batch_item item{};
      const auto batch = valid_batch(item, 63, 1);
      CHECK(session.validate_batch(batch).has_value());
    }
    // Header mismatch.
    {
      ellm_batch_item item{};
      auto batch = valid_batch(item, 0, 1);
      batch.header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_header));
      auto valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::invalid_argument);
      }
    }
    // Wrong model identity.
    {
      ellm_batch_item item{};
      auto batch = valid_batch(item, 0, 1);
      batch.model = session.device();
      auto valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::invalid_argument);
      }
    }
    // Wrong mode and layout.
    {
      ellm_batch_item item{};
      auto batch = valid_batch(item, 0, 1);
      batch.mode = ELLM_STATE_MODE_PAGED;
      CHECK(!session.validate_batch(batch).has_value());
      batch = valid_batch(item, 0, 1);
      batch.layout_id = ELLM_LAYOUT_PAGED;
      CHECK(!session.validate_batch(batch).has_value());
    }
    // Too many items for the negotiated max batch (1).
    {
      ellm_batch_item items[2]{};
      items[0].sequence_state = sequence_handle;
      items[0].query_count = 1;
      items[1].sequence_state = sequence_handle;
      items[1].query_count = 1;
      const auto batch = make_batch(session.model(), ELLM_STATE_MODE_DENSE,
                                    ELLM_LAYOUT_DENSE, items, 2);
      auto valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::unsupported_capability);
      }
    }
    // Query and cursor ceilings.
    const std::array<std::array<std::uint32_t, 2>, 3> over_ceiling = {
        {{{0, 9}}, {{65, 1}}, {{64, 1}}}};
    for (const auto &entry : over_ceiling) {
      ellm_batch_item item{};
      const auto batch = valid_batch(item, entry[0], entry[1]);
      auto valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::unsupported_capability);
      }
    }
    // Missing items pointer with a nonzero count.
    {
      ellm_batch_item item{};
      auto batch = valid_batch(item, 0, 1);
      batch.items = nullptr;
      auto valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::invalid_argument);
      }
    }
    // Zero and foreign sequence handles.
    {
      ellm_batch_item item{};
      item.sequence_state = ELLM_HANDLE_INVALID;
      item.query_count = 1;
      auto batch = make_batch(session.model(), ELLM_STATE_MODE_DENSE,
                              ELLM_LAYOUT_DENSE, &item, 1);
      auto valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::invalid_argument);
      }
      item.sequence_state = ellm_handle_make(ELLM_HANDLE_SEQUENCE, 0, 0, 0);
      batch.items = &item;
      valid = session.validate_batch(batch);
      CHECK(!valid.has_value());
      if (!valid) {
        CHECK(valid.error().code() == StatusCode::invalid_argument);
      }
    }
    CHECK(!b.execution_dispatched());

    if (sequence_handle != ELLM_HANDLE_INVALID) {
      CHECK(b.table.release(sequence_handle).has_value());
    }
  }
  // Leaving the scope releases the model and then the device.
  CHECK(b.release_calls == 2);
  CHECK(b.table.live_count() == 0);
}

void check_backend_empty(TestBackend &b) { CHECK(b.table.live_count() == 0); }

void test_no_leaks() {
  check_backend_empty(backend<0>());
  check_backend_empty(backend<1>());
}

} // namespace

int main() {
  test_intersection_minima();
  test_model_ceiling_rejects_device_supported();
  test_shape_failures_through_open_dispatch_nothing();
  test_categorical_fields_match_pairwise();
  test_exact_shapes();
  test_exact_shapes_enforced_after_negotiation();
  test_exact_batch_enforced_after_negotiation();
  test_unsupported_capabilities_dispatch_nothing();
  test_page_span_must_match();
  test_paged_falls_through_to_explicit_dense_choice();
  test_memory_limit_merge();
  test_unknown_id_does_not_dispatch();
  test_probe_failure_unwinds();
  test_invalid_owner_releases_device();
  test_load_failure_unwinds();
  test_inconsistent_rows_fail_invariant();
  test_no_cross_backend_retry();
  test_repeated_open_creates_no_state();
  test_bounded_row_growth_retries_once();
  test_empty_device_rows_unsupported();
  test_model_source_ownership();
  test_unprovided_optional_rows_reject_open();
  test_transaction_request_on_legacy_profile_fails_closed();
  test_session_move_assignment_releases_source();
  test_validate_batch_profile_level();
  test_no_leaks();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

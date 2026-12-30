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

// T-M2-02.registry: explicit registration rejects ambiguous descriptors and
// lookup returns an owned value or a typed error. A descriptor also owns a
// validated copy of the backend dispatch table: a zeroed or truncated table,
// a wrong major version or a missing required slot is an ABI mismatch and
// leaves the registry unchanged. There is no implicit fallback to the first
// registered backend.

#include <cstddef>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <common/abi_guard.hpp>
#include <edgellm/backend/registry.hpp>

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
using edgellm::StatusCode;

template <typename Descriptor>
ellm_status test_stub(const Descriptor *) noexcept {
  return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
}

// A complete, self-consistent table: every required slot is a typed stub and
// no optional extension is advertised.
ellm_backend_api valid_api() {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<uint32_t>(sizeof(ellm_backend_api));
  api.provided_features = 0;
  api.open_device = test_stub<ellm_open_device_desc>;
  api.probe = test_stub<ellm_probe_desc>;
  api.load_model = test_stub<ellm_load_model_desc>;
  api.model_caps = test_stub<ellm_model_caps_desc>;
  api.create_sequence = test_stub<ellm_create_sequence_desc>;
  api.reserve = test_stub<ellm_reserve_desc>;
  api.estimate = test_stub<ellm_estimate_desc>;
  api.prepare = test_stub<ellm_prepare_desc>;
  api.submit = test_stub<ellm_submit_desc>;
  api.poll = test_stub<ellm_poll_desc>;
  api.read_result = test_stub<ellm_read_result_desc>;
  api.read_selection = test_stub<ellm_read_selection_desc>;
  api.release = test_stub<ellm_release_desc>;
  api.telemetry = test_stub<ellm_telemetry_desc>;
  api.drain = test_stub<ellm_drain_desc>;
  return api;
}

BackendDescriptor make_descriptor(std::string id,
                                  ellm_backend_api api = valid_api(),
                                  std::string device = "cpu") {
  return BackendDescriptor{
      .id = std::move(id), .device = std::move(device), .api = api};
}

ellm_backend_api with_required_null(std::size_t index) {
  ellm_backend_api api = valid_api();
  switch (index) {
  case 0:
    api.open_device = nullptr;
    break;
  case 1:
    api.probe = nullptr;
    break;
  case 2:
    api.load_model = nullptr;
    break;
  case 3:
    api.model_caps = nullptr;
    break;
  case 4:
    api.create_sequence = nullptr;
    break;
  case 5:
    api.reserve = nullptr;
    break;
  case 6:
    api.estimate = nullptr;
    break;
  case 7:
    api.prepare = nullptr;
    break;
  case 8:
    api.submit = nullptr;
    break;
  case 9:
    api.poll = nullptr;
    break;
  case 10:
    api.read_result = nullptr;
    break;
  case 11:
    api.read_selection = nullptr;
    break;
  case 12:
    api.release = nullptr;
    break;
  case 13:
    api.telemetry = nullptr;
    break;
  case 14:
    api.drain = nullptr;
    break;
  default:
    break;
  }
  return api;
}

void test_add_valid_descriptor() {
  BackendRegistry registry;
  const auto added = registry.add(make_descriptor("mock"));
  CHECK(added.has_value());
  CHECK(registry.all().size() == 1);
  CHECK(registry.all().front().id == "mock");
  CHECK(registry.all().front().device == "cpu");
  CHECK(registry.all().front().api.header.abi_version == ELLM_ABI_VERSION);
  CHECK(registry.all().front().api.open_device != nullptr);
}

void test_empty_id_rejected() {
  BackendRegistry registry;
  const auto added = registry.add(
      BackendDescriptor{.id = "", .device = "cpu", .api = valid_api()});
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::invalid_argument);
  CHECK(registry.all().empty());
}

void test_embedded_nul_rejected() {
  BackendRegistry registry;
  std::string id = "mo";
  id.push_back('\0');
  id += "ck";
  const auto added = registry.add(BackendDescriptor{
      .id = std::move(id), .device = "cpu", .api = valid_api()});
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::invalid_argument);
  CHECK(registry.all().empty());
}

void test_duplicate_registration_rejected() {
  BackendRegistry registry;
  const auto first = edgellm::register_mock(registry);
  CHECK(first.has_value());

  const auto second = edgellm::register_mock(registry);
  CHECK(!second.has_value());
  CHECK(second.error().code() == StatusCode::invalid_argument);
  CHECK(registry.all().size() == 1);
  CHECK(registry.all().front().id == "mock");
}

void test_ids_are_case_sensitive() {
  BackendRegistry registry;
  CHECK(registry.add(make_descriptor("Mock", valid_api(), "gpu")).has_value());
  CHECK(registry.add(make_descriptor("mock", valid_api(), "cpu")).has_value());
  CHECK(registry.all().size() == 2);

  const auto upper = registry.find("Mock");
  CHECK(upper.has_value());
  CHECK(upper.value().device == "gpu");

  const auto lower = registry.find("mock");
  CHECK(lower.has_value());
  CHECK(lower.value().device == "cpu");
}

void test_find_unknown_is_unsupported() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());

  const auto case_mismatch = registry.find("MOCK");
  CHECK(!case_mismatch.has_value());
  CHECK(case_mismatch.error().code() == StatusCode::unsupported_capability);

  const auto unknown = registry.find("no-such-backend");
  CHECK(!unknown.has_value());
  CHECK(unknown.error().code() == StatusCode::unsupported_capability);
  CHECK(registry.all().size() == 1);
}

void test_find_invalid_id_is_invalid_argument() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());

  const auto empty = registry.find(std::string_view{});
  CHECK(!empty.has_value());
  CHECK(empty.error().code() == StatusCode::invalid_argument);

  const std::string with_nul("mo\0ck", 5);
  const auto embedded_nul = registry.find(with_nul);
  CHECK(!embedded_nul.has_value());
  CHECK(embedded_nul.error().code() == StatusCode::invalid_argument);
}

// The returned descriptor owns its strings and dispatch table: it must stay
// valid after the registry and the temporary ID that produced it are gone.
void test_find_returns_owned_value() {
  const auto lookup = [] {
    BackendRegistry registry;
    if (!edgellm::register_mock(registry)) {
      std::fprintf(stderr, "FAIL: register_mock failed in scoped lookup\n");
      ++failures;
    }
    return registry.find(std::string("mock"));
  };
  const auto found = lookup();
  CHECK(found.has_value());
  CHECK(found.value().id == "mock");
  CHECK(found.value().device == "cpu");
  CHECK(found.value().api.header.abi_version == ELLM_ABI_VERSION);
  CHECK(found.value().api.drain != nullptr);
}

void test_rejected_adds_do_not_grow_registry() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());
  const std::size_t before = registry.all().size();

  CHECK(!registry.add(make_descriptor("")).has_value());
  CHECK(!registry.add(make_descriptor("mock")).has_value());
  CHECK(registry.all().size() == before);
  CHECK(registry.all().front().id == "mock");
}

void test_zero_table_rejected() {
  BackendRegistry registry;
  const auto added = registry.add(BackendDescriptor{
      .id = "broken", .device = "cpu", .api = ellm_backend_api{}});
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::abi_mismatch);
  CHECK(registry.all().empty());
}

void test_short_prefix_rejected() {
  BackendRegistry registry;

  ellm_backend_api header_only = valid_api();
  header_only.header.struct_size = static_cast<uint32_t>(sizeof(ellm_header));
  const auto short_header = registry.add(make_descriptor("short", header_only));
  CHECK(!short_header.has_value());
  CHECK(short_header.error().code() == StatusCode::abi_mismatch);

  ellm_backend_api truncated = valid_api();
  truncated.header.struct_size = ELLM_BACKEND_API_V1_REQUIRED_SIZE - 1u;
  const auto short_required =
      registry.add(make_descriptor("truncated", truncated));
  CHECK(!short_required.has_value());
  CHECK(short_required.error().code() == StatusCode::abi_mismatch);
  CHECK(registry.all().empty());
}

void test_wrong_major_rejected() {
  BackendRegistry registry;
  ellm_backend_api api = valid_api();
  api.header.abi_version = (2u << 16) | 1u;
  const auto added = registry.add(make_descriptor("future", api));
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::abi_mismatch);
  CHECK(registry.all().empty());
}

void test_each_required_slot_null_rejected() {
  constexpr std::size_t kRequiredSlots = 15;
  const ellm_backend_api complete = valid_api();
  CHECK(complete.open_device != nullptr);
  CHECK(complete.drain != nullptr);

  for (std::size_t index = 0; index < kRequiredSlots; ++index) {
    BackendRegistry registry;
    const auto added =
        registry.add(make_descriptor("incomplete", with_required_null(index)));
    CHECK(!added.has_value());
    if (added.has_value()) {
      continue;
    }
    CHECK(added.error().code() == StatusCode::abi_mismatch);
    CHECK(registry.all().empty());
  }
}

void test_larger_compatible_minor_accepted() {
  BackendRegistry registry;
  ellm_backend_api api = valid_api();
  api.header.abi_version = (1u << 16) | 2u;
  api.header.struct_size =
      static_cast<uint32_t>(sizeof(ellm_backend_api) + 32u);
  const auto added = registry.add(make_descriptor("newer-minor", api));
  CHECK(added.has_value());
  CHECK(registry.all().size() == 1);

  const auto found = registry.find("newer-minor");
  CHECK(found.has_value());
  CHECK(found.value().api.open_device != nullptr);
  CHECK(found.value().api.drain != nullptr);
}

void test_source_mutation_does_not_change_stored_copy() {
  BackendRegistry registry;
  ellm_backend_api api = valid_api();
  CHECK(registry.add(make_descriptor("copy", api)).has_value());

  const auto stub = &test_stub<ellm_open_device_desc>;
  api.open_device = nullptr;
  api.drain = nullptr;
  api.provided_features = ELLM_FEATURE_SNAPSHOT;
  api.snapshot = test_stub<ellm_snapshot_desc>;

  const auto found = registry.find("copy");
  CHECK(found.has_value());
  CHECK(found.value().api.open_device == stub);
  CHECK(found.value().api.drain != nullptr);
  CHECK(found.value().api.provided_features == 0);
  CHECK(found.value().api.snapshot == nullptr);
}

// A slot physically present in the caller's larger object but beyond the
// declared struct_size is absent; the feature bit then has no slot.
void test_optional_slot_beyond_declared_size_is_absent() {
  BackendRegistry registry;
  ellm_backend_api api = valid_api();
  api.header.struct_size = ELLM_BACKEND_API_V1_REQUIRED_SIZE;
  api.provided_features = ELLM_FEATURE_SNAPSHOT;
  api.snapshot = test_stub<ellm_snapshot_desc>;
  const auto added = registry.add(make_descriptor("tail-bit", api));
  CHECK(!added.has_value());
  CHECK(added.error().code() == StatusCode::abi_mismatch);
  CHECK(registry.all().empty());
}

// A declared size can end inside the snapshot pointer. The copied low bytes
// are nonzero, but the slot is not present, so advertising its feature must be
// an ABI mismatch rather than being accepted from a truncated pointer.
void test_optional_slot_ending_mid_pointer_is_absent() {
  const std::size_t offset = offsetof(ellm_backend_api, snapshot);

  {
    BackendRegistry registry;
    ellm_backend_api api = valid_api();
    api.header.struct_size =
        static_cast<uint32_t>(offset + sizeof(api.snapshot) / 2u);
    api.snapshot = test_stub<ellm_snapshot_desc>;
    api.provided_features = ELLM_FEATURE_SNAPSHOT;
    const auto added = registry.add(make_descriptor("mid-pointer", api));
    CHECK(!added.has_value());
    if (!added.has_value()) {
      CHECK(added.error().code() == StatusCode::abi_mismatch);
    }
    CHECK(registry.all().empty());
  }

  // Without the feature bit the partial pointer must not be retained either.
  {
    BackendRegistry registry;
    ellm_backend_api api = valid_api();
    api.header.struct_size =
        static_cast<uint32_t>(offset + sizeof(api.snapshot) / 2u);
    api.snapshot = test_stub<ellm_snapshot_desc>;
    CHECK(registry.add(make_descriptor("mid-unused", api)).has_value());
    const auto found = registry.find("mid-unused");
    CHECK(found.has_value());
    if (found.has_value()) {
      CHECK(found.value().api.snapshot == nullptr);
      CHECK(found.value().api.provided_features == 0);
    }
  }
}

// With no feature bit, the same out-of-prefix slot must not be retained: the
// owned copy stops at the declared size.
void test_tail_beyond_declared_size_is_not_retained() {
  BackendRegistry registry;
  ellm_backend_api api = valid_api();
  api.header.struct_size = ELLM_BACKEND_API_V1_REQUIRED_SIZE;
  api.snapshot = test_stub<ellm_snapshot_desc>;
  CHECK(registry.add(make_descriptor("tail-unused", api)).has_value());

  const auto found = registry.find("tail-unused");
  CHECK(found.has_value());
  CHECK(found.value().api.snapshot == nullptr);
  CHECK(found.value().api.provided_features == 0);
}

void test_feature_bits_require_matching_slots() {
  const auto stub = test_stub<ellm_snapshot_desc>;

  {
    BackendRegistry registry;
    ellm_backend_api api = valid_api();
    api.provided_features = ELLM_FEATURE_SNAPSHOT;
    const auto added = registry.add(make_descriptor("bit-only", api));
    CHECK(!added.has_value());
    CHECK(added.error().code() == StatusCode::abi_mismatch);
    CHECK(registry.all().empty());
  }

  {
    BackendRegistry registry;
    ellm_backend_api api = valid_api();
    api.snapshot = stub;
    const auto added = registry.add(make_descriptor("slot-only", api));
    CHECK(!added.has_value());
    CHECK(added.error().code() == StatusCode::abi_mismatch);
    CHECK(registry.all().empty());
  }

  {
    BackendRegistry registry;
    ellm_backend_api api = valid_api();
    api.provided_features = ELLM_FEATURE_SNAPSHOT;
    api.snapshot = stub;
    const auto added = registry.add(make_descriptor("consistent", api));
    CHECK(added.has_value());
    CHECK(registry.all().size() == 1);
  }

  {
    BackendRegistry registry;
    ellm_backend_api api = valid_api();
    api.provided_features = 1u << 20;
    const auto added = registry.add(make_descriptor("unknown-bit", api));
    CHECK(!added.has_value());
    CHECK(added.error().code() == StatusCode::abi_mismatch);
    CHECK(registry.all().empty());
  }
}

void test_register_mock_supplies_complete_table() {
  BackendRegistry registry;
  CHECK(edgellm::register_mock(registry).has_value());

  const auto found = registry.find("mock");
  CHECK(found.has_value());
  const ellm_backend_api &api = found.value().api;
  CHECK(api.header.abi_version == ELLM_ABI_VERSION);
  CHECK(api.header.struct_size == sizeof(ellm_backend_api));
  CHECK(api.provided_features ==
        (ELLM_FEATURE_TRANSACTION | ELLM_FEATURE_MEMORY_REPORT));
  CHECK(api.open_device != nullptr);
  CHECK(api.probe != nullptr);
  CHECK(api.load_model != nullptr);
  CHECK(api.model_caps != nullptr);
  CHECK(api.create_sequence != nullptr);
  CHECK(api.reserve != nullptr);
  CHECK(api.estimate != nullptr);
  CHECK(api.prepare != nullptr);
  CHECK(api.submit != nullptr);
  CHECK(api.poll != nullptr);
  CHECK(api.read_result != nullptr);
  CHECK(api.read_selection != nullptr);
  CHECK(api.release != nullptr);
  CHECK(api.telemetry != nullptr);
  CHECK(api.drain != nullptr);
  CHECK(api.snapshot == nullptr);
  CHECK(api.share == nullptr);
  CHECK(api.copy == nullptr);
  CHECK(api.rollback == nullptr);
  CHECK(api.device_sampling == nullptr);
  // The real backend guards a null descriptor before touching state.
  CHECK(api.open_device(nullptr) == ELLM_STATUS_INVALID_ARGUMENT);
}

void test_normalize_status_rejects_unknown_values() {
  CHECK(edgellm::normalize_status(ELLM_STATUS_OK) == ELLM_STATUS_OK);
  CHECK(edgellm::normalize_status(ELLM_STATUS_PENDING) == ELLM_STATUS_PENDING);
  CHECK(edgellm::normalize_status(ELLM_STATUS_IO_ERROR) ==
        ELLM_STATUS_IO_ERROR);
  CHECK(edgellm::normalize_status(static_cast<ellm_status>(42)) ==
        ELLM_STATUS_INTERNAL_INVARIANT);
  CHECK(edgellm::normalize_status(static_cast<ellm_status>(-99)) ==
        ELLM_STATUS_INTERNAL_INVARIANT);
}

void test_guard_thunk_maps_exceptions_and_unknown_status() {
  CHECK(edgellm::guard_thunk([] { return ELLM_STATUS_OK; }) == ELLM_STATUS_OK);
  CHECK(edgellm::guard_thunk([] { return static_cast<ellm_status>(1234); }) ==
        ELLM_STATUS_INTERNAL_INVARIANT);
  CHECK(edgellm::guard_thunk([]() -> ellm_status { throw std::bad_alloc(); }) ==
        ELLM_STATUS_RESOURCE_EXHAUSTED);
  CHECK(edgellm::guard_thunk([]() -> ellm_status {
          throw std::runtime_error("boom");
        }) == ELLM_STATUS_INTERNAL_INVARIANT);
}

void test_api_field_present_respects_declared_size() {
  ellm_backend_api api = valid_api();
  api.header.struct_size = ELLM_BACKEND_API_V1_REQUIRED_SIZE;
  CHECK(!edgellm::api_field_present(api, offsetof(ellm_backend_api, snapshot),
                                    sizeof(api.snapshot)));

  api.header.struct_size = static_cast<uint32_t>(sizeof(ellm_backend_api));
  CHECK(edgellm::api_field_present(api, offsetof(ellm_backend_api, snapshot),
                                   sizeof(api.snapshot)));
  CHECK(edgellm::api_field_present(api, 0, sizeof(api.header)));
  CHECK(!edgellm::api_field_present(api, sizeof(ellm_backend_api), 1));
}

} // namespace

int main() {
  test_add_valid_descriptor();
  test_empty_id_rejected();
  test_embedded_nul_rejected();
  test_duplicate_registration_rejected();
  test_ids_are_case_sensitive();
  test_find_unknown_is_unsupported();
  test_find_invalid_id_is_invalid_argument();
  test_find_returns_owned_value();
  test_rejected_adds_do_not_grow_registry();
  test_zero_table_rejected();
  test_short_prefix_rejected();
  test_wrong_major_rejected();
  test_each_required_slot_null_rejected();
  test_larger_compatible_minor_accepted();
  test_source_mutation_does_not_change_stored_copy();
  test_optional_slot_beyond_declared_size_is_absent();
  test_optional_slot_ending_mid_pointer_is_absent();
  test_tail_beyond_declared_size_is_not_retained();
  test_feature_bits_require_matching_slots();
  test_register_mock_supplies_complete_table();
  test_normalize_status_rejects_unknown_values();
  test_guard_thunk_maps_exceptions_and_unknown_status();
  test_api_field_present_respects_declared_size();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

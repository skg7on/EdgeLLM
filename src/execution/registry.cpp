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

#include <edgellm/backend/registry.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>

#include <common/abi_guard.hpp>

namespace edgellm {
namespace {

// An ID is addressable only when it is nonempty and free of embedded NUL
// bytes; otherwise C-string consumers would observe a truncated identity.
[[nodiscard]] bool valid_id(std::string_view id) noexcept {
  return !id.empty() && id.find('\0') == std::string_view::npos;
}

[[nodiscard]] Error invalid_id_error(std::string_view operation) {
  return Error(StatusCode::invalid_argument,
               "backend: " + std::string(operation) +
                   " requires a nonempty ID without embedded NUL bytes");
}

[[nodiscard]] Error abi_mismatch(std::string context) {
  return Error(StatusCode::abi_mismatch, std::move(context));
}

struct NamedSlot {
  const char *name;
  bool present;
};

struct FeatureSlot {
  std::uint32_t feature;
  const char *name;
  bool present;
};

// A declared struct_size can end inside an optional pointer slot. The copy then
// retains only the low bytes of that pointer, which are nonzero and would look
// present to a raw null check. Clear every slot outside the declared range so
// the owned table never exposes a truncated pointer.
void clear_absent_optional_slots(ellm_backend_api &api) noexcept {
  if (!api_field_present(api, offsetof(ellm_backend_api, snapshot),
                         sizeof(api.snapshot))) {
    api.snapshot = nullptr;
  }
  if (!api_field_present(api, offsetof(ellm_backend_api, share),
                         sizeof(api.share))) {
    api.share = nullptr;
  }
  if (!api_field_present(api, offsetof(ellm_backend_api, copy),
                         sizeof(api.copy))) {
    api.copy = nullptr;
  }
  if (!api_field_present(api, offsetof(ellm_backend_api, rollback),
                         sizeof(api.rollback))) {
    api.rollback = nullptr;
  }
  if (!api_field_present(api, offsetof(ellm_backend_api, device_sampling),
                         sizeof(api.device_sampling))) {
    api.device_sampling = nullptr;
  }
}

// Validates the owned copy, never the caller's table, so a later mutation of
// the source cannot change what was accepted. The header was already checked
// against ELLM_BACKEND_API_V1_REQUIRED_SIZE, so every required slot lies
// inside the copied prefix.
[[nodiscard]] Result<void>
validate_dispatch_slots(const ellm_backend_api &api) {
  const std::array<NamedSlot, 15> required = {{
      {"open_device", api.open_device != nullptr},
      {"probe", api.probe != nullptr},
      {"load_model", api.load_model != nullptr},
      {"model_caps", api.model_caps != nullptr},
      {"create_sequence", api.create_sequence != nullptr},
      {"reserve", api.reserve != nullptr},
      {"estimate", api.estimate != nullptr},
      {"prepare", api.prepare != nullptr},
      {"submit", api.submit != nullptr},
      {"poll", api.poll != nullptr},
      {"read_result", api.read_result != nullptr},
      {"read_selection", api.read_selection != nullptr},
      {"release", api.release != nullptr},
      {"telemetry", api.telemetry != nullptr},
      {"drain", api.drain != nullptr},
  }};
  for (const NamedSlot &slot : required) {
    if (!slot.present) {
      return fail<void>(abi_mismatch(
          std::string("backend: dispatch table is missing required slot '") +
          slot.name + "'"));
    }
  }

  if ((api.provided_features & ~kKnownFeatureMask) != 0) {
    return fail<void>(abi_mismatch(
        "backend: dispatch table advertises an unknown feature bit"));
  }

  // An optional slot is present only when it lies fully inside the declared
  // range and holds a real pointer. A partially copied slot is absent even if
  // its low bytes are nonzero.
  const std::array<FeatureSlot, 5> optional = {{
      {ELLM_FEATURE_SNAPSHOT, "snapshot",
       api_field_present(api, offsetof(ellm_backend_api, snapshot),
                         sizeof(api.snapshot)) &&
           api.snapshot != nullptr},
      {ELLM_FEATURE_PREFIX_SHARING, "share",
       api_field_present(api, offsetof(ellm_backend_api, share),
                         sizeof(api.share)) &&
           api.share != nullptr},
      {ELLM_FEATURE_COPY, "copy",
       api_field_present(api, offsetof(ellm_backend_api, copy),
                         sizeof(api.copy)) &&
           api.copy != nullptr},
      {ELLM_FEATURE_ROLLBACK, "rollback",
       api_field_present(api, offsetof(ellm_backend_api, rollback),
                         sizeof(api.rollback)) &&
           api.rollback != nullptr},
      {ELLM_FEATURE_DEVICE_SAMPLING, "device_sampling",
       api_field_present(api, offsetof(ellm_backend_api, device_sampling),
                         sizeof(api.device_sampling)) &&
           api.device_sampling != nullptr},
  }};
  for (const FeatureSlot &slot : optional) {
    const bool advertised = (api.provided_features & slot.feature) != 0;
    if (advertised != slot.present) {
      return fail<void>(
          abi_mismatch(std::string("backend: feature bit and optional slot '") +
                       slot.name + "' disagree"));
    }
  }
  return ok();
}

} // namespace

Result<void> BackendRegistry::add(BackendDescriptor descriptor) {
  if (!valid_id(descriptor.id)) {
    return fail<void>(invalid_id_error("registration"));
  }
  if (ellm_check_header(&descriptor.api.header,
                        ELLM_BACKEND_API_V1_REQUIRED_SIZE) != ELLM_STATUS_OK) {
    return fail<void>(
        abi_mismatch("backend: dispatch table has an incompatible header"));
  }

  // The table is a C ABI POD, so an owned byte copy is the only ownership
  // representation. Zero the destination first and copy at most the bytes the
  // source declares: a newer minor's larger table is accepted without reading
  // or retaining any unknown tail bytes.
  ellm_backend_api stored{};
  const std::size_t declared = descriptor.api.header.struct_size;
  std::memcpy(&stored, &descriptor.api,
              std::min(declared, sizeof(ellm_backend_api)));
  clear_absent_optional_slots(stored);
  descriptor.api = stored;

  if (auto valid = validate_dispatch_slots(stored); !valid) {
    return valid;
  }

  const bool duplicate = std::ranges::any_of(
      backends_, [&descriptor](const BackendDescriptor &entry) {
        return entry.id == descriptor.id;
      });
  if (duplicate) {
    return fail<void>(
        Error(StatusCode::invalid_argument,
              "backend: duplicate registration for '" + descriptor.id + "'"));
  }
  backends_.push_back(std::move(descriptor));
  return ok();
}

Result<BackendDescriptor> BackendRegistry::find(std::string_view id) const {
  if (!valid_id(id)) {
    return fail<BackendDescriptor>(invalid_id_error("lookup"));
  }
  const auto it =
      std::ranges::find_if(backends_, [id](const BackendDescriptor &entry) {
        return entry.id == id;
      });
  if (it == backends_.end()) {
    return fail<BackendDescriptor>(
        Error(StatusCode::unsupported_capability,
              "backend: no registered backend for '" + std::string(id) + "'"));
  }
  return ok(*it);
}

} // namespace edgellm

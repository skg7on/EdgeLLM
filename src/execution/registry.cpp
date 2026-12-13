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
#include <string>
#include <string_view>
#include <utility>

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

} // namespace

Result<void> BackendRegistry::add(BackendDescriptor descriptor) {
  if (!valid_id(descriptor.id)) {
    return fail<void>(invalid_id_error("registration"));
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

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

#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

// A built-in backend identity. The descriptor owns its strings and an owned
// copy of the backend's dispatch table, so a value returned by lookup stays
// valid after the source registry, the temporary that produced the ID, or the
// caller's table goes away.
struct BackendDescriptor {
  std::string id;
  std::string device;
  ellm_backend_api api;
};

// Explicit, case-sensitive built-in backend registry. IDs are unique. An
// invalid or duplicate descriptor is rejected and leaves the registry
// unchanged, so the first entry always wins.
class BackendRegistry {
public:
  // Registers `descriptor`. An empty ID, an embedded NUL, or an ID already
  // present (case-sensitive) is rejected with `invalid_argument`.
  Result<void> add(BackendDescriptor descriptor);

  // Returns an owned copy of the entry for `id`. An empty ID or one with an
  // embedded NUL is rejected with `invalid_argument`; an unknown nonempty ID
  // returns `unsupported_capability`. There is no fallback to another backend.
  [[nodiscard]] Result<BackendDescriptor> find(std::string_view id) const;

  // Selects the named backend, opens ordinal 0, probes the device, loads the
  // model from `source`, negotiates against `choices` and returns a move-only
  // session. The sequence is lookup -> open -> probe -> load -> model caps ->
  // selection. Every failure unwinds acquired handles in reverse through the
  // allocating backend; there is no cross-backend retry and no row mixing.
  [[nodiscard]] Result<BackendSession>
  open(std::string_view id, const ModelSource &source,
       std::span<const ProfileRequest> choices) const;

  [[nodiscard]] std::span<const BackendDescriptor> all() const noexcept {
    return backends_;
  }

private:
  std::vector<BackendDescriptor> backends_;
};

// Registers the deterministic mock backend. Registration is explicit so
// static initialization order never decides which backends exist.
Result<void> register_mock(BackendRegistry &registry);

} // namespace edgellm

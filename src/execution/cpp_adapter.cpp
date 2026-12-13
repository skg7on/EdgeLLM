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

#include <edgellm/backend/cpp_adapter.hpp>

#include <cstdint>
#include <memory>
#include <new>
#include <utility>

#include <common/abi_guard.hpp>

namespace edgellm {

// The private constructor is reachable only through this public proxy, which
// lets std::make_shared own the allocation without a raw new in the factory.
struct BackendDomain::MakeShared : BackendDomain {
  MakeShared(ellm_backend_api api, std::uint32_t owner)
      : BackendDomain(api, owner) {}
};

BackendDomain::BackendDomain(ellm_backend_api api, std::uint32_t owner) noexcept
    : api_(api), owner_(owner) {}

Result<std::shared_ptr<BackendDomain>>
BackendDomain::create(ellm_backend_api api, std::uint32_t owner) noexcept {
  if (owner == 0 || owner >= (std::uint32_t{1} << ELLM_HANDLE_OWNER_BITS)) {
    return fail<std::shared_ptr<BackendDomain>>(
        Error(StatusCode::invalid_argument, "bad owner"));
  }
  try {
    std::shared_ptr<MakeShared> concrete =
        std::make_shared<MakeShared>(api, owner);
    return ok(std::shared_ptr<BackendDomain>(std::move(concrete)));
  } catch (const std::bad_alloc &) {
    return fail<std::shared_ptr<BackendDomain>>(
        Error(StatusCode::resource_exhausted, "cannot allocate"));
  } catch (...) {
    return fail<std::shared_ptr<BackendDomain>>(
        Error(StatusCode::internal_invariant, "create failed"));
  }
}

Result<void> BackendDomain::validate(ellm_handle handle,
                                     HandleKind expected) const noexcept {
  if (handle == ELLM_HANDLE_INVALID) {
    return fail<void>(Error(StatusCode::invalid_argument, "handle is zero"));
  }
  if (ellm_handle_kind(handle) != static_cast<std::uint32_t>(expected)) {
    return fail<void>(Error(StatusCode::invalid_argument, "kind mismatch"));
  }
  if (ellm_handle_owner(handle) != owner_) {
    return fail<void>(Error(StatusCode::invalid_argument, "owner mismatch"));
  }
  return ok();
}

Result<void> BackendDomain::release(ellm_handle handle,
                                    HandleKind kind) noexcept {
  if (auto valid = validate(handle, kind); !valid) {
    return valid;
  }
  if (api_.release == nullptr) {
    return fail<void>(Error(StatusCode::internal_invariant, "release absent"));
  }

  ellm_release_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_release_desc));
  desc.handle = handle;
  desc.kind = static_cast<std::uint32_t>(kind);
  desc.flags = 0;

  // A C++ backend whose release thunk throws must not escape this noexcept
  // boundary; normalize the exception into the same typed status path as a
  // returned failure.
  const ellm_status status =
      guard_thunk([&]() -> ellm_status { return api_.release(&desc); });
  if (status == ELLM_STATUS_OK) {
    return ok();
  }
  return fail<void>(Error(to_status_code(status), "release failed"));
}

} // namespace edgellm

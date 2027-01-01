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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>

#include <edgellm/backend/abi.h>

namespace edgellm {

// Test-only negotiated capability carried by the scripted mock and by any test
// wrapper that preserves its device rows. It is deliberately outside the public
// model contract: it lets the engine recognize the scripted fault authority
// without matching a literal backend id, so a wrapped mock still exercises the
// recoverable-fault path. It backs no dispatch slot and needs no table entry.
// The highest bit keeps it clear of the public feature bits allocated above.
inline constexpr std::uint32_t kScriptedFaultFeature = 1u << 31;

// Every negotiated feature bit the core understands. Anything else is an
// invented value and fails closed rather than being ignored. Shared by the
// registry's dispatch-table validation and profile negotiation so the two
// cannot drift.
inline constexpr std::uint32_t kKnownFeatureMask =
    ELLM_FEATURE_DENSE | ELLM_FEATURE_PAGED | ELLM_FEATURE_OPAQUE |
    ELLM_FEATURE_RAGGED_BATCH | ELLM_FEATURE_SNAPSHOT |
    ELLM_FEATURE_DEVICE_SAMPLING | ELLM_FEATURE_PREFIX_SHARING |
    ELLM_FEATURE_COPY | ELLM_FEATURE_ROLLBACK | ELLM_FEATURE_TRANSACTION |
    ELLM_FEATURE_MEMORY_REPORT | kScriptedFaultFeature;

// Feature bits that require a matching optional dispatch entry. A caps row may
// advertise one of these only when the validated table provides it.
inline constexpr std::uint32_t kOptionalFeatureMask =
    ELLM_FEATURE_SNAPSHOT | ELLM_FEATURE_PREFIX_SHARING | ELLM_FEATURE_COPY |
    ELLM_FEATURE_ROLLBACK | ELLM_FEATURE_DEVICE_SAMPLING;

// Features that extend an existing operation instead of adding a slot. They
// still require the dispatch table to advertise the bit before a profile row
// or a caller may rely on them.
inline constexpr std::uint32_t kTransactionFeatureMask =
    ELLM_FEATURE_TRANSACTION | ELLM_FEATURE_MEMORY_REPORT;

inline constexpr std::uint32_t kTableBackedFeatureMask =
    kOptionalFeatureMask | kTransactionFeatureMask;

// Maps an arbitrary status value onto the documented ABI enum. A value a
// backend invents (for example a vendor SDK code leaking through) becomes an
// internal invariant failure rather than a status the core might retry.
constexpr ellm_status normalize_status(ellm_status status) noexcept {
  switch (status) {
  case ELLM_STATUS_OK:
  case ELLM_STATUS_PENDING:
  case ELLM_STATUS_TIMEOUT:
  case ELLM_STATUS_INVALID_ARGUMENT:
  case ELLM_STATUS_UNSUPPORTED_CAPABILITY:
  case ELLM_STATUS_RESOURCE_EXHAUSTED:
  case ELLM_STATUS_CANCELLED:
  case ELLM_STATUS_DEADLINE_EXCEEDED:
  case ELLM_STATUS_DEVICE_LOST:
  case ELLM_STATUS_INTERNAL_INVARIANT:
  case ELLM_STATUS_IO_ERROR:
  case ELLM_STATUS_ABI_MISMATCH:
  case ELLM_STATUS_BACKPRESSURE:
    return status;
  default:
    return ELLM_STATUS_INTERNAL_INVARIANT;
  }
}

// Runs one C thunk body and converts every C++ escape into an ellm_status.
// Allocation failure is resource_exhausted; any other exception is an internal
// invariant failure. The wrapper itself never throws across the C boundary.
template <typename F> ellm_status guard_thunk(F &&f) noexcept {
  try {
    return normalize_status(
        static_cast<ellm_status>(std::invoke(std::forward<F>(f))));
  } catch (const std::bad_alloc &) {
    return ELLM_STATUS_RESOURCE_EXHAUSTED;
  } catch (...) {
    return ELLM_STATUS_INTERNAL_INVARIANT;
  }
}

// True when a member at [offset, offset + size) lies fully inside the byte
// range the table's own header declares. Callers must check this before
// inspecting an optional trailing slot.
inline bool api_field_present(const ellm_backend_api &api, std::size_t offset,
                              std::size_t size) noexcept {
  const std::size_t declared = api.header.struct_size;
  return offset <= declared && size <= declared - offset;
}

} // namespace edgellm

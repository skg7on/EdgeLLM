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

// T-M2-02.core_audit: a standalone consumer of the public backend headers.
//
// This translation unit includes only `include/edgellm/backend` through the
// installed/portable include path. It pins a few ABI invariants at compile
// time, links no first-party library and never calls a backend. It never
// references MLX, Metal, Accelerate or Python. The audit script verifies the
// compile command carries only the portable include path and inspects the
// resulting binary with `otool -L`/`readelf -d` and `nm -u`.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/mock_events.hpp>
#include <edgellm/backend/registry.hpp>

namespace {

// Versioned ABI invariants: a 1.1 table whose required prefix ends at the
// first optional slot, with fixed-width handles and header-first structures.
static_assert(ELLM_ABI_MAJOR == 1u);
static_assert(ELLM_ABI_MINOR == 1u);
static_assert(ELLM_ABI_VERSION == ((1u << 16) | 1u));
static_assert(sizeof(ellm_handle) == sizeof(std::uint64_t));
static_assert(ELLM_HANDLE_KIND_BITS + ELLM_HANDLE_OWNER_BITS +
                  ELLM_HANDLE_GENERATION_BITS + ELLM_HANDLE_INDEX_BITS ==
              64u);
static_assert(ELLM_BACKEND_API_V1_REQUIRED_SIZE ==
              offsetof(ellm_backend_api, snapshot));

// Every descriptor is header-first and standard-layout so a C client can
// construct it with the same layout rules as the core.
static_assert(std::is_standard_layout_v<ellm_header>);
static_assert(std::is_standard_layout_v<ellm_model_caps>);
static_assert(std::is_standard_layout_v<ellm_batch_item>);
static_assert(std::is_standard_layout_v<ellm_batch_desc>);
static_assert(std::is_standard_layout_v<ellm_profile_row>);
static_assert(std::is_standard_layout_v<ellm_result_item>);
static_assert(std::is_standard_layout_v<ellm_backend_api>);
static_assert(std::is_trivially_copyable_v<ellm_header>);
static_assert(offsetof(ellm_model_caps, header) == 0u);
static_assert(offsetof(ellm_batch_desc, header) == 0u);
static_assert(offsetof(ellm_backend_api, header) == 0u);

// The typed adapter exposes one ownership scope per backend owner and a
// move-only handle owner for every kind the core issues.
static_assert(static_cast<std::uint32_t>(edgellm::HandleKind::device) ==
              ELLM_HANDLE_DEVICE);
static_assert(static_cast<std::uint32_t>(edgellm::HandleKind::result) ==
              ELLM_HANDLE_RESULT);
static_assert(!std::is_copy_constructible_v<edgellm::Device>);
static_assert(std::is_move_constructible_v<edgellm::Device>);

} // namespace

int main() { return 0; }

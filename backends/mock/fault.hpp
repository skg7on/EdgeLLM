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

#include "state/sequence_state.hpp"

namespace edgellm::execution::detail {

// The scripted mock's private fault authority. Only translation units that
// deliberately include this mock-owned header can mint the capability; the
// core header only forward-declares the struct. Task 5 must call this only when
// the device backend is the scripted mock and the worker's fenced reply carries
// ELLM_STATUS_IO_ERROR with ELLM_STATE_INVALID.
struct ScriptedMockFaultAuthority {
  [[nodiscard]] static RecoverableMockFault issue_mock_fault() noexcept {
    return RecoverableMockFault();
  }
};

} // namespace edgellm::execution::detail

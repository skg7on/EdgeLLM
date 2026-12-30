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

#include <cstdint>

namespace edgellm {

// Incremental cost of one admission, mirroring RFC §14.3 / ADR 0005 §2.
// Shared by the M1 single-request LocalBudget and the M2.04 engine-wide
// reservation ledger.
struct MemoryEstimate {
  std::uint64_t extra_resident_bytes = 0;
  std::uint64_t extra_peak_temp_bytes = 0;
  std::uint64_t required_free_slots = 0;
  std::uint64_t confidence_margin = 0;
};

} // namespace edgellm

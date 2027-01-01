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

#include <edgellm/types.hpp>

namespace edgellm::mlx_backend {

// Apple-private OS memory observations, kept separate from the MLX allocator
// counters and never summed with them. Each reading carries its own
// availability flag; an unavailable observation is zero, never fabricated.
struct HostMemorySample {
  bool footprint_available = false;
  std::uint64_t phys_footprint_bytes = 0;
  bool pressure_available = false;
  // 0 normal, 1 warning, 2 critical.
  std::uint32_t pressure_level = 0;
  bool swap_available = false;
  std::uint64_t swap_used_bytes = 0;
  bool physical_memory_available = false;
  std::uint64_t physical_memory_bytes = 0;
};

// Reads Mach TASK_VM_INFO.phys_footprint, the current OS memory-pressure level
// and vm.swapusage. Missing readings leave their flag clear with a zero value.
[[nodiscard]] Result<HostMemorySample> sample_memory() noexcept;

} // namespace edgellm::mlx_backend

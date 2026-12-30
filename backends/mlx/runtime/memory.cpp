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

#include "runtime/memory.hpp"

#include <cstddef>
#include <cstdint>

#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>

namespace edgellm::mlx_backend {

Result<HostMemorySample> sample_memory() noexcept {
  HostMemorySample out;

  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  const kern_return_t task_status =
      task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count);
  if (task_status == KERN_SUCCESS && count >= TASK_VM_INFO_COUNT) {
    out.footprint_available = true;
    out.phys_footprint_bytes = static_cast<std::uint64_t>(info.phys_footprint);
  }

  // macOS reports the memory-pressure level as 1 normal, 2 warning, 4
  // critical. An unrecognized value stays unavailable.
  std::uint32_t pressure = 0;
  std::size_t pressure_size = sizeof(pressure);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure,
                   &pressure_size, nullptr, 0) == 0) {
    if (pressure == 1) {
      out.pressure_available = true;
      out.pressure_level = 0;
    } else if (pressure == 2) {
      out.pressure_available = true;
      out.pressure_level = 1;
    } else if (pressure == 4) {
      out.pressure_available = true;
      out.pressure_level = 2;
    }
  }

  xsw_usage swap{};
  std::size_t swap_size = sizeof(swap);
  if (sysctlbyname("vm.swapusage", &swap, &swap_size, nullptr, 0) == 0) {
    out.swap_available = true;
    out.swap_used_bytes = static_cast<std::uint64_t>(swap.xsu_used);
  }

  std::uint64_t memory = 0;
  std::size_t memory_size = sizeof(memory);
  if (sysctlbyname("hw.memsize", &memory, &memory_size, nullptr, 0) == 0) {
    out.physical_memory_available = true;
    out.physical_memory_bytes = memory;
  }
  return ok(out);
}

} // namespace edgellm::mlx_backend

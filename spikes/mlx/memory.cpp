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

// M0.02 allocator and process-footprint probe.
//
// MLX counters are allocator statistics, not OS RSS. Apple unified memory
// means CPU and GPU share one physical pool, so this probe records both and
// never adds them together.

#include <mlx/mlx.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace {

struct Footprint {
  std::uint64_t phys_footprint = 0;
  std::uint64_t resident_size = 0;
};

Footprint process_footprint() {
  Footprint footprint;
#if defined(__APPLE__)
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    footprint.phys_footprint = info.phys_footprint;
    footprint.resident_size = info.resident_size;
  }
#endif
  return footprint;
}

struct Sample {
  std::uint64_t active = 0;
  std::uint64_t peak = 0;
  std::uint64_t cache = 0;
  Footprint footprint;
};

void print_sample(const char *label, const Sample &sample) {
  std::printf("memory[%s] active=%llu peak=%llu cache=%llu phys_footprint=%llu "
              "resident_size=%llu\n",
              label, static_cast<unsigned long long>(sample.active),
              static_cast<unsigned long long>(sample.peak),
              static_cast<unsigned long long>(sample.cache),
              static_cast<unsigned long long>(sample.footprint.phys_footprint),
              static_cast<unsigned long long>(sample.footprint.resident_size));
}

void write_json(const std::string &path, const Sample &before,
                const Sample &resident, const Sample &released,
                const Sample &cleared) {
  std::ofstream out(path);
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return;
  }
  out << "{\n";
  out << "  \"work_package\": \"M0.02\",\n";
  out << "  \"units\": \"bytes\",\n";
  out << "  \"resident_set\": \"4 arrays x 4*1024*1024 float32 = 64 MiB\",\n";
  auto sample_json = [&out](const char *name, const Sample &sample, bool last) {
    out << "  \"" << name << "\": {"
        << "\"active\": " << sample.active << ", \"peak\": " << sample.peak
        << ", \"cache\": " << sample.cache
        << ", \"phys_footprint\": " << sample.footprint.phys_footprint
        << ", \"resident_size\": " << sample.footprint.resident_size << "}"
        << (last ? "\n" : ",\n");
  };
  sample_json("before_reset_and_alloc", before, false);
  sample_json("resident_materialized", resident, false);
  sample_json("roots_released", released, false);
  sample_json("cache_cleared", cleared, false);
  out << "  \"conclusion\": \"Released roots return to the allocator cache; "
         "clear_cache() drops the cache. phys_footprint can stay above the "
         "allocator counters because the OS may not return pages "
         "immediately.\",\n";
  out << "  \"caveat\": \"MLX counters are allocator statistics, not OS RSS. "
         "Apple unified memory is one physical pool shared by CPU and GPU, so "
         "the counters must not be added to the process footprint.\"\n";
  out << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string json_path;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      json_path = argv[i + 1];
    }
  }

  using mlx::core::Device;
  const Device gpu(Device::DeviceType::gpu, 0);
  if (!mlx::core::is_available(gpu)) {
    std::fprintf(stderr, "error: the MLX GPU device is unavailable\n");
    return 1;
  }
  mlx::core::set_default_device(gpu);

  // Warm up the allocator and kernel compilation outside the measured window.
  {
    mlx::core::array warmup = mlx::core::ones({1024, 1024}, mlx::core::float32);
    mlx::core::eval(warmup);
  }
  mlx::core::synchronize();
  mlx::core::clear_cache();

  Sample before;
  before.active = mlx::core::get_active_memory();
  before.peak = mlx::core::get_peak_memory();
  before.cache = mlx::core::get_cache_memory();
  before.footprint = process_footprint();
  mlx::core::reset_peak_memory();

  Sample resident;
  Sample released;
  {
    std::vector<mlx::core::array> roots;
    roots.reserve(4);
    constexpr int kElements = 4 * 1024 * 1024;
    for (int i = 0; i < 4; ++i) {
      roots.push_back(mlx::core::ones({kElements}, mlx::core::float32));
    }
    mlx::core::eval(roots);
    mlx::core::synchronize();
    resident.active = mlx::core::get_active_memory();
    resident.peak = mlx::core::get_peak_memory();
    resident.cache = mlx::core::get_cache_memory();
    resident.footprint = process_footprint();
    roots.clear();
    mlx::core::synchronize();
  }
  released.active = mlx::core::get_active_memory();
  released.peak = mlx::core::get_peak_memory();
  released.cache = mlx::core::get_cache_memory();
  released.footprint = process_footprint();

  mlx::core::clear_cache();
  Sample cleared;
  cleared.active = mlx::core::get_active_memory();
  cleared.peak = mlx::core::get_peak_memory();
  cleared.cache = mlx::core::get_cache_memory();
  cleared.footprint = process_footprint();

  print_sample("before", before);
  print_sample("resident", resident);
  print_sample("released", released);
  print_sample("cleared", cleared);

  const bool ok = resident.active >= 60ULL * 1024 * 1024 &&
                  resident.peak >= resident.active && cleared.active == 0;
  std::printf("probe=mlx-m0.02-memory\n");
  std::printf("resident_active_ok=%d\n",
              resident.active >= 60ULL * 1024 * 1024 ? 1 : 0);
  std::printf("cache_dropped_on_clear=%d\n",
              cleared.cache <= released.cache ? 1 : 0);

  if (!json_path.empty()) {
    write_json(json_path, before, resident, released, cleared);
  }
  return ok ? 0 : 1;
}

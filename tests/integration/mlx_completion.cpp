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

// T-M0-02.completion: MLX completion, lease, fence and allocator behavior.
//
// The lease here is a spike analogue of the M2 execution lease, not the
// frozen backend ABI. The measured conclusions feed the M0.05 completion
// primitive and the M2 transaction design.

#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using mlx::core::array;

double now_us() {
  return static_cast<double>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(
                 std::chrono::steady_clock::now().time_since_epoch())
                 .count()) /
         1000.0;
}

struct Summary {
  double min_us = 0.0;
  double median_us = 0.0;
  double max_us = 0.0;
};

Summary summarize(std::vector<double> samples) {
  Summary summary;
  if (samples.empty()) {
    return summary;
  }
  std::sort(samples.begin(), samples.end());
  summary.min_us = samples.front();
  summary.max_us = samples.back();
  const std::size_t middle = samples.size() / 2;
  summary.median_us = samples.size() % 2 == 0
                          ? 0.5 * (samples[middle - 1] + samples[middle])
                          : samples[middle];
  return summary;
}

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

class ExecutionLease {
public:
  explicit ExecutionLease(std::vector<array> roots)
      : roots_(std::move(roots)) {}

  ExecutionLease(const ExecutionLease &) = delete;
  ExecutionLease &operator=(const ExecutionLease &) = delete;

  ~ExecutionLease() {
    if (!released_) {
      std::fprintf(stderr,
                   "lease: roots destroyed without a completion observation\n");
    }
  }

  std::vector<array> &roots() { return roots_; }

  void release_after_completion() {
    roots_.clear();
    released_ = true;
  }

private:
  std::vector<array> roots_;
  bool released_ = false;
};

class Checker {
public:
  void check(bool condition, const std::string &message) {
    ++checks_;
    if (!condition) {
      ++failures_;
      std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    }
  }

  int failures() const { return failures_; }
  int checks() const { return checks_; }

private:
  int checks_ = 0;
  int failures_ = 0;
};

std::string status_name(array::Status status) {
  switch (status) {
  case array::unscheduled:
    return "unscheduled";
  case array::evaluated:
    return "evaluated";
  case array::available:
    return "available";
  }
  return "unknown";
}

int run_fast_synch_child() {
  array matrix = mlx::core::ones({64, 64}, mlx::core::float32);
  array product = mlx::core::matmul(matrix, matrix);
  mlx::core::async_eval({product});
  mlx::core::synchronize();
  if (!product.is_available()) {
    return 2;
  }
  const float value = product.data<float>()[0];
  return std::fabs(value - 64.0F) <= 1e-3F ? 0 : 3;
}

int run_fast_synch_probe() {
#if defined(__APPLE__)
  char executable[4096];
  std::uint32_t size = sizeof(executable);
  if (_NSGetExecutablePath(executable, &size) != 0) {
    std::printf(
        "fast_synch_child=NOT_RUN reason=executable_path_unavailable\n");
    return 1;
  }
  const pid_t child = fork();
  if (child == 0) {
    setenv("MLX_METAL_FAST_SYNCH", "1", 1);
    execl(executable, executable, "--fast-synch-child",
          static_cast<char *>(nullptr));
    _exit(127);
  }
  if (child < 0) {
    std::printf("fast_synch_child=NOT_RUN reason=fork_failed\n");
    return 1;
  }
  int status = 0;
  if (waitpid(child, &status, 0) < 0) {
    std::printf("fast_synch_child=NOT_RUN reason=waitpid_failed\n");
    return 1;
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    std::printf("fast_synch_child=PASS env=MLX_METAL_FAST_SYNCH=1\n");
    return 0;
  }
  std::printf("fast_synch_child=FAIL wait_status=%d\n", status);
  return 1;
#else
  std::printf("fast_synch_child=NOT_RUN reason=not_apple\n");
  return 1;
#endif
}

struct TimingReport {
  Summary enqueue;
  Summary synchronize;
  Summary readback;
  std::vector<double> enqueue_samples;
  std::vector<double> synchronize_samples;
  std::vector<double> readback_samples;
};

TimingReport measure_completion(Checker &checker) {
  constexpr int kSize = 1024;
  constexpr int kWarmup = 3;
  constexpr int kSamples = 10;
  TimingReport report;
  array matrix = mlx::core::ones({kSize, kSize}, mlx::core::float32);

  for (int sample = 0; sample < kWarmup + kSamples; ++sample) {
    array logits = mlx::core::matmul(matrix, matrix);
    array keys = mlx::core::matmul(matrix, matrix);
    array values = mlx::core::add(keys, matrix);
    ExecutionLease lease({logits, keys, values});

    const array &root = lease.roots()[0];
    std::printf("observe: has_primitive=%d is_available=%d status=%s\n",
                static_cast<int>(root.has_primitive()),
                static_cast<int>(root.is_available()),
                status_name(root.status()).c_str());

    const double enqueue_start = now_us();
    mlx::core::async_eval(lease.roots());
    const double enqueue_end = now_us();
    std::printf("observe: after_enqueue is_available=%d status=%s\n",
                static_cast<int>(root.is_available()),
                status_name(root.status()).c_str());
    // Deliberately incorrect red adapter: treats enqueue acceptance as
    // completion. This must fail before synchronize() is implemented in the
    // adapter path.
    checker.check(root.is_available(),
                  "completion observed immediately after async_eval enqueue");

    const double sync_start = now_us();
    mlx::core::synchronize();
    const double sync_end = now_us();

    bool available = true;
    for (const array &item : lease.roots()) {
      available = available && item.is_available();
    }
    checker.check(available, "root available after synchronize()");

    const double read_start = now_us();
    const float logits_value = lease.roots()[0].data<float>()[0];
    const float keys_value = lease.roots()[1].data<float>()[0];
    const float values_value = lease.roots()[2].data<float>()[0];
    const double read_end = now_us();

    checker.check(std::fabs(logits_value - static_cast<float>(kSize)) <= 1e-3F,
                  "logits readback after completion");
    checker.check(std::fabs(keys_value - static_cast<float>(kSize)) <= 1e-3F,
                  "K readback after completion");
    checker.check(std::fabs(values_value - static_cast<float>(kSize + 1)) <=
                      1e-3F,
                  "V readback after completion");

    lease.release_after_completion();

    if (sample >= kWarmup) {
      report.enqueue_samples.push_back(enqueue_end - enqueue_start);
      report.synchronize_samples.push_back(sync_end - sync_start);
      report.readback_samples.push_back(read_end - read_start);
    }
  }

  report.enqueue = summarize(report.enqueue_samples);
  report.synchronize = summarize(report.synchronize_samples);
  report.readback = summarize(report.readback_samples);
  return report;
}

void check_dependent_read(Checker &checker) {
  array matrix = mlx::core::ones({128, 128}, mlx::core::float32);
  array product = mlx::core::matmul(matrix, matrix);
  mlx::core::async_eval({product});
  mlx::core::synchronize();
  checker.check(product.is_available(), "dependent-read root available");
  array dependent = mlx::core::add(product, product);
  mlx::core::eval(dependent);
  const float value = dependent.data<float>()[0];
  checker.check(std::fabs(value - 256.0F) <= 1e-3F,
                "dependent read after synchronize() is correct");
}

void check_array_wait(Checker &checker) {
  array matrix = mlx::core::ones({256, 256}, mlx::core::float32);
  array product = mlx::core::matmul(matrix, matrix);
  mlx::core::async_eval({product});
  std::printf("observe: array_wait before is_available=%d status=%s\n",
              static_cast<int>(product.is_available()),
              status_name(product.status()).c_str());
  product.wait();
  checker.check(product.is_available(),
                "array::wait() reports per-root availability");
  const float value = product.data<float>()[0];
  checker.check(std::fabs(value - 256.0F) <= 1e-3F,
                "array::wait() readback after wait is correct");
  std::printf("observe: array_wait after is_available=%d status=%s\n",
              static_cast<int>(product.is_available()),
              status_name(product.status()).c_str());
}

void check_cross_stream(Checker &checker) {
  using mlx::core::Device;
  using mlx::core::Stream;
  const Device gpu(Device::gpu, 0);
  const Stream stream_a = mlx::core::new_stream(gpu);
  const Stream stream_b = mlx::core::new_stream(gpu);
  array matrix = mlx::core::ones({128, 128}, mlx::core::float32);
  array product = mlx::core::matmul(matrix, matrix, stream_a);
  mlx::core::async_eval({product});
  mlx::core::synchronize(stream_a);
  array dependent = mlx::core::add(product, matrix, stream_b);
  mlx::core::eval(dependent);
  mlx::core::synchronize(stream_b);
  checker.check(std::fabs(dependent.data<float>()[0] - 129.0F) <= 1e-3F,
                "two streams with explicit synchronize(Stream) are coherent");
}

struct MemoryReport {
  std::uint64_t active_before = 0;
  std::uint64_t peak = 0;
  std::uint64_t cache_before = 0;
  std::uint64_t active_resident = 0;
  std::uint64_t cache_resident = 0;
  std::uint64_t active_released = 0;
  std::uint64_t cache_released = 0;
  std::uint64_t active_cleared = 0;
  std::uint64_t cache_cleared = 0;
  Footprint footprint_before;
  Footprint footprint_resident;
  Footprint footprint_released;
  Footprint footprint_cleared;
};

MemoryReport measure_memory(Checker &checker) {
  constexpr int kArrays = 4;
  constexpr int kElements = 4 * 1024 * 1024; // 16 MiB each, 64 MiB total.
  MemoryReport report;

  {
    array warmup = mlx::core::ones({1024, 1024}, mlx::core::float32);
    mlx::core::eval(warmup);
  }
  mlx::core::synchronize();
  mlx::core::clear_cache();

  report.active_before = mlx::core::get_active_memory();
  report.cache_before = mlx::core::get_cache_memory();
  report.footprint_before = process_footprint();
  mlx::core::reset_peak_memory();

  {
    std::vector<array> roots;
    roots.reserve(kArrays);
    for (int i = 0; i < kArrays; ++i) {
      roots.push_back(mlx::core::ones({kElements}, mlx::core::float32));
    }
    mlx::core::eval(roots);
    mlx::core::synchronize();
    report.active_resident = mlx::core::get_active_memory();
    report.peak = mlx::core::get_peak_memory();
    report.cache_resident = mlx::core::get_cache_memory();
    report.footprint_resident = process_footprint();
    checker.check(report.active_resident >= 60ULL * 1024 * 1024,
                  "active allocator memory includes the ~64 MiB resident set");
    checker.check(report.peak >= report.active_resident,
                  "peak allocator memory covers the active set");
    roots.clear();
    mlx::core::synchronize();
  }

  report.active_released = mlx::core::get_active_memory();
  report.cache_released = mlx::core::get_cache_memory();
  report.footprint_released = process_footprint();
  mlx::core::clear_cache();
  report.active_cleared = mlx::core::get_active_memory();
  report.cache_cleared = mlx::core::get_cache_memory();
  report.footprint_cleared = process_footprint();

  std::printf("memory: active_resident=%llu peak=%llu cache_resident=%llu\n",
              static_cast<unsigned long long>(report.active_resident),
              static_cast<unsigned long long>(report.peak),
              static_cast<unsigned long long>(report.cache_resident));
  std::printf("memory: active_released=%llu cache_released=%llu\n",
              static_cast<unsigned long long>(report.active_released),
              static_cast<unsigned long long>(report.cache_released));
  std::printf("memory: active_cleared=%llu cache_cleared=%llu\n",
              static_cast<unsigned long long>(report.active_cleared),
              static_cast<unsigned long long>(report.cache_cleared));
  std::printf(
      "footprint: before=%llu resident=%llu released=%llu "
      "cleared=%llu\n",
      static_cast<unsigned long long>(report.footprint_before.phys_footprint),
      static_cast<unsigned long long>(report.footprint_resident.phys_footprint),
      static_cast<unsigned long long>(report.footprint_released.phys_footprint),
      static_cast<unsigned long long>(report.footprint_cleared.phys_footprint));
  return report;
}

void write_json(const std::string &path, const TimingReport &timing,
                const MemoryReport &memory, int fast_synch_status) {
  std::ofstream out(path);
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return;
  }
  out.precision(12);
  out << "{\n";
  out << "  \"work_package\": \"M0.02\",\n";
  out << "  \"completion\": {\n";
  out << "    \"async_eval\": \"enqueue only (returns before computation)\",\n";
  out << "    \"synchronize\": \"whole-stream host completion\",\n";
  out << "    \"array_wait\": \"per-root availability\",\n";
  out << "    \"adapter\": \"synchronize() unless a finer signal is "
         "proven\",\n";
  out << "    \"fast_synch_child_status\": " << fast_synch_status << "\n";
  out << "  },\n";
  out << "  \"timing_us\": {\n";
  out << "    \"warmup\": 3,\n";
  out << "    \"samples\": 10,\n";
  out << "    \"enqueue\": {\"min\": " << timing.enqueue.min_us
      << ", \"median\": " << timing.enqueue.median_us
      << ", \"max\": " << timing.enqueue.max_us << "},\n";
  out << "    \"synchronize\": {\"min\": " << timing.synchronize.min_us
      << ", \"median\": " << timing.synchronize.median_us
      << ", \"max\": " << timing.synchronize.max_us << "},\n";
  out << "    \"readback\": {\"min\": " << timing.readback.min_us
      << ", \"median\": " << timing.readback.median_us
      << ", \"max\": " << timing.readback.max_us << "}\n";
  out << "  },\n";
  out << "  \"memory_bytes\": {\n";
  out << "    \"active_before\": " << memory.active_before << ",\n";
  out << "    \"cache_before\": " << memory.cache_before << ",\n";
  out << "    \"active_resident\": " << memory.active_resident << ",\n";
  out << "    \"peak\": " << memory.peak << ",\n";
  out << "    \"cache_resident\": " << memory.cache_resident << ",\n";
  out << "    \"active_released\": " << memory.active_released << ",\n";
  out << "    \"cache_released\": " << memory.cache_released << ",\n";
  out << "    \"active_cleared\": " << memory.active_cleared << ",\n";
  out << "    \"cache_cleared\": " << memory.cache_cleared << ",\n";
  out << "    \"footprint_before\": " << memory.footprint_before.phys_footprint
      << ",\n";
  out << "    \"footprint_resident\": "
      << memory.footprint_resident.phys_footprint << ",\n";
  out << "    \"footprint_released\": "
      << memory.footprint_released.phys_footprint << ",\n";
  out << "    \"footprint_cleared\": "
      << memory.footprint_cleared.phys_footprint << "\n";
  out << "  },\n";
  out << "  \"caveat\": \"MLX counters are allocator statistics, not OS RSS. "
         "Apple unified memory means CPU and GPU share one physical pool.\"\n";
  out << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::strcmp(argv[1], "--fast-synch-child") == 0) {
    return run_fast_synch_child();
  }

  std::string json_path;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      json_path = argv[i + 1];
    }
  }

  using mlx::core::Device;
  const Device gpu(Device::DeviceType::gpu, 0);
  if (!mlx::core::is_available(gpu)) {
    std::fprintf(stderr, "FAIL: MLX GPU device is unavailable\n");
    return 1;
  }
  mlx::core::set_default_device(gpu);

  Checker checker;
  const TimingReport timing = measure_completion(checker);
  check_dependent_read(checker);
  check_array_wait(checker);
  check_cross_stream(checker);
  const int fast_synch_status = run_fast_synch_probe();
  const MemoryReport memory = measure_memory(checker);

  std::printf("timing_us enqueue min=%.3f median=%.3f max=%.3f\n",
              timing.enqueue.min_us, timing.enqueue.median_us,
              timing.enqueue.max_us);
  std::printf("timing_us synchronize min=%.3f median=%.3f max=%.3f\n",
              timing.synchronize.min_us, timing.synchronize.median_us,
              timing.synchronize.max_us);
  std::printf("timing_us readback min=%.3f median=%.3f max=%.3f\n",
              timing.readback.min_us, timing.readback.median_us,
              timing.readback.max_us);
  std::printf("completion: %d checks, %d failures\n", checker.checks(),
              checker.failures());

  if (!json_path.empty()) {
    write_json(json_path, timing, memory, fast_synch_status);
  }

  mlx::core::clear_cache();
  return checker.failures() == 0 ? 0 : 1;
}

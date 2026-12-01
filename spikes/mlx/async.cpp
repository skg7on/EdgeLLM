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

// M0.02 async/completion probe.
//
// Measures enqueue, synchronize and readback separately with warmup excluded,
// and optionally records a Metal GPU trace. MTL_CAPTURE_ENABLED=1 must be set
// before the process starts or start_capture fails; that case returns 77 so
// CTest can skip instead of passing.

#include <mlx/mlx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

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

Summary summarize(const std::vector<double> &samples) {
  Summary summary;
  if (samples.empty()) {
    return summary;
  }
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  summary.min_us = sorted.front();
  summary.max_us = sorted.back();
  const std::size_t middle = sorted.size() / 2;
  summary.median_us = sorted.size() % 2 == 0
                          ? 0.5 * (sorted[middle - 1] + sorted[middle])
                          : sorted[middle];
  return summary;
}

struct Timing {
  std::vector<double> enqueue;
  std::vector<double> synchronize;
  std::vector<double> readback;
};

Timing measure() {
  using mlx::core::array;
  constexpr int kSize = 1024;
  constexpr int kWarmup = 3;
  constexpr int kSamples = 10;
  Timing timing;
  array matrix = mlx::core::ones({kSize, kSize}, mlx::core::float32);
  for (int sample = 0; sample < kWarmup + kSamples; ++sample) {
    array logits = mlx::core::matmul(matrix, matrix);
    array keys = mlx::core::matmul(matrix, matrix);
    array values = mlx::core::add(keys, matrix);

    const double enqueue_start = now_us();
    mlx::core::async_eval({logits, keys, values});
    const double enqueue_end = now_us();

    const double sync_start = now_us();
    mlx::core::synchronize();
    const double sync_end = now_us();

    const double read_start = now_us();
    const float value = logits.data<float>()[0];
    const double read_end = now_us();
    if (std::fabs(value - static_cast<float>(kSize)) > 1e-3F) {
      std::fprintf(stderr, "warmup/sample %d produced %g\n", sample, value);
    }

    if (sample >= kWarmup) {
      timing.enqueue.push_back(enqueue_end - enqueue_start);
      timing.synchronize.push_back(sync_end - sync_start);
      timing.readback.push_back(read_end - read_start);
    }
  }
  return timing;
}

std::string normalize_trace_path(const std::string &path) {
  std::filesystem::path trace = std::filesystem::absolute(path);
  if (trace.extension() != ".gputrace") {
    trace += ".gputrace";
  }
  return trace.string();
}

int capture_trace(const std::string &raw_path) {
  const std::string path = normalize_trace_path(raw_path);
  std::error_code error;
  std::filesystem::remove_all(path, error);
  try {
    mlx::core::metal::start_capture(path);
  } catch (const std::exception &failure) {
    std::printf("trace_status=NOT_RUN\n");
    std::printf("trace_reason=%s\n", failure.what());
    return 77;
  }

  mlx::core::array matrix = mlx::core::ones({512, 512}, mlx::core::float32);
  mlx::core::array product = mlx::core::matmul(matrix, matrix);
  mlx::core::array keys = mlx::core::matmul(matrix, matrix);
  mlx::core::array values = mlx::core::add(keys, matrix);
  mlx::core::async_eval({product, keys, values});
  mlx::core::synchronize();
  mlx::core::metal::stop_capture();

  if (!std::filesystem::exists(path)) {
    std::printf("trace_status=FAIL\n");
    std::printf("trace_reason=no trace directory at %s\n", path.c_str());
    return 1;
  }
  std::uintmax_t bytes = 0;
  std::uintmax_t files = 0;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (entry.is_regular_file()) {
      bytes += entry.file_size();
      ++files;
    }
  }
  std::printf("trace_status=PASS\n");
  std::printf("trace_path=%s\n", path.c_str());
  std::printf("trace_bytes=%ju\n", bytes);
  std::printf("trace_files=%ju\n", files);
  return 0;
}

void write_timing(const std::string &path, const Timing &timing) {
  std::ofstream out(path);
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return;
  }
  const Summary enqueue = summarize(timing.enqueue);
  const Summary synchronize = summarize(timing.synchronize);
  const Summary readback = summarize(timing.readback);
  out.precision(12);
  out << "{\n";
  out << "  \"work_package\": \"M0.02\",\n";
  out << "  \"units\": \"microseconds\",\n";
  out << "  \"warmup\": 3,\n";
  out << "  \"samples\": 10,\n";
  out << "  \"device_path\": \"gpu (default stream index 0)\",\n";
  out << "  \"enqueue\": {\"min\": " << enqueue.min_us
      << ", \"median\": " << enqueue.median_us
      << ", \"max\": " << enqueue.max_us << "},\n";
  out << "  \"synchronize\": {\"min\": " << synchronize.min_us
      << ", \"median\": " << synchronize.median_us
      << ", \"max\": " << synchronize.max_us << "},\n";
  out << "  \"readback\": {\"min\": " << readback.min_us
      << ", \"median\": " << readback.median_us
      << ", \"max\": " << readback.max_us << "},\n";
  out << "  \"raw\": {\n";
  out << "    \"enqueue\": [";
  for (std::size_t i = 0; i < timing.enqueue.size(); ++i) {
    out << (i == 0 ? "" : ", ") << timing.enqueue[i];
  }
  out << "],\n";
  out << "    \"synchronize\": [";
  for (std::size_t i = 0; i < timing.synchronize.size(); ++i) {
    out << (i == 0 ? "" : ", ") << timing.synchronize[i];
  }
  out << "],\n";
  out << "    \"readback\": [";
  for (std::size_t i = 0; i < timing.readback.size(); ++i) {
    out << (i == 0 ? "" : ", ") << timing.readback[i];
  }
  out << "]\n";
  out << "  },\n";
  out << "  \"note\": \"async_eval is enqueue only; synchronize is "
         "whole-stream host completion; array::wait is per-root availability. "
         "First-call kernel compilation is excluded by three warmup "
         "iterations.\"\n";
  out << "}\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string json_path;
  std::string trace_path;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      json_path = argv[i + 1];
    } else if (std::strcmp(argv[i], "--trace") == 0) {
      trace_path = argv[i + 1];
    }
  }

  using mlx::core::Device;
  const Device gpu(Device::DeviceType::gpu, 0);
  if (!mlx::core::is_available(gpu)) {
    std::fprintf(stderr, "error: the MLX GPU device is unavailable\n");
    return 1;
  }
  mlx::core::set_default_device(gpu);

  const Timing timing = measure();
  const Summary enqueue = summarize(timing.enqueue);
  const Summary synchronize = summarize(timing.synchronize);
  const Summary readback = summarize(timing.readback);
  std::printf("probe=mlx-m0.02-async\n");
  std::printf("timing_us enqueue min=%.3f median=%.3f max=%.3f\n",
              enqueue.min_us, enqueue.median_us, enqueue.max_us);
  std::printf("timing_us synchronize min=%.3f median=%.3f max=%.3f\n",
              synchronize.min_us, synchronize.median_us, synchronize.max_us);
  std::printf("timing_us readback min=%.3f median=%.3f max=%.3f\n",
              readback.min_us, readback.median_us, readback.max_us);

  if (!json_path.empty()) {
    write_timing(json_path, timing);
  }

  if (!trace_path.empty()) {
    return capture_trace(trace_path);
  }
  return 0;
}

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

// M0.05 native probe entry point.

#include "arena.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace {

using edgellm::spike::paged_kv::ProbeOptions;

bool take_value(int &index, int argc, char **argv, std::string &value) {
  if (index + 1 >= argc) {
    std::fprintf(stderr, "missing value after %s\n", argv[index]);
    return false;
  }
  value = argv[++index];
  return true;
}

int usage() {
  std::fprintf(stderr,
               "usage: edgellm-paged-kv-probe --route metal-control|A|B "
               "--case direct|lifetime|scale --kernel-dir DIR [--out DIR] "
               "[--trace ABSOLUTE.gputrace] [--capacity N] [--repetitions N] "
               "[--warmup N] [--disable-write] [--inject-write-failure] "
               "[--missing-fence] [--traffic-control gather|clone|host]\n");
  return 2;
}

} // namespace

int main(int argc, char **argv) {
  for (int index = 1; index < argc; ++index) {
    if (std::string(argv[index]) == "--internal-const-probe") {
      return edgellm::spike::paged_kv::run_const_probe_child();
    }
  }
  ProbeOptions options;
  options.self_path = argv[0];
  bool have_route = false;
  bool have_case = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    std::string value;
    if (argument == "--route") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.route = value;
      have_route = true;
    } else if (argument == "--case") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.case_name = value;
      have_case = true;
    } else if (argument == "--kernel-dir") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.kernel_dir = value;
    } else if (argument == "--out") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.out_dir = value;
    } else if (argument == "--trace") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.trace_path = value;
    } else if (argument == "--capacity") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.capacity = static_cast<std::uint32_t>(std::stoul(value));
    } else if (argument == "--repetitions") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.repetitions = std::stoi(value);
    } else if (argument == "--warmup") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.warmup = std::stoi(value);
    } else if (argument == "--traffic-control") {
      if (!take_value(index, argc, argv, value)) {
        return usage();
      }
      options.traffic_control = value;
    } else if (argument == "--disable-write") {
      options.disable_write = true;
    } else if (argument == "--inject-write-failure") {
      options.inject_write_failure = true;
    } else if (argument == "--missing-fence") {
      options.missing_fence = true;
    } else if (argument == "--help" || argument == "-h") {
      return usage();
    } else {
      std::fprintf(stderr, "unknown argument %s\n", argument.c_str());
      return usage();
    }
  }
  if (!have_route || !have_case || options.kernel_dir.empty()) {
    return usage();
  }
  if (options.case_name != "direct" && options.case_name != "lifetime" &&
      options.case_name != "scale") {
    std::fprintf(stderr, "unknown case %s\n", options.case_name.c_str());
    return usage();
  }
  try {
    edgellm::spike::paged_kv::ProbeResult result;
    if (options.route == "metal-control") {
      result = edgellm::spike::paged_kv::run_metal_control(options);
    } else if (options.route == "A") {
      result = edgellm::spike::paged_kv::run_mlx_extension(options);
    } else if (options.route == "B") {
      result = edgellm::spike::paged_kv::run_metal_bridge(options);
    } else {
      std::fprintf(stderr, "unknown route %s\n", options.route.c_str());
      return usage();
    }
    return result.exit_code;
  } catch (const std::exception &failure) {
    std::fprintf(stderr, "probe failed: %s\n", failure.what());
    return 3;
  }
}

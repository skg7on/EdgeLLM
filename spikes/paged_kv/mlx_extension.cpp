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

// M0.05 route A preflight: the pinned MLX custom-kernel extension.
//
// The pinned fast::metal_kernel generates const inputs and allocates its
// outputs from MLX's allocator. There is no documented parameter for a caller
// owned output buffer or a persistent arena pointer. The input-constness
// probe runs in a child process because the pinned JIT path terminates the
// process instead of throwing when the generated shader is rejected.

#include <mlx/mlx.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "arena.hpp"

namespace edgellm::spike::paged_kv {
namespace {

void add_row(ProbeResult &result, std::string id, std::string status,
             std::string detail) {
  result.rows.push_back(
      CheckRow{std::move(id), std::move(status), std::move(detail)});
}

std::string child_outcome(const std::string &self_path) {
  if (self_path.empty()) {
    return "self path unavailable";
  }
  int fds[2] = {-1, -1};
  if (pipe(fds) != 0) {
    return "pipe failed";
  }
  const pid_t child = fork();
  if (child == 0) {
    close(fds[0]);
    dup2(fds[1], 2);
    close(fds[1]);
    execl(self_path.c_str(), self_path.c_str(), "--internal-const-probe",
          static_cast<char *>(nullptr));
    _exit(127);
  }
  close(fds[1]);
  if (child < 0) {
    close(fds[0]);
    return "fork failed";
  }
  std::string message;
  char buffer[512];
  ssize_t count = 0;
  while ((count = read(fds[0], buffer, sizeof(buffer))) > 0) {
    message.append(buffer, static_cast<std::size_t>(count));
  }
  close(fds[0]);
  int status = 0;
  if (waitpid(child, &status, 0) < 0) {
    return "waitpid failed";
  }
  std::string outcome;
  if (WIFSIGNALED(status)) {
    outcome = "terminated by signal " + std::to_string(WTERMSIG(status));
  } else if (WIFEXITED(status)) {
    outcome = "exited with code " + std::to_string(WEXITSTATUS(status));
  } else {
    outcome = "unknown child state";
  }
  if (!message.empty()) {
    outcome += ": " + message;
  }
  return outcome;
}

bool run_output_control(std::vector<float> &observed, std::string &error) {
  using mlx::core::array;
  try {
    array input = array({1.0F, 2.0F, 3.0F}, {3}, mlx::core::float32);
    const std::string source = R"(
      uint v = thread_position_in_grid.x;
      out[v] = 2.0f * x[v] + 1.0f;
    )";
    auto kernel = mlx::core::fast::metal_kernel("edgellm_m0_05_output_control",
                                                {"x"}, {"out"}, source);
    auto outputs = kernel({input}, {mlx::core::Shape{3}}, {mlx::core::float32},
                          {3, 1, 1}, {1, 1, 1}, {}, std::nullopt, false, {});
    if (outputs.empty()) {
      error = "kernel returned no outputs";
      return false;
    }
    mlx::core::eval(outputs[0]);
    const float *values = outputs[0].data<float>();
    observed.assign(values, values + 3);
    return true;
  } catch (const std::exception &failure) {
    error = failure.what();
    return false;
  }
}

} // namespace

int run_const_probe_child() {
  using mlx::core::array;
  try {
    array input = array({1.0F, 2.0F, 3.0F}, {3}, mlx::core::float32);
    const std::string source = R"(
      uint v = thread_position_in_grid.x;
      x[v] = 0.0f;
      out[v] = x[v];
    )";
    auto kernel = mlx::core::fast::metal_kernel("edgellm_m0_05_const_probe",
                                                {"x"}, {"out"}, source);
    auto outputs = kernel({input}, {mlx::core::Shape{3}}, {mlx::core::float32},
                          {3, 1, 1}, {1, 1, 1}, {}, std::nullopt, false, {});
    mlx::core::eval(outputs[0]);
    return 0;
  } catch (const std::exception &failure) {
    std::fprintf(stderr, "%s\n", failure.what());
    return 42;
  } catch (...) {
    return 43;
  }
}

ProbeResult run_mlx_extension(const ProbeOptions &options) {
  ProbeResult result;
  result.route = "A";
  result.case_name = options.case_name;

  const std::string outcome = child_outcome(options.self_path);
  if (!options.out_dir.empty()) {
    write_text_file(
        (std::filesystem::path(options.out_dir) / "route-a-child.txt").string(),
        "input-constness probe: " + outcome + "\n");
  }

  std::vector<float> observed;
  std::string control_error;
  const bool control = run_output_control(observed, control_error);
  const bool control_ok = control && observed.size() == 3 &&
                          observed[0] == 3.0F && observed[1] == 5.0F &&
                          observed[2] == 7.0F;
  add_row(result, "api-and-ownership", "FAIL",
          "fast::metal_kernel links and runs (" +
              std::string(control_ok ? "control {3,5,7}" : "control failed") +
              "), but the generated shader treats inputs as const (writing an "
              "input " +
              outcome +
              ") and every output is allocated by MLX. There is no documented "
              "parameter for a caller-owned output or persistent arena, so "
              "bounded private writes with retained ownership cannot be "
              "implemented through route A.");
  add_row(result, "direct-parity", "NOT_RUN",
          "no route-A adapter can address the arena");
  add_row(result, "write-isolation", "NOT_RUN",
          "no route-A adapter can perform a private slot write");
  add_row(result, "fence-and-reuse", "NOT_RUN",
          "no persistent route-A storage exists to lease");
  add_row(result, "bounded-traffic", "NOT_RUN",
          "no route-A append transaction exists");
  add_row(result, "trace-attribution", "NOT_RUN",
          "no route-A device transaction exists");
  result.status = "NOT_QUALIFIED";
  result.reason =
      "route A preflight failed: const inputs and MLX-owned outputs";
  result.exit_code = 0;
  write_probe_result(options, result);
  return result;
}

} // namespace edgellm::spike::paged_kv

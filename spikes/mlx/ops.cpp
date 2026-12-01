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

// M0.02 operator probe: runs the shared operator matrix, exercises the custom
// Metal primitive and writes artifacts/M0/mlx_api_matrix.json when asked.
//
// This is a feasibility spike, not runtime code.

#include "ops_cases.hpp"
#include "reference.hpp"

#include <mlx/mlx.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  std::string json_path;
  std::string revision;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      json_path = argv[i + 1];
    } else if (std::strcmp(argv[i], "--revision") == 0) {
      revision = argv[i + 1];
    }
  }
  if (revision.empty()) {
    const char *env = std::getenv("EDGELLM_REVISION");
    if (env != nullptr) {
      revision = env;
    }
  }

  using mlx::core::Device;
  const Device gpu(Device::DeviceType::gpu, 0);
  if (!mlx::core::is_available(gpu)) {
    std::fprintf(stderr, "error: the MLX GPU device is unavailable\n");
    return 1;
  }

  edgellm::spike::CaseReport report;
  report.set_revision(revision);
  edgellm::spike::run_operator_cases(report);
  std::vector<float> custom;
  for (const edgellm::spike::CaseRow &row : report.rows()) {
    if (row.op == "custom_metal_kernel" && row.status == "PASS") {
      custom = row.observed;
      break;
    }
  }

  // A healthy run advertises more than 60 rows. Requiring most of them keeps
  // a missing metallib or broken backend from passing as "everything was
  // unsupported".
  constexpr int kRequiredPass = 55;
  int pass = 0;
  int fail = 0;
  int other = 0;
  for (const edgellm::spike::CaseRow &row : report.rows()) {
    if (row.status == "PASS") {
      ++pass;
    } else if (row.status == "FAIL") {
      ++fail;
      std::fprintf(stderr, "FAIL: %s / %s / %s\n", row.op.c_str(),
                   row.case_name.c_str(), row.dtype.c_str());
    } else {
      ++other;
      if (row.status == "N/A" && !row.error.empty()) {
        std::fprintf(stderr, "REJECTED: %s / %s / %s: %s\n", row.op.c_str(),
                     row.case_name.c_str(), row.dtype.c_str(),
                     row.error.c_str());
      }
    }
  }

  std::printf("probe=mlx-m0.02\n");
  std::printf("device=gpu\n");
  std::printf("numeric_rows=%zu\n", report.rows().size());
  std::printf("numeric_pass=%d\n", pass);
  std::printf("numeric_fail=%d\n", fail);
  std::printf("numeric_not_run_or_na=%d\n", other);
  std::printf("numeric_required_pass=%d\n", pass >= kRequiredPass ? 1 : 0);
  std::printf("custom_kernel_ok=%d\n", custom.size() == 3 ? 1 : 0);
  std::printf("custom_kernel_result=[");
  for (std::size_t i = 0; i < custom.size(); ++i) {
    std::printf("%s%.6g", i == 0 ? "" : ", ", custom[i]);
  }
  std::printf("]\n");

  const std::string json = report.to_json();
  if (!json_path.empty()) {
    std::ofstream out(json_path);
    if (!out) {
      std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
      return 2;
    }
    out << json;
  } else {
    std::fputs(json.c_str(), stdout);
  }

  return (fail == 0 && pass >= kRequiredPass) ? 0 : 1;
}

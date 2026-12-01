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

// T-M0-02.golden: native MLX operator coverage against independent scalar
// references, plus an execution-lease analogue that keeps logits and K/V as
// separate roots until a real completion observation.
//
// This is a spike analogue of the M2 lease, not the frozen backend ABI.

#include "ops_cases.hpp"
#include "reference.hpp"

#include <mlx/mlx.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using edgellm::spike::CaseReport;
using edgellm::spike::CaseRow;

class Checker {
public:
  void check(bool condition, const std::string &message) {
    ++checks_;
    if (!condition) {
      ++failures_;
      std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    }
  }

  int finish() const {
    if (failures_ == 0) {
      std::printf("golden: %d checks passed\n", checks_);
      return 0;
    }
    std::fprintf(stderr, "golden: %d/%d checks failed\n", failures_, checks_);
    return 1;
  }

private:
  int checks_ = 0;
  int failures_ = 0;
};

const CaseRow *find_row(const CaseReport &report, const std::string &op,
                        const std::string &case_name,
                        const std::string &dtype) {
  for (const CaseRow &row : report.rows()) {
    if (row.op == op && row.case_name == case_name && row.dtype == dtype) {
      return &row;
    }
  }
  return nullptr;
}

std::string format_values(const std::vector<float> &values) {
  std::string text = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      text += ", ";
    }
    text += std::to_string(values[i]);
  }
  text += "]";
  return text;
}

// RAII lease analogue: owns the result roots and keeps them alive until a
// completion observation has been recorded.
class ExecutionLease {
public:
  explicit ExecutionLease(std::vector<mlx::core::array> roots)
      : roots_(std::move(roots)) {}

  ExecutionLease(const ExecutionLease &) = delete;
  ExecutionLease &operator=(const ExecutionLease &) = delete;

  ~ExecutionLease() {
    if (!released_) {
      std::fprintf(stderr,
                   "lease: destructor released roots without an explicit "
                   "completion observation\n");
    }
  }

  std::vector<mlx::core::array> &roots() { return roots_; }

  void release_after_completion() {
    for (const mlx::core::array &root : roots_) {
      if (!root.is_available()) {
        std::fprintf(stderr, "lease: root is not available at release\n");
      }
    }
    roots_.clear();
    released_ = true;
  }

private:
  std::vector<mlx::core::array> roots_;
  bool released_ = false;
};

void check_required_values(Checker &checker, const CaseReport &report) {
  const CaseRow *ones =
      find_row(report, "quantized_matmul", "ones, B=1,Q=1", "float32");
  checker.check(ones != nullptr, "packed affine matmul ones row exists");
  if (ones != nullptr) {
    checker.check(ones->observed.size() == 1 &&
                      std::fabs(ones->observed[0] - 240.0F) <= 1e-5F,
                  "packed affine matmul ones expected 240, observed " +
                      format_values(ones->observed));
  }

  const CaseRow *half =
      find_row(report, "quantized_matmul", "first-half, B=1,Q=1", "float32");
  checker.check(half != nullptr, "packed affine matmul first-half row exists");
  if (half != nullptr) {
    checker.check(half->observed.size() == 1 &&
                      std::fabs(half->observed[0] - 120.0F) <= 1e-5F,
                  "packed affine matmul first-half expected 120, observed " +
                      format_values(half->observed));
  }

  const CaseRow *gqa = find_row(report, "gqa_sdpa_causal_offset",
                                "B=2,Q=2,explicit mask", "float32");
  checker.check(gqa != nullptr, "GQA offset SDPA B=2,Q=2 row exists");
  if (gqa != nullptr) {
    const std::vector<float> want = {3.0F, 14.0F / 3.0F, 3.0F, 14.0F / 3.0F,
                                     6.0F, 28.0F / 3.0F, 6.0F, 28.0F / 3.0F};
    bool matches = gqa->observed.size() == want.size();
    if (matches) {
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (std::fabs(gqa->observed[i] - want[i]) > 1e-5F) {
          matches = false;
          break;
        }
      }
    }
    checker.check(matches, "GQA offset SDPA expected [3, 14/3, ...] got " +
                               format_values(gqa->observed));
  }

  const CaseRow *gqa_q1 = find_row(report, "gqa_sdpa_causal_offset",
                                   "B=2,Q=1,explicit mask", "float32");
  checker.check(gqa_q1 != nullptr, "GQA offset SDPA B=2,Q=1 row exists");
  if (gqa_q1 != nullptr) {
    const std::vector<float> want = {14.0F / 3.0F, 14.0F / 3.0F, 28.0F / 3.0F,
                                     28.0F / 3.0F};
    bool matches = gqa_q1->observed.size() == want.size();
    if (matches) {
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (std::fabs(gqa_q1->observed[i] - want[i]) > 1e-5F) {
          matches = false;
          break;
        }
      }
    }
    checker.check(matches, "GQA offset SDPA Q=1 expected 14/3 and 28/3 got " +
                               format_values(gqa_q1->observed));
  }
}

void check_lease_completion(Checker &checker) {
  using mlx::core::array;
  constexpr int n = 64;
  std::vector<float> ones(static_cast<std::size_t>(n) * n, 1.0F);
  array matrix(ones.data(), {n, n}, mlx::core::float32);

  array logits = mlx::core::matmul(matrix, matrix);
  array keys = mlx::core::matmul(matrix, matrix);
  array values = mlx::core::add(keys, matrix);
  ExecutionLease lease({logits, keys, values});

  bool pre_enqueue_loaded = false;
  for (const array &root : lease.roots()) {
    pre_enqueue_loaded = pre_enqueue_loaded || root.has_primitive();
  }
  checker.check(pre_enqueue_loaded,
                "lease roots carry a primitive before enqueue");

  mlx::core::async_eval(lease.roots());
  mlx::core::synchronize();

  bool all_available = true;
  for (const array &root : lease.roots()) {
    all_available = all_available && root.is_available();
  }
  checker.check(all_available,
                "lease roots are available only after synchronize()");

  const float logits_value = lease.roots()[0].data<float>()[0];
  const float keys_value = lease.roots()[1].data<float>()[0];
  const float values_value = lease.roots()[2].data<float>()[0];
  checker.check(std::fabs(logits_value - static_cast<float>(n)) <= 1e-3F,
                "logits root materialized to " + std::to_string(logits_value));
  checker.check(std::fabs(keys_value - static_cast<float>(n)) <= 1e-3F,
                "K root materialized to " + std::to_string(keys_value));
  checker.check(std::fabs(values_value - static_cast<float>(n + 1)) <= 1e-3F,
                "V root materialized to " + std::to_string(values_value));

  lease.release_after_completion();
  mlx::core::clear_cache();
}

} // namespace

int main() {
  using mlx::core::Device;
  const Device gpu(Device::DeviceType::gpu, 0);
  if (!mlx::core::is_available(gpu)) {
    std::fprintf(stderr, "FAIL: MLX GPU device is unavailable\n");
    return 1;
  }

  Checker checker;
  CaseReport report;
  edgellm::spike::run_operator_cases(report);

  for (const CaseRow &row : report.rows()) {
    if (row.status == "PASS") {
      checker.check(true, {});
      continue;
    }
    if (row.status == "NOT_RUN" || row.status == "N/A") {
      std::printf("skip: %s / %s (%s)\n", row.op.c_str(), row.case_name.c_str(),
                  row.status.c_str());
      continue;
    }
    checker.check(false,
                  row.op + " / " + row.case_name + " / " + row.dtype +
                      ": expected " + format_values(row.expected) +
                      " observed " + format_values(row.observed) +
                      " max_abs_error=" + std::to_string(row.max_abs_error));
  }

  check_required_values(checker, report);
  check_lease_completion(checker);
  return checker.finish();
}

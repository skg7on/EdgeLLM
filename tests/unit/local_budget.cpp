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

#include <cstdint>
#include <limits>

#include <edgellm/types.hpp>

#include "state/local_budget.hpp"
#include "test_support.hpp"

namespace {

using edgellm::LocalBudget;
using edgellm::MemoryEstimate;
using edgellm::StatusCode;

void test_reserve_within_limit() {
  LocalBudget budget(1000);
  const MemoryEstimate estimate{/*resident=*/400, /*peak_temp=*/200, 0, 0};
  CHECK(budget.reserve(estimate).has_value());
  CHECK(budget.charged_resident_bytes() == 400);
  CHECK(budget.reserved_peak_bytes() == 200);
}

void test_reserve_at_limit() {
  LocalBudget budget(600);
  const MemoryEstimate estimate{400, 200, 0, 0};
  CHECK(budget.reserve(estimate).has_value());
}

void test_reserve_over_limit() {
  LocalBudget budget(599);
  const MemoryEstimate estimate{400, 200, 0, 0};
  const auto status = budget.reserve(estimate);
  CHECK(!status.has_value());
  CHECK(status.error().code() == StatusCode::resource_exhausted);
  CHECK(budget.charged_resident_bytes() == 0);
  CHECK(budget.reserved_peak_bytes() == 0);
}

void test_confidence_margin_counts() {
  LocalBudget budget(700);
  const MemoryEstimate estimate{400, 200, 0, /*margin=*/101};
  CHECK(!budget.reserve(estimate).has_value());
}

void test_overflow_saturates_and_rejects() {
  LocalBudget budget(1000);
  const MemoryEstimate estimate{std::numeric_limits<std::uint64_t>::max(), 1, 0,
                                0};
  const auto status = budget.reserve(estimate);
  CHECK(!status.has_value());
  CHECK(status.error().code() == StatusCode::resource_exhausted);
}

void test_commit_and_release() {
  LocalBudget budget(1000);
  const MemoryEstimate estimate{400, 200, 0, 0};
  CHECK(budget.reserve(estimate).has_value());
  budget.commit(estimate);
  CHECK(budget.charged_resident_bytes() == 400);
  CHECK(budget.reserved_peak_bytes() == 0);
  budget.release(estimate);
  CHECK(budget.charged_resident_bytes() == 0);
  CHECK(budget.reserved_peak_bytes() == 0);
}

void test_release_never_underflows() {
  LocalBudget budget(1000);
  const MemoryEstimate estimate{400, 0, 0, 0};
  CHECK(budget.reserve(estimate).has_value());
  const MemoryEstimate too_much{500, 0, 0, 0};
  budget.release(too_much);
  CHECK(budget.charged_resident_bytes() == 0);
}

} // namespace

int main() {
  test_reserve_within_limit();
  test_reserve_at_limit();
  test_reserve_over_limit();
  test_confidence_margin_counts();
  test_overflow_saturates_and_rejects();
  test_commit_and_release();
  test_release_never_underflows();
  return edgellm::test::failures == 0 ? 0 : 1;
}

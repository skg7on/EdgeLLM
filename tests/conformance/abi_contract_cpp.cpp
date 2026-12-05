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

// T-M0-06.abi_cpp: the C++ Result contract distinguishes success from
// failure, carries a typed status, supports move-only values and maps every
// ABI status without exceptions.

#include <cstdio>
#include <memory>
#include <string_view>
#include <utility>

#include <edgellm/backend/abi.h>
#include <edgellm/types.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void test_value_result() {
  auto success = edgellm::ok(7);
  CHECK(success.has_value());
  CHECK(static_cast<bool>(success));
  CHECK(success.value() == 7);

  auto failure = edgellm::fail<int>(
      edgellm::Error(edgellm::StatusCode::unsupported_capability,
                     "paged state is not negotiated"));
  CHECK(!failure.has_value());
  CHECK(!static_cast<bool>(failure));
  CHECK(failure.error().code() ==
        edgellm::StatusCode::unsupported_capability);
  CHECK(failure.error().context() == "paged state is not negotiated");
}

void test_void_result() {
  edgellm::Result<void> success;
  CHECK(success.has_value());
  success.value();

  edgellm::Result<void> failure(edgellm::Error(
      edgellm::StatusCode::device_lost, "fence never observed"));
  CHECK(!failure.has_value());
  CHECK(!static_cast<bool>(failure));
  CHECK(failure.error().code() == edgellm::StatusCode::device_lost);
  CHECK(failure.error().context() == "fence never observed");
}

void test_move_only_value() {
  auto result = edgellm::ok(std::make_unique<int>(11));
  CHECK(result.has_value());
  CHECK(*result.value() == 11);

  auto moved = std::move(result);
  CHECK(moved.has_value());
  CHECK(*moved.value() == 11);
}

void test_status_mapping() {
  CHECK(edgellm::to_status_code(ELLM_STATUS_OK) ==
        edgellm::StatusCode::ok);
  CHECK(edgellm::to_status_code(ELLM_STATUS_PENDING) ==
        edgellm::StatusCode::pending);
  CHECK(edgellm::to_status_code(ELLM_STATUS_TIMEOUT) ==
        edgellm::StatusCode::timeout);
  CHECK(edgellm::to_status_code(ELLM_STATUS_BACKPRESSURE) ==
        edgellm::StatusCode::backpressure);
  CHECK(edgellm::to_status_code(ELLM_STATUS_DEVICE_LOST) ==
        edgellm::StatusCode::device_lost);
  CHECK(edgellm::to_status_code(-999) ==
        edgellm::StatusCode::internal_invariant);

  CHECK(edgellm::to_abi_status(edgellm::StatusCode::ok) == ELLM_STATUS_OK);
  CHECK(edgellm::to_abi_status(edgellm::StatusCode::backpressure) ==
        ELLM_STATUS_BACKPRESSURE);
  CHECK(edgellm::to_abi_status(edgellm::StatusCode::abi_mismatch) ==
        ELLM_STATUS_ABI_MISMATCH);
}

void test_error_default() {
  edgellm::Error error;
  CHECK(error.ok());
  CHECK(error.code() == edgellm::StatusCode::ok);
  CHECK(error.context().empty());
}

} // namespace

int main() {
  test_value_result();
  test_void_result();
  test_move_only_value();
  test_status_mapping();
  test_error_default();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

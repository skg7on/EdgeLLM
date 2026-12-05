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

// T-M1-01.types: TokenId is a fixed-width signed ID and Error owns the
// dynamically built field/tensor context it reports.

#include <cstdint>
#include <type_traits>
#include <utility>

#include "test_support.hpp"
#include <edgellm/types.hpp>

static_assert(std::is_same_v<edgellm::TokenId, std::int32_t>);
static_assert(sizeof(edgellm::TokenId) == 4);

namespace {

edgellm::Error make_dynamic_error() {
  std::string field = "config.";
  field += "num_attention_heads";
  return edgellm::Error(edgellm::StatusCode::invalid_argument, field);
}

void test_owned_context_survives_temporary() {
  const edgellm::Error error = make_dynamic_error();
  CHECK(error.code() == edgellm::StatusCode::invalid_argument);
  CHECK(error.context() == "config.num_attention_heads");
}

void test_copy_and_move_keep_context() {
  edgellm::Error original = make_dynamic_error();
  edgellm::Error copy = original;
  CHECK(copy.context() == "config.num_attention_heads");
  edgellm::Error moved = std::move(copy);
  CHECK(moved.context() == "config.num_attention_heads");
}

void test_literal_context_still_works() {
  const edgellm::Error error(edgellm::StatusCode::unsupported_capability,
                             "sliding attention");
  CHECK(error.context() == "sliding attention");
  CHECK(!error.ok());
}

} // namespace

int main() {
  test_owned_context_survives_temporary();
  test_copy_and_move_keep_context();
  test_literal_context_still_works();
  return edgellm::test::failures == 0 ? 0 : 1;
}

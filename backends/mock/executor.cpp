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

#include "mock/executor.hpp"

#include "model/checked_arith.hpp"

namespace edgellm::mock {
namespace {

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

} // namespace

Result<std::uint64_t> cost_ns(const Costs &costs, Shape shape) {
  if (shape.query == 0) {
    return fail<std::uint64_t>(invalid("executor: zero query"));
  }
  if (shape.batch == 0) {
    return fail<std::uint64_t>(invalid("executor: zero batch"));
  }
  auto context = detail::checked_add(shape.prior_kv, shape.query,
                                     "executor: prompt context");
  if (!context) {
    return fail<std::uint64_t>(context.error());
  }
  if (context.value() > kMaxContext) {
    return fail<std::uint64_t>(invalid("executor: context overflow"));
  }
  auto query_term = detail::checked_mul(costs.per_query_ns, shape.query,
                                        "executor: query cost");
  if (!query_term) {
    return fail<std::uint64_t>(query_term.error());
  }
  auto context_term = detail::checked_mul(costs.per_context_ns, shape.prior_kv,
                                          "executor: context cost");
  if (!context_term) {
    return fail<std::uint64_t>(context_term.error());
  }
  auto item_term = detail::checked_mul(costs.per_item_ns, shape.batch,
                                       "executor: item cost");
  if (!item_term) {
    return fail<std::uint64_t>(item_term.error());
  }
  auto total = detail::checked_add(costs.base_ns, query_term.value(),
                                   "executor: base plus query");
  if (!total) {
    return fail<std::uint64_t>(total.error());
  }
  total = detail::checked_add(total.value(), context_term.value(),
                              "executor: plus context");
  if (!total) {
    return fail<std::uint64_t>(total.error());
  }
  total = detail::checked_add(total.value(), item_term.value(),
                              "executor: plus item");
  if (!total) {
    return fail<std::uint64_t>(total.error());
  }
  return total;
}

Result<void> require_executable_shape(Shape shape) {
  if (shape.batch != kExecutableBatch) {
    return fail<void>(Error(StatusCode::unsupported_capability,
                            "executor: only batch 1 is executable"));
  }
  auto cost = cost_ns(Costs{}, Shape{shape.query, shape.prior_kv, 1});
  if (!cost) {
    // A zero query or an over-context shape is a capability problem here, not
    // a cost arithmetic failure.
    if (shape.query != 0 && shape.query <= kMaxContext &&
        shape.prior_kv <= kMaxContext &&
        shape.prior_kv + shape.query <= kMaxContext) {
      return fail<void>(Error(StatusCode::unsupported_capability,
                              "executor: shape not executable"));
    }
    return fail<void>(Error(StatusCode::unsupported_capability,
                            "executor: shape not executable"));
  }
  return ok();
}

TokenId greedy_next(TokenId last_input) noexcept {
  if (last_input < 0) {
    return 0;
  }
  return static_cast<TokenId>((static_cast<std::uint64_t>(last_input) + 1) %
                              kVocabSize);
}

std::vector<TokenId> greedy_tokens(std::span<const TokenId> prompt,
                                   std::size_t count) {
  std::vector<TokenId> tokens;
  if (prompt.empty()) {
    return tokens;
  }
  tokens.reserve(count);
  TokenId last = prompt.back();
  for (std::size_t index = 0; index < count; ++index) {
    last = greedy_next(last);
    tokens.push_back(last);
  }
  return tokens;
}

} // namespace edgellm::mock

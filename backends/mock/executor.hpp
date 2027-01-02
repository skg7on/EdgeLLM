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

// Deterministic mock token and latency functions. The token function preserves
// the mock's greedy `(last_input + 1) % 260` rule; the latency is an explicit
// function of query length, prior KV context and batch size with checked
// arithmetic, so replay never depends on measured hardware time.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <edgellm/types.hpp>

namespace edgellm::mock {

inline constexpr std::uint32_t kVocabSize = 260;
inline constexpr std::uint32_t kMaxContext = 64;
// The dense mock executes exactly batch 1; larger batches are a capability
// error, never a silent per-item split.
inline constexpr std::uint64_t kExecutableBatch = 1;

struct Costs {
  std::uint64_t base_ns = 0;
  std::uint64_t per_query_ns = 0;
  std::uint64_t per_context_ns = 0;
  std::uint64_t per_item_ns = 0;
};

struct Shape {
  std::uint64_t query = 0;
  std::uint64_t prior_kv = 0;
  std::uint64_t batch = 0;
};

// Computes base + per_query*query + per_context*prior_kv + per_item*batch in
// integer nanoseconds. Rejects a zero query or batch, a context overflow
// (prior_kv + query > kMaxContext) and any overflowing product or sum.
[[nodiscard]] Result<std::uint64_t> cost_ns(const Costs &costs, Shape shape);

// Rejects any shape the dense mock cannot execute (batch must be one, query
// positive and the context within the mock's position ceiling).
[[nodiscard]] Result<void> require_executable_shape(Shape shape);

// The mock's greedy rule: the deterministic maximum is at
// `(last_input_id + 1) % kVocabSize`. A negative input never indexes the table
// and is rejected by the caller at admission; this helper maps it to zero
// without an out-of-range modulo.
[[nodiscard]] TokenId greedy_next(TokenId last_input) noexcept;

// Generates `count` tokens after `prompt` with the greedy rule. Chunked prefill
// ends on the same last input token as a single full prefill, so the token
// stream is identical across chunking and replay.
[[nodiscard]] std::vector<TokenId>
greedy_tokens(std::span<const TokenId> prompt, std::size_t count);

} // namespace edgellm::mock

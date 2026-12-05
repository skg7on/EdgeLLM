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

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <edgellm/types.hpp>

#include "tensor.hpp"

namespace edgellm::cpuref {

// y = W x with W row-major [rows][cols]. Requires x.size() == w.cols and
// w.data.size() == w.rows * w.cols; returns an empty vector otherwise.
[[nodiscard]] std::vector<float> linear(std::span<const float> x,
                                        const DenseMatrix &w);

// RMSNorm over the whole span: y[c] = x[c] * inv * weight[c] with
// inv = 1 / sqrt(mean(x^2) + eps). Requires x.size() == weight.size();
// returns an empty vector otherwise.
[[nodiscard]] std::vector<float>
rms_norm(std::span<const float> x, std::span<const float> weight, float eps);

// Rotary position embedding over adjacent (even, odd) pairs. `x.size()` is the
// head dimension; the output length equals the input length. A trailing unpaired
// element (odd head dimension) is left zero.
[[nodiscard]] std::vector<float> rope(std::span<const float> x,
                                      std::uint32_t position, double theta);

// Numerically stable softmax. An empty input yields an empty output.
[[nodiscard]] std::vector<float> softmax(std::span<const float> scores);

// SiLU / swish: v>=0 ? v/(1+exp(-v)) : v*exp(v)/(1+exp(v)), computed and
// returned in double so callers can round the product once (matching
// export_fixture.py's `rnd(silu(gate) * up)`).
[[nodiscard]] double silu(double x);

// Causal grouped-query attention. `q` is [q_len][heads][head_dim]; the caches
// are [kv_heads][cache_len][head_dim] with cache_len == prior_kv + q_len. Query
// rows t >= valid_rows are padding and are written as zeros. Fails with
// invalid_argument when the head ratio or any buffer size is inconsistent.
[[nodiscard]] Result<std::vector<float>>
gqa_attention(std::span<const float> q, std::span<const float> k_cache,
              std::span<const float> v_cache, std::uint32_t heads,
              std::uint32_t kv_heads, std::uint32_t head_dim,
              std::uint32_t prior_kv, std::uint32_t valid_rows);

} // namespace edgellm::cpuref

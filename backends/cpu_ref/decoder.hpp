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
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <edgellm/types.hpp>

#include "model/spec.hpp"
#include "tensor.hpp"

namespace edgellm::cpuref {

// Dequantized weights for the tiny decoder, keyed by parameter name. `matrices`
// holds the dequantized projection and embedding matrices; `vectors` holds the
// dense norm weights (and, harmlessly, the affine scales/biases).
struct TinyWeights {
  std::unordered_map<std::string, DenseMatrix> matrices;
  std::unordered_map<std::string, std::vector<float>> vectors;
};

// Accumulated KV cache, flat [layers][kv_heads][cache_len][head_dim]:
// index ((layer * kv_heads + kv_head) * cache_len + position) * head_dim + dim.
struct RefPast {
  std::uint32_t layers = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t cache_len = 0;
  std::vector<float> k;
  std::vector<float> v;
};

// Result of one prefill/decode step. `k`/`v` carry only this batch's new keys
// and values, flat [layers][kv_heads][q_len][head_dim], so the caller can append
// them to a RefPast. `slices` holds the diagnostic stage slices matching
// export_fixture.py; `logits` is the full final-position vocabulary.
struct RefStep {
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> logits;
  std::map<std::string, std::vector<float>> slices;
};

// The ordered diagnostic stage names: the 16 required top-level stages, then
// 13 per-layer stages for each layer.
[[nodiscard]] std::vector<std::string> stage_keys(const ModelSpec &spec);

// Runs the tiny decoder forward pass for `token_ids` at absolute `positions`
// over `past`, mirroring tools/oracle/export_fixture.py Session.forward. Every
// intermediate is double, each output element is rounded once to float.
//
// Precondition: token_ids.size() == positions.size() and both are non-empty;
// otherwise returns invalid_argument. Missing or mis-shaped weights also return
// invalid_argument naming the tensor.
[[nodiscard]] Result<RefStep>
reference_forward(const ModelSpec &spec, const TinyWeights &weights,
                  const RefPast &past, std::span<const TokenId> token_ids,
                  std::span<const std::uint32_t> positions);

// Fresh empty past for a spec (cache_len == 0).
[[nodiscard]] RefPast fresh_past(const ModelSpec &spec);

// Appends one step's new K/V (flat [layers][kv_heads][q_len][head_dim]) to the
// past, growing the cache to cache_len + q_len.
[[nodiscard]] RefPast extend_past(const RefPast &past, const RefStep &step,
                                  std::uint32_t q_len);

} // namespace edgellm::cpuref

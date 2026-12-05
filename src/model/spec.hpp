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
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <edgellm/types.hpp>

#include "model/limits.hpp"

namespace edgellm {

enum class Architecture { tiny_gqa, qwen2, qwen3 };
enum class DType { float32, float16, bfloat16, uint32 };
enum class TensorRole {
  packed_affine_weight,
  affine_scale,
  affine_bias,
  norm_weight,
  attention_bias
};
enum class QuantMode { affine };
enum class PackOrder { low_nibble_first };

struct QuantizationSpec {
  QuantMode mode = QuantMode::affine;
  std::uint32_t bits = 0;
  std::uint32_t group_size = 0;
  PackOrder pack_order = PackOrder::low_nibble_first;
  DType word_dtype = DType::uint32;
  DType scales_dtype = DType::float16;
  DType biases_dtype = DType::float16;
};

struct SpecialTokenIds {
  std::optional<TokenId> bos;
  std::optional<TokenId> eos;
  std::optional<TokenId> pad;
  std::optional<TokenId> unk;
  std::optional<TokenId> config_bos;
  std::optional<TokenId> config_eos;
};

struct TensorRequirement {
  std::string name;
  TensorRole role = TensorRole::norm_weight;
  std::optional<DType> dtype;
  std::vector<std::uint64_t> shape;
  std::vector<std::uint64_t> logical_shape;
  bool quantized = false;
};

struct ModelSpec {
  Architecture architecture = Architecture::tiny_gqa;
  std::uint32_t vocab_size = 0;
  std::uint32_t hidden_size = 0;
  std::uint32_t num_hidden_layers = 0;
  std::uint32_t num_attention_heads = 0;
  std::uint32_t num_key_value_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t max_position_embeddings = 0;
  double rms_norm_eps = 0.0;
  double rope_theta = 0.0;
  bool tie_word_embeddings = false;
  bool qk_norm = false;
  bool attention_bias = false;
  std::optional<DType> configured_dtype;
  QuantizationSpec quantization;
  SpecialTokenIds special_tokens;
  std::vector<TensorRequirement> required_tensors;
  std::string config_digest;
  std::string quantization_digest;
};

// Parses the locked `edgellm.model-manifest/1` document, not a bare config
// object: it reads `schema`, `config`, `quantization`, and the `tokenizer`
// special token IDs. It derives `required_tensors` from the projection shapes
// and records the canonical `config` and `quantization` digests in the result.
Result<ModelSpec> parse_model_spec(std::string_view manifest_json,
                                   const Limits &limits);

} // namespace edgellm

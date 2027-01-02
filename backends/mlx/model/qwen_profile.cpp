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

#include "qwen_profile.hpp"

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>

#include "model/checked_arith.hpp"

namespace edgellm::mlx_backend {
namespace {

Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

Error internal(std::string context) {
  return Error(StatusCode::internal_invariant, std::move(context));
}

Error unsupported(std::string context) {
  return Error(StatusCode::unsupported_capability, std::move(context));
}

mlx::core::Dtype backend_dtype(DType dtype) {
  switch (dtype) {
  case DType::float16:
    return mlx::core::float16;
  case DType::bfloat16:
    return mlx::core::bfloat16;
  case DType::float32:
    return mlx::core::float32;
  case DType::uint32:
    return mlx::core::uint32;
  }
  return mlx::core::float32;
}

std::uint32_t model_abi_dtype(const ModelSpec &spec) noexcept {
  switch (spec.quantization.scales_dtype) {
  case DType::float16:
    return ELLM_DTYPE_F16;
  case DType::bfloat16:
    return ELLM_DTYPE_BF16;
  case DType::float32:
  case DType::uint32:
  default:
    return ELLM_DTYPE_F32;
  }
}

std::uint64_t dtype_element_bytes(DType dtype) {
  switch (dtype) {
  case DType::float16:
  case DType::bfloat16:
    return 2;
  case DType::float32:
    return 4;
  case DType::uint32:
    return 4;
  }
  return 0;
}

Result<void> check_array(const mlx::core::array &array, mlx::core::Dtype dtype,
                         std::initializer_list<int> shape,
                         const std::string &label) {
  if (array.dtype() != dtype) {
    return fail<void>(
        internal("model: " + label + ": unexpected tensor dtype"));
  }
  const mlx::core::Shape &actual = array.shape();
  if (actual.size() != shape.size()) {
    return fail<void>(internal("model: " + label + ": unexpected tensor rank"));
  }
  std::size_t index = 0;
  for (const int dimension : shape) {
    if (actual[index] != dimension) {
      return fail<void>(
          internal("model: " + label + ": unexpected tensor shape"));
    }
    ++index;
  }
  return ok();
}

} // namespace

bool qualified_tiny_recipe(const ModelSpec &spec) noexcept {
  return spec.architecture == Architecture::tiny_gqa &&
         spec.quantization.mode == QuantMode::affine &&
         spec.quantization.bits == 4 && spec.quantization.group_size == 32 &&
         spec.quantization.scales_dtype == DType::float32 &&
         spec.quantization.biases_dtype == DType::float32 &&
         spec.vocab_size == 260 && spec.max_position_embeddings == 64 &&
         spec.num_hidden_layers == 2 && spec.num_key_value_heads == 2 &&
         spec.num_attention_heads == 4 && spec.head_dim == 8 &&
         spec.hidden_size == 32 && spec.intermediate_size == 64 &&
         spec.qk_norm && spec.tie_word_embeddings;
}

bool qualified_qwen_recipe(const ModelSpec &spec) noexcept {
  const bool qwen2 = spec.architecture == Architecture::qwen2;
  const bool qwen3 = spec.architecture == Architecture::qwen3;
  if (!qwen2 && !qwen3) {
    return false;
  }
  const DType expected_scales = qwen2 ? DType::float16 : DType::bfloat16;
  if (spec.quantization.mode != QuantMode::affine ||
      spec.quantization.bits != 4 || spec.quantization.group_size != 64 ||
      spec.quantization.pack_order != PackOrder::low_nibble_first ||
      spec.quantization.word_dtype != DType::uint32 ||
      spec.quantization.scales_dtype != expected_scales ||
      spec.quantization.biases_dtype != expected_scales ||
      spec.vocab_size != 151936 || spec.head_dim != 128 ||
      !spec.tie_word_embeddings ||
      spec.max_position_embeddings < kQwenServingContext) {
    return false;
  }
  if (qwen2) {
    return spec.hidden_size == 1536 && spec.num_hidden_layers == 28 &&
           spec.num_attention_heads == 12 && spec.num_key_value_heads == 2 &&
           spec.intermediate_size == 8960 && spec.attention_bias &&
           !spec.qk_norm;
  }
  return spec.hidden_size == 2560 && spec.num_hidden_layers == 36 &&
         spec.num_attention_heads == 32 && spec.num_key_value_heads == 8 &&
         spec.intermediate_size == 9728 && !spec.attention_bias && spec.qk_norm;
}

std::uint32_t physical_kv_element_bytes(const ModelSpec &spec) noexcept {
  switch (spec.quantization.scales_dtype) {
  case DType::float16:
  case DType::bfloat16:
    return 2;
  case DType::float32:
    return 4;
  case DType::uint32:
    return 0;
  }
  return 0;
}

Result<void> validate_recipe_profile(const LocalRecipe &recipe) {
  if (recipe.tiny) {
    return fail<void>(unsupported("generation: verified Qwen recipe required"));
  }
  const ModelSpec &spec = recipe.spec;
  DType expected_scales = DType::float16;
  if (spec.architecture == Architecture::qwen2) {
    if (spec.vocab_size != 151936 || spec.hidden_size != 1536 ||
        spec.num_hidden_layers != 28 || spec.num_attention_heads != 12 ||
        spec.num_key_value_heads != 2 || spec.head_dim != 128 ||
        spec.intermediate_size != 8960 || !spec.attention_bias ||
        spec.qk_norm || !spec.tie_word_embeddings ||
        spec.max_position_embeddings < kQwenServingContext) {
      return fail<void>(
          unsupported("model: unsupported Qwen2.5 execution profile"));
    }
    expected_scales = DType::float16;
  } else if (spec.architecture == Architecture::qwen3) {
    if (spec.vocab_size != 151936 || spec.hidden_size != 2560 ||
        spec.num_hidden_layers != 36 || spec.num_attention_heads != 32 ||
        spec.num_key_value_heads != 8 || spec.head_dim != 128 ||
        spec.intermediate_size != 9728 || spec.attention_bias ||
        !spec.qk_norm || !spec.tie_word_embeddings ||
        spec.max_position_embeddings < kQwenServingContext) {
      return fail<void>(
          unsupported("model: unsupported Qwen3 execution profile"));
    }
    expected_scales = DType::bfloat16;
  } else {
    return fail<void>(unsupported("model: unsupported architecture"));
  }
  if (spec.quantization.mode != QuantMode::affine ||
      spec.quantization.bits != 4 || spec.quantization.group_size != 64 ||
      spec.quantization.pack_order != PackOrder::low_nibble_first ||
      spec.quantization.word_dtype != DType::uint32 ||
      spec.quantization.scales_dtype != expected_scales ||
      spec.quantization.biases_dtype != expected_scales) {
    return fail<void>(
        unsupported("model: unsupported Qwen quantization profile"));
  }
  return ok();
}

Result<void> validate_request(const LocalRecipe &recipe,
                              std::span<const TokenId> prompt,
                              std::uint32_t max_new_tokens,
                              std::uint32_t prefill_chunk_size) {
  if (auto profile = validate_recipe_profile(recipe); !profile) {
    return profile;
  }
  const ModelSpec &spec = recipe.spec;
  for (const TokenId token : prompt) {
    if (token < 0 || static_cast<std::uint64_t>(token) >= spec.vocab_size) {
      return fail<void>(invalid("generation: token id out of vocabulary"));
    }
  }
  if (prompt.empty()) {
    return fail<void>(invalid("generation: prompt must not be empty"));
  }
  if (prompt.size() > kQwenServingContext) {
    return fail<void>(
        invalid("generation: prompt exceeds the qualification context limit"));
  }
  if (max_new_tokens > 0 && static_cast<std::uint64_t>(max_new_tokens) - 1 >
                                kQwenServingContext - prompt.size()) {
    return fail<void>(invalid(
        "generation: prompt plus output exceeds the qualification context "
        "limit"));
  }
  // Only full prefill and the advertised chunk envelopes are supported. The
  // short-chunk schedules below this envelope exhibit an MLX SDPA precision
  // cliff; reject them explicitly instead of silently using full prefill.
  if (prefill_chunk_size != 0 && prefill_chunk_size < prompt.size()) {
    const std::size_t chunk = prefill_chunk_size;
    const std::size_t chunks = (prompt.size() + chunk - 1) / chunk;
    const std::size_t last =
        prompt.size() % chunk == 0 ? chunk : prompt.size() % chunk;
    const bool small_prompt = prompt.size() <= 8 && chunks <= 4;
    const bool advertised = chunks <= 4 && chunk >= 32 && last >= 32;
    if (!small_prompt && !advertised) {
      return fail<void>(
          unsupported("generation: unsupported prefill chunk schedule"));
    }
  }
  return ok();
}

Result<void> validate_bound_model(const MlxModel &model,
                                  const MlxWeights &weights) {
  const ModelSpec &spec = model.spec;
  const mlx::core::Dtype weight_dtype =
      backend_dtype(spec.quantization.scales_dtype);
  const int hidden = static_cast<int>(spec.hidden_size);
  const int attention_width =
      static_cast<int>(spec.num_attention_heads * spec.head_dim);
  const int kv_width =
      static_cast<int>(spec.num_key_value_heads * spec.head_dim);
  const int packed_hidden =
      static_cast<int>(spec.hidden_size * spec.quantization.bits / 32);
  const int packed_attention =
      static_cast<int>(attention_width * spec.quantization.bits / 32);
  const int packed_intermediate =
      static_cast<int>(spec.intermediate_size * spec.quantization.bits / 32);
  const int hidden_groups =
      static_cast<int>(spec.hidden_size / spec.quantization.group_size);
  const int attention_groups =
      static_cast<int>(attention_width / spec.quantization.group_size);
  const int intermediate_groups =
      static_cast<int>(spec.intermediate_size / spec.quantization.group_size);

  if (auto status = check_array(model.embedding, weight_dtype,
                                {static_cast<int>(spec.vocab_size), hidden},
                                "model.embed_tokens");
      !status) {
    return status;
  }
  if (auto status = check_array(model.final_norm_w, weight_dtype, {hidden},
                                "model.norm.weight");
      !status) {
    return status;
  }
  const mlx::core::array *embedding = weights.find("model.embed_tokens.weight");
  const mlx::core::array *lm_head = weights.find("lm_head.weight");
  if (embedding == nullptr || lm_head == nullptr || lm_head != embedding) {
    return fail<void>(
        internal("model: tied lm_head.weight does not resolve to embedding"));
  }
  if (!model.lm_head_weight.has_value() || !model.lm_head_scales.has_value() ||
      !model.lm_head_biases.has_value()) {
    return fail<void>(
        internal("model: tied packed embedding projection is missing"));
  }
  if (auto status = check_array(
          *model.lm_head_weight, mlx::core::uint32,
          {static_cast<int>(spec.vocab_size), packed_hidden}, "lm_head.weight");
      !status) {
    return status;
  }
  if (auto status = check_array(
          *model.lm_head_scales, weight_dtype,
          {static_cast<int>(spec.vocab_size), hidden_groups}, "lm_head.scales");
      !status) {
    return status;
  }
  if (auto status = check_array(
          *model.lm_head_biases, weight_dtype,
          {static_cast<int>(spec.vocab_size), hidden_groups}, "lm_head.biases");
      !status) {
    return status;
  }
  if (model.layers.size() != spec.num_hidden_layers) {
    return fail<void>(internal("model: unexpected layer count"));
  }
  for (std::size_t layer_index = 0; layer_index < model.layers.size();
       ++layer_index) {
    const std::string prefix = "layers." + std::to_string(layer_index) + ".";
    const MlxModel::Layer &layer = model.layers[layer_index];
    auto check_linear = [&](const std::string &name,
                            const mlx_backend::QuantizedLinear &linear,
                            int rows, int packed_cols, int groups) -> Status {
      if (auto status =
              check_array(linear.weight, mlx::core::uint32, {rows, packed_cols},
                          prefix + name + ".weight");
          !status) {
        return status;
      }
      if (auto status = check_array(linear.scales, weight_dtype, {rows, groups},
                                    prefix + name + ".scales");
          !status) {
        return status;
      }
      return check_array(linear.biases, weight_dtype, {rows, groups},
                         prefix + name + ".biases");
    };
    if (auto status = check_array(layer.attn_norm_w, weight_dtype, {hidden},
                                  prefix + "attn_norm");
        !status) {
      return status;
    }
    if (auto status = check_array(layer.ffn_norm_w, weight_dtype, {hidden},
                                  prefix + "ffn_norm");
        !status) {
      return status;
    }
    if (spec.qk_norm) {
      if (!layer.q_norm_w.has_value() || !layer.k_norm_w.has_value()) {
        return fail<void>(internal("model: Q/K norms are required"));
      }
      if (auto status =
              check_array(*layer.q_norm_w, weight_dtype,
                          {static_cast<int>(spec.head_dim)}, prefix + "q_norm");
          !status) {
        return status;
      }
      if (auto status =
              check_array(*layer.k_norm_w, weight_dtype,
                          {static_cast<int>(spec.head_dim)}, prefix + "k_norm");
          !status) {
        return status;
      }
    } else if (layer.q_norm_w.has_value() || layer.k_norm_w.has_value()) {
      return fail<void>(internal("model: unexpected Q/K norms"));
    }
    if (spec.attention_bias) {
      if (!layer.q_bias.has_value() || !layer.k_bias.has_value() ||
          !layer.v_bias.has_value()) {
        return fail<void>(internal("model: Q/K/V biases are required"));
      }
      if (auto status = check_array(*layer.q_bias, weight_dtype,
                                    {attention_width}, prefix + "q_bias");
          !status) {
        return status;
      }
      if (auto status = check_array(*layer.k_bias, weight_dtype, {kv_width},
                                    prefix + "k_bias");
          !status) {
        return status;
      }
      if (auto status = check_array(*layer.v_bias, weight_dtype, {kv_width},
                                    prefix + "v_bias");
          !status) {
        return status;
      }
    } else if (layer.q_bias.has_value() || layer.k_bias.has_value() ||
               layer.v_bias.has_value()) {
      return fail<void>(internal("model: unexpected Q/K/V biases"));
    }
    if (auto status = check_linear("q_proj", layer.q_proj, attention_width,
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("k_proj", layer.k_proj, kv_width,
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("v_proj", layer.v_proj, kv_width,
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("o_proj", layer.o_proj, hidden,
                                   packed_attention, attention_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("gate_proj", layer.gate_proj,
                                   static_cast<int>(spec.intermediate_size),
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("up_proj", layer.up_proj,
                                   static_cast<int>(spec.intermediate_size),
                                   packed_hidden, hidden_groups);
        !status) {
      return status;
    }
    if (auto status = check_linear("down_proj", layer.down_proj, hidden,
                                   packed_intermediate, intermediate_groups);
        !status) {
      return status;
    }
  }
  return ok();
}

Result<std::uint64_t> embedding_bytes(const ModelSpec &spec) {
  const std::uint64_t element_bytes =
      dtype_element_bytes(spec.quantization.scales_dtype);
  if (element_bytes == 0) {
    return fail<std::uint64_t>(
        unsupported("model: unsupported embedding element type"));
  }
  auto elements = ::edgellm::detail::checked_mul(
      static_cast<std::uint64_t>(spec.vocab_size),
      static_cast<std::uint64_t>(spec.hidden_size), "model embedding table");
  if (!elements) {
    return fail<std::uint64_t>(elements.error());
  }
  auto bytes = ::edgellm::detail::checked_mul(elements.value(), element_bytes,
                                              "model embedding table");
  if (!bytes) {
    return fail<std::uint64_t>(bytes.error());
  }
  return ok(bytes.value());
}

Result<ellm_profile_row> model_row_for_spec(const ModelSpec &spec) {
  ellm_model_caps caps{};
  caps.header.abi_version = ELLM_ABI_VERSION;
  caps.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  caps.state_mode = ELLM_STATE_MODE_DENSE;
  caps.layout_id = ELLM_LAYOUT_DENSE;
  caps.max_batch = 1;
  caps.page_span = 0;
  caps.dtype = model_abi_dtype(spec);
  if (spec.architecture == Architecture::tiny_gqa) {
    const std::uint32_t context =
        std::min<std::uint32_t>(spec.max_position_embeddings, 16384);
    caps.max_context = context;
    caps.max_query = context;
    caps.feature_flags = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT;
    if (qualified_tiny_recipe(spec)) {
      caps.feature_flags |= ELLM_FEATURE_TRANSACTION;
    }
  } else if (spec.architecture == Architecture::qwen2 ||
             spec.architecture == Architecture::qwen3) {
    const std::uint32_t context = std::min<std::uint32_t>(
        spec.max_position_embeddings, kQwenServingContext);
    caps.max_context = context;
    caps.max_query = context;
    caps.feature_flags = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT;
    if (qualified_qwen_recipe(spec)) {
      caps.feature_flags |= ELLM_FEATURE_TRANSACTION;
    }
  } else {
    return fail<ellm_profile_row>(
        unsupported("model: unsupported architecture profile"));
  }
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  row.caps = caps;
  row.exact_batch = 1;
  row.exact_query = 0;
  row.vocab_size = spec.vocab_size;
  row.reserved = 0;
  return ok(row);
}

} // namespace edgellm::mlx_backend

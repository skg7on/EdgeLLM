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

#include <edgellm/backend/abi.h>
#include <edgellm/types.hpp>

#include "model/decoder.hpp"
#include "model/local_recipe.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"

namespace edgellm::mlx_backend {

// The validated 2,048-position serving context for the locked Qwen recipes.
inline constexpr std::uint32_t kQwenServingContext = 2048;

// The tiny-GQA profile both the MLX transaction path and the probe claim.
[[nodiscard]] bool qualified_tiny_recipe(const ModelSpec &spec) noexcept;

// True for the two verified Qwen serving profiles (Qwen2.5-1.5B-Instruct and
// Qwen3-4B) with the locked quantization shape.
[[nodiscard]] bool qualified_qwen_recipe(const ModelSpec &spec) noexcept;

// Physical KV element bytes for the verified recipe (FP32 tiny, FP16 Qwen2.5,
// BF16 Qwen3) or 0 for an unsupported dtype.
[[nodiscard]] std::uint32_t
physical_kv_element_bytes(const ModelSpec &spec) noexcept;

// Validates the locked Qwen2.5-1.5B-Instruct / Qwen3-4B execution profile:
// architecture shape, attention bias vs Q/K normalization, tied embedding,
// 4-bit affine group-64 packing and scale/bias dtypes.
[[nodiscard]] Result<void> validate_recipe_profile(const LocalRecipe &recipe);

// Validates the verified recipe plus one request's prompt, length cap and
// supported prefill chunk envelope.
[[nodiscard]] Result<void> validate_request(const LocalRecipe &recipe,
                                            std::span<const TokenId> prompt,
                                            std::uint32_t max_new_tokens,
                                            std::uint32_t prefill_chunk_size);

// Bound-weight checks after bind_model: every tensor's dtype/shape, tied
// embedding alias, attention biases for Qwen2 and per-head Q/K norm weights
// for Qwen3 (validated before RoPE by the forward).
[[nodiscard]] Result<void> validate_bound_model(const MlxModel &model,
                                                const MlxWeights &weights);

// Checked retained materialized embedding size: vocab x hidden x element
// bytes of the dequantized embedding dtype.
[[nodiscard]] Result<std::uint64_t> embedding_bytes(const ModelSpec &spec);

// The capability row for a loaded or quoted model. Tiny keeps its qualified
// 64-position FP32 transaction row; verified Qwen recipes claim the 2,048
// serving context and keep transaction support off until M2.06 Task 6 proves
// the physical Qwen transaction path.
[[nodiscard]] Result<ellm_profile_row>
model_row_for_spec(const ModelSpec &spec);

} // namespace edgellm::mlx_backend

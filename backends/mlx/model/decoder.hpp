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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include <mlx/mlx.h>

#include "model/spec.hpp"

namespace edgellm {
class MlxWeights;
}

namespace edgellm::mlx_backend {

// Validated affine-quantization configuration the MLX native kernels can
// lower. It has no default constructor: an AffineConfig that exists always
// satisfies bits == 4, group_size in {32, 64, 128}, and floating-point
// scales/biases (float32, float16 or bfloat16 — any dtype MLX itself can
// lower). The invariant used to live in a free `check_supported` function; it
// now lives in the type, so bind_model cannot see an unsupported recipe.
class AffineConfig {
public:
  [[nodiscard]] static Result<AffineConfig> from(const QuantizationSpec &spec);

  [[nodiscard]] std::uint32_t bits() const noexcept { return bits_; }
  [[nodiscard]] std::uint32_t group_size() const noexcept {
    return group_size_;
  }
  [[nodiscard]] DType scales_dtype() const noexcept { return scales_dtype_; }
  [[nodiscard]] DType biases_dtype() const noexcept { return biases_dtype_; }

private:
  AffineConfig(std::uint32_t bits, std::uint32_t group_size, DType scales_dtype,
               DType biases_dtype) noexcept
      : bits_(bits), group_size_(group_size), scales_dtype_(scales_dtype),
        biases_dtype_(biases_dtype) {}

  std::uint32_t bits_;
  std::uint32_t group_size_;
  DType scales_dtype_;
  DType biases_dtype_;
};

// One packed affine linear layer. `weight` is the stored packed uint32 tensor
// [out, in/8]; `scales`/`biases` are [out, groups]. The logical weight is
// [out, in]; `apply` computes x @ W^T through the native quantized matmul.
struct QuantizedLinear {
  mlx::core::array weight;
  mlx::core::array scales;
  mlx::core::array biases;
  AffineConfig quant; // validated 4-bit affine recipe
  mlx::core::array apply(const mlx::core::array &x) const;
};

// Dequantizes a packed affine tensor to float32 (used only for the embedding).
mlx::core::array dequantize_weight(const mlx::core::array &weight,
                                   const mlx::core::array &scales,
                                   const mlx::core::array &biases,
                                   const AffineConfig &quant);

// A resolved model: the spec plus a dequantized embedding and per-layer tensors.
// The embedding is dequantized once; every projection stays packed.
struct MlxModel {
  ModelSpec spec;
  mlx::core::array embedding; // dequantized float [vocab, hidden]
  bool rope_traditional =
      false; // true for tiny_gqa (interleaved), false for qwen2/qwen3

  struct Layer {
    mlx::core::array attn_norm_w; // [hidden]
    mlx::core::array ffn_norm_w;  // [hidden]
    QuantizedLinear q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
        down_proj;
    std::optional<mlx::core::array>
        q_norm_w; // [head_dim]; nullopt when !qk_norm
    std::optional<mlx::core::array>
        k_norm_w; // [head_dim]; nullopt when !qk_norm
    std::optional<mlx::core::array>
        q_bias; // [q_width]; nullopt when !attention_bias
    std::optional<mlx::core::array> k_bias; // [kv_width]
    std::optional<mlx::core::array> v_bias; // [kv_width]
  };

  std::vector<Layer> layers;
  mlx::core::array final_norm_w; // [hidden]
  // Packed tied embedding projection for real MLX-LM parity (quantized_matmul
  // matches the reference lm_head exactly). Absent for synthetic float32
  // fixtures that compare against dequantized oracles.
  std::optional<mlx::core::array> lm_head_weight;
  std::optional<mlx::core::array> lm_head_scales;
  std::optional<mlx::core::array> lm_head_biases;
  std::uint32_t lm_head_group_size = 0;
  std::uint32_t lm_head_bits = 0;
};

// Dense per-sequence past: one K/V root per layer, [1, Hkv, prior_kv, head_dim].
struct MlxPast {
  std::uint32_t prior_kv = 0;
  std::vector<mlx::core::array> k;
  std::vector<mlx::core::array> v;
};

// One forward step's inputs (B=1). `selected_rows` are indices into this step's
// Q tokens whose logits are wanted; empty means no logits, K/V still produced.
struct StepInput {
  std::vector<TokenId> token_ids;           // Q tokens, non-empty
  std::uint32_t prior_kv = 0;               // must equal MlxPast.prior_kv
  std::vector<std::uint32_t> selected_rows; // e.g. {Q-1}; every index < Q
};

// One step's outputs: candidate cache roots per layer and optional selected
// logits. Roots are MLX arrays kept alive until completion. `forward_dense`
// returns full roots [1, Hkv, prior_kv+Q, D]; `forward_dense_incremental`
// returns only the new-token roots [1, Hkv, Q, D] for a dense commit.
struct MlxStep {
  std::vector<mlx::core::array> k_roots; // size == layers
  std::vector<mlx::core::array> v_roots;
  std::optional<mlx::core::array>
      logits; // [selected_rows.size(), vocab] when set
};

// Result of lowering one transformer layer for a single step.
struct LayerForwardResult {
  mlx::core::array out;    // [Q, hidden]
  mlx::core::array k_full; // [1, Hkv, prior_kv+Q, D]
  mlx::core::array v_full;
  mlx::core::array k_new; // [1, Hkv, Q, D] (this step's tokens, before concat)
  mlx::core::array v_new;
};

// Resolves the recipe into a MlxModel. `weights` must already be bound by
// load_weights; a missing or mis-shaped tensor returns invalid_argument.
Result<MlxModel> bind_model(const ModelSpec &spec, const MlxWeights &weights);

// Lowers one dense transformer layer (attention block + SwiGLU FFN + residuals).
LayerForwardResult layer_forward(const MlxModel &model,
                                 const MlxModel::Layer &layer,
                                 const mlx::core::array &x,
                                 const std::optional<mlx::core::array> &pk,
                                 const std::optional<mlx::core::array> &pv,
                                 std::uint32_t prior_kv);

// Lowers the dense forward pass to native MLX ops. The returned graph is lazy;
// the caller materializes the roots through MlxContext before reading.
Result<MlxStep> forward_dense(const MlxModel &model, const MlxPast &past,
                              const StepInput &input);

// Like forward_dense, but the K/V roots hold only this step's new tokens
// [1, Hkv, Q, D] rather than the full concatenated past. Intended for the
// dense-cache commit path, where the committed prefix lives in fixed-size
// buffers and the append publishes the incremental roots.
Result<MlxStep> forward_dense_incremental(const MlxModel &model,
                                          const MlxPast &past,
                                          const StepInput &input);

// Optional test-only instrumentation for parity checks. Production calls pass
// no capture and pay no extra work.
struct ForwardCapture {
  std::function<void(std::string_view boundary, std::optional<std::size_t> layer,
                     const mlx::core::array &value)>
      on_array;
};

Result<MlxStep> forward_dense_incremental_capture(const MlxModel &model,
                                                  const MlxPast &past,
                                                  const StepInput &input,
                                                  const ForwardCapture &capture);

namespace detail {
LayerForwardResult layer_forward_capture(
    const MlxModel &model, const MlxModel::Layer &layer,
    const mlx::core::array &x, const std::optional<mlx::core::array> &pk,
    const std::optional<mlx::core::array> &pv, std::uint32_t prior_kv,
    std::size_t layer_index, const ForwardCapture *capture);
} // namespace detail

// Logits for the selected rows via the tied lm_head: packed quantized_matmul
// when the model binds real affine embedding tensors, else dequantized matmul.
mlx::core::array selected_logits(const MlxModel &model,
                                 const mlx::core::array &final_hidden);
mlx::core::array selected_logits(const mlx::core::array &final_hidden,
                                 const mlx::core::array &embedding);

// Additive causal-offset mask [1, 1, Q, prior_kv+Q]: 0 where key j <= prior_kv+i,
// -inf elsewhere.
mlx::core::array causal_mask(std::uint32_t q_len, std::uint32_t prior_kv);

// Absolute-position RoPE over x [1, H, Q, head_dim], offset by prior_kv.
mlx::core::array apply_rope(const mlx::core::array &x, std::uint32_t head_dim,
                            bool traditional, double rope_theta,
                            std::uint32_t prior_kv);

// SiLU activation: x * sigmoid(x) (MLX has no direct silu op).
mlx::core::array mlx_silu(const mlx::core::array &x);

// Causal GQA scaled dot-product attention with an explicit additive mask.
mlx::core::array gqa_attention(const mlx::core::array &q,
                               const mlx::core::array &k_full,
                               const mlx::core::array &v_full,
                               const mlx::core::array &mask,
                               std::uint32_t head_dim);

} // namespace edgellm::mlx_backend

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

#include "decoder.hpp"

#include <string>

#include "weights.hpp"

namespace edgellm::mlx_backend {
namespace {

Error missing(std::string name) {
  return Error(StatusCode::invalid_argument,
               "bind_model: missing tensor " + std::move(name));
}

} // namespace

Result<void> check_supported(const ModelSpec &spec) {
  if (spec.quantization.mode != QuantMode::affine) {
    return fail(Error(StatusCode::unsupported_capability,
                      "check_supported: quantization mode is not affine"));
  }
  if (spec.quantization.bits != 4) {
    return fail(Error(StatusCode::unsupported_capability,
                      "check_supported: quantization bits must be 4"));
  }
  const std::uint32_t group = spec.quantization.group_size;
  if (group != 32 && group != 64 && group != 128) {
    return fail(Error(StatusCode::unsupported_capability,
                      "check_supported: unsupported group_size " +
                          std::to_string(group)));
  }
  const DType scales = spec.quantization.scales_dtype;
  if (scales != DType::float16 && scales != DType::float32) {
    return fail(Error(StatusCode::unsupported_capability,
                      "check_supported: unsupported scales dtype"));
  }
  const DType biases = spec.quantization.biases_dtype;
  if (biases != DType::float16 && biases != DType::float32) {
    return fail(Error(StatusCode::unsupported_capability,
                      "check_supported: unsupported biases dtype"));
  }
  return ok();
}

Result<MlxModel> bind_model(const ModelSpec &spec, const MlxWeights &weights) {
  if (auto status = check_supported(spec); !status) {
    return fail<MlxModel>(status.error());
  }
  auto tensor = [&](std::string_view name) -> Result<mlx::core::array> {
    const mlx::core::array *found = weights.find(name);
    if (found == nullptr) {
      return fail<mlx::core::array>(missing(std::string(name)));
    }
    return ok(*found);
  };

  auto packed_linear = [&](std::string_view base) -> Result<QuantizedLinear> {
    auto w = tensor(std::string(base) + ".weight");
    auto s = tensor(std::string(base) + ".scales");
    auto b = tensor(std::string(base) + ".biases");
    if (!w || !s || !b) {
      return fail<QuantizedLinear>(missing(std::string(base) + ".*"));
    }
    return ok(QuantizedLinear{
        std::move(w.value()), std::move(s.value()), std::move(b.value()),
        spec.quantization.group_size, spec.quantization.bits});
  };

  auto emb_w = tensor("model.embed_tokens.weight");
  auto emb_s = tensor("model.embed_tokens.scales");
  auto emb_b = tensor("model.embed_tokens.biases");
  if (!emb_w || !emb_s || !emb_b) {
    return fail<MlxModel>(missing("model.embed_tokens.*"));
  }
  mlx::core::array embedding =
      dequantize_weight(emb_w.value(), emb_s.value(), emb_b.value(),
                        spec.quantization.group_size, spec.quantization.bits);

  auto final_norm = tensor("model.norm.weight");
  if (!final_norm) {
    return fail<MlxModel>(missing("model.norm.weight"));
  }

  MlxModel model{spec,
                 std::move(embedding),
                 spec.architecture == Architecture::tiny_gqa,
                 {},
                 std::move(final_norm.value())};
  model.layers.reserve(spec.num_hidden_layers);
  for (std::uint32_t i = 0; i < spec.num_hidden_layers; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i);

    auto attn_norm = tensor(prefix + ".input_layernorm.weight");
    auto ffn_norm = tensor(prefix + ".post_attention_layernorm.weight");
    auto q_proj = packed_linear(prefix + ".self_attn.q_proj");
    auto k_proj = packed_linear(prefix + ".self_attn.k_proj");
    auto v_proj = packed_linear(prefix + ".self_attn.v_proj");
    auto o_proj = packed_linear(prefix + ".self_attn.o_proj");
    auto gate_proj = packed_linear(prefix + ".mlp.gate_proj");
    auto up_proj = packed_linear(prefix + ".mlp.up_proj");
    auto down_proj = packed_linear(prefix + ".mlp.down_proj");

    std::optional<mlx::core::array> q_norm;
    std::optional<mlx::core::array> k_norm;
    if (spec.qk_norm) {
      auto qn = tensor(prefix + ".self_attn.q_norm.weight");
      auto kn = tensor(prefix + ".self_attn.k_norm.weight");
      if (!qn || !kn) {
        return fail<MlxModel>(missing(prefix + ".self_attn.{q,k}_norm.weight"));
      }
      q_norm = std::move(qn.value());
      k_norm = std::move(kn.value());
    }

    if (!attn_norm || !ffn_norm || !q_proj || !k_proj || !v_proj || !o_proj ||
        !gate_proj || !up_proj || !down_proj) {
      return fail<MlxModel>(missing(prefix + ".*"));
    }

    MlxModel::Layer layer{
        std::move(attn_norm.value()), // attn_norm_w
        std::move(ffn_norm.value()),  // ffn_norm_w
        std::move(q_proj.value()),    // q_proj
        std::move(k_proj.value()),    // k_proj
        std::move(v_proj.value()),    // v_proj
        std::move(o_proj.value()),    // o_proj
        std::move(gate_proj.value()), // gate_proj
        std::move(up_proj.value()),   // up_proj
        std::move(down_proj.value()), // down_proj
        std::move(q_norm),            // q_norm_w
        std::move(k_norm)             // k_norm_w
    };
    model.layers.push_back(std::move(layer));
  }

  return ok(std::move(model));
}

LayerForwardResult layer_forward(const MlxModel &model,
                                 const MlxModel::Layer &layer,
                                 const mlx::core::array &x,
                                 const std::optional<mlx::core::array> &pk,
                                 const std::optional<mlx::core::array> &pv,
                                 std::uint32_t prior_kv) {
  const ModelSpec &spec = model.spec;
  const std::uint32_t heads = spec.num_attention_heads;
  const std::uint32_t kv_heads = spec.num_key_value_heads;
  const std::uint32_t head_dim = spec.head_dim;
  const std::uint32_t q_len = static_cast<std::uint32_t>(x.shape(0));
  const float eps = static_cast<float>(spec.rms_norm_eps);

  mlx::core::array h = mlx::core::fast::rms_norm(x, layer.attn_norm_w, eps);
  mlx::core::array q = layer.q_proj.apply(h);
  mlx::core::array k = layer.k_proj.apply(h);
  mlx::core::array v = layer.v_proj.apply(h);

  const int hq = static_cast<int>(heads);
  const int hkv = static_cast<int>(kv_heads);
  const int hd = static_cast<int>(head_dim);
  const int ql = static_cast<int>(q_len);

  q = mlx::core::reshape(q, {ql, hq, hd});
  k = mlx::core::reshape(k, {ql, hkv, hd});
  v = mlx::core::reshape(v, {ql, hkv, hd});

  if (layer.q_norm_w.has_value()) {
    q = mlx::core::fast::rms_norm(q, layer.q_norm_w, eps);
    k = mlx::core::fast::rms_norm(k, layer.k_norm_w, eps);
  }

  q = mlx::core::transpose(q, {1, 0, 2});
  k = mlx::core::transpose(k, {1, 0, 2});
  v = mlx::core::transpose(v, {1, 0, 2});
  q = mlx::core::reshape(q, {1, hq, ql, hd});
  k = mlx::core::reshape(k, {1, hkv, ql, hd});
  v = mlx::core::reshape(v, {1, hkv, ql, hd});

  q = apply_rope(q, head_dim, model.rope_traditional, spec.rope_theta,
                 prior_kv);
  k = apply_rope(k, head_dim, model.rope_traditional, spec.rope_theta,
                 prior_kv);

  mlx::core::array k_full =
      pk.has_value() ? mlx::core::concatenate({*pk, k}, 2) : k;
  mlx::core::array v_full =
      pv.has_value() ? mlx::core::concatenate({*pv, v}, 2) : v;

  mlx::core::array mask = causal_mask(q_len, prior_kv);
  mlx::core::array attn = gqa_attention(q, k_full, v_full, mask, head_dim);

  attn = mlx::core::reshape(attn, {hq, ql, hd});
  attn = mlx::core::transpose(attn, {1, 0, 2});
  attn = mlx::core::reshape(attn, {ql, hq * hd});
  mlx::core::array out = mlx::core::add(x, layer.o_proj.apply(attn));

  mlx::core::array z = mlx::core::fast::rms_norm(out, layer.ffn_norm_w, eps);
  mlx::core::array gate = layer.gate_proj.apply(z);
  mlx::core::array up = layer.up_proj.apply(z);
  mlx::core::array act = mlx::core::multiply(mlx_silu(gate), up);
  out = mlx::core::add(out, layer.down_proj.apply(act));

  return LayerForwardResult{std::move(out), std::move(k_full),
                            std::move(v_full)};
}

} // namespace edgellm::mlx_backend

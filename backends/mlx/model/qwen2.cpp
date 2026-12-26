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

Result<MlxModel> build_model(const ModelSpec &spec, const MlxWeights &weights,
                             AffineConfig quant) {
  auto tensor = [&](std::string_view name) -> Result<mlx::core::array> {
    const mlx::core::array *found = weights.find(name);
    if (found == nullptr) {
      return fail<mlx::core::array>(missing(std::string(name)));
    }
    return ok(*found);
  };

  auto packed_linear = [&](std::string_view base) -> Result<QuantizedLinear> {
    const std::string prefix = std::string(base);
    return tensor(prefix + ".weight").and_then([&](mlx::core::array w) {
      return tensor(prefix + ".scales").and_then([&](mlx::core::array s) {
        return tensor(prefix + ".biases").map([&](mlx::core::array b) {
          return QuantizedLinear{std::move(w), std::move(s), std::move(b),
                                 quant};
        });
      });
    });
  };

  auto emb_w = tensor("model.embed_tokens.weight");
  auto emb_s = tensor("model.embed_tokens.scales");
  auto emb_b = tensor("model.embed_tokens.biases");
  if (!emb_w || !emb_s || !emb_b) {
    return fail<MlxModel>(missing("model.embed_tokens.*"));
  }
  mlx::core::array embedding =
      dequantize_weight(emb_w.value(), emb_s.value(), emb_b.value(), quant);

  auto final_norm = tensor("model.norm.weight");
  if (!final_norm) {
    return fail<MlxModel>(missing("model.norm.weight"));
  }

  MlxModel model{spec,
                 std::move(embedding),
                 spec.architecture == Architecture::tiny_gqa,
                 {},
                 std::move(final_norm.value()),
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 0,
                 0};
  if (spec.architecture != Architecture::tiny_gqa &&
      (quant.scales_dtype() == DType::float16 ||
       quant.scales_dtype() == DType::bfloat16)) {
    model.lm_head_weight = emb_w.value();
    model.lm_head_scales = emb_s.value();
    model.lm_head_biases = emb_b.value();
    model.lm_head_group_size = quant.group_size();
    model.lm_head_bits = quant.bits();
  }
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

    std::optional<mlx::core::array> q_bias;
    std::optional<mlx::core::array> k_bias;
    std::optional<mlx::core::array> v_bias;
    if (spec.attention_bias) {
      auto qb = tensor(prefix + ".self_attn.q_proj.bias");
      auto kb = tensor(prefix + ".self_attn.k_proj.bias");
      auto vb = tensor(prefix + ".self_attn.v_proj.bias");
      if (!qb || !kb || !vb) {
        return fail<MlxModel>(missing(prefix + ".self_attn.{q,k,v}_proj.bias"));
      }
      q_bias = std::move(qb.value());
      k_bias = std::move(kb.value());
      v_bias = std::move(vb.value());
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
        std::move(k_norm),            // k_norm_w
        std::move(q_bias),            // q_bias
        std::move(k_bias),            // k_bias
        std::move(v_bias)             // v_bias
    };
    model.layers.push_back(std::move(layer));
  }

  return ok(std::move(model));
}

} // namespace

Result<MlxModel> bind_model(const ModelSpec &spec, const MlxWeights &weights) {
  return AffineConfig::from(spec.quantization)
      .and_then([&](AffineConfig quant) {
        return build_model(spec, weights, std::move(quant));
      });
}

namespace detail {

LayerForwardResult layer_forward_capture(
    const MlxModel &model, const MlxModel::Layer &layer,
    const mlx::core::array &x, const std::optional<mlx::core::array> &pk,
    const std::optional<mlx::core::array> &pv, std::uint32_t prior_kv,
    std::size_t layer_index, const ForwardCapture *capture) {
  auto record = [&](std::string_view boundary,
                    const mlx::core::array &value) {
    if (capture != nullptr && capture->on_array) {
      capture->on_array(boundary, layer_index, value);
    }
  };
  const ModelSpec &spec = model.spec;
  const std::uint32_t heads = spec.num_attention_heads;
  const std::uint32_t kv_heads = spec.num_key_value_heads;
  const std::uint32_t head_dim = spec.head_dim;
  const std::uint32_t q_len = static_cast<std::uint32_t>(x.shape(0));
  const float eps = static_cast<float>(spec.rms_norm_eps);
  const int hidden = static_cast<int>(spec.hidden_size);

  mlx::core::array h = mlx::core::fast::rms_norm(x, layer.attn_norm_w, eps);
  if (capture != nullptr && capture->on_array) {
    record("attn_norm",
           mlx::core::reshape(h, {1, static_cast<int>(q_len), hidden}));
  }
  mlx::core::array q = layer.q_proj.apply(h);
  mlx::core::array k = layer.k_proj.apply(h);
  mlx::core::array v = layer.v_proj.apply(h);

  if (layer.q_bias.has_value()) {
    q = mlx::core::add(q, *layer.q_bias);
    k = mlx::core::add(k, *layer.k_bias);
    v = mlx::core::add(v, *layer.v_bias);
  }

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
  if (capture != nullptr && capture->on_array) {
    record("q_before_rope", q);
    record("k_before_rope", k);
  }

  q = apply_rope(q, head_dim, model.rope_traditional, spec.rope_theta,
                 prior_kv);
  k = apply_rope(k, head_dim, model.rope_traditional, spec.rope_theta,
                 prior_kv);
  if (capture != nullptr && capture->on_array) {
    record("q_after_rope", q);
    record("k_after_rope", k);
  }

  const mlx::core::array k_new = k; // [1, Hkv, Q, D] this step only
  const mlx::core::array v_new = v;

  mlx::core::array k_full =
      pk.has_value() ? mlx::core::concatenate({*pk, k}, 2) : k;
  mlx::core::array v_full =
      pv.has_value() ? mlx::core::concatenate({*pv, v}, 2) : v;
  if (capture != nullptr && capture->on_array) {
    record("k_cache", k_full);
    record("v_cache", v_full);
  }

  mlx::core::array mask = causal_mask(q_len, prior_kv);
  mlx::core::array attn = gqa_attention(q, k_full, v_full, mask, head_dim);

  attn = mlx::core::reshape(attn, {hq, ql, hd});
  attn = mlx::core::transpose(attn, {1, 0, 2});
  attn = mlx::core::reshape(attn, {ql, hq * hd});
  const int attention_width = hq * hd;
  if (capture != nullptr && capture->on_array) {
    record("attn_before_o_proj",
           mlx::core::reshape(attn, {1, ql, attention_width}));
  }
  mlx::core::array attn_out = layer.o_proj.apply(attn);
  mlx::core::array out = mlx::core::add(x, attn_out);
  if (capture != nullptr && capture->on_array) {
    record("attn_out",
           mlx::core::reshape(attn_out, {1, ql, hidden}));
    record("residual1", mlx::core::reshape(out, {1, ql, hidden}));
  }

  mlx::core::array z = mlx::core::fast::rms_norm(out, layer.ffn_norm_w, eps);
  if (capture != nullptr && capture->on_array) {
    record("ffn_norm", mlx::core::reshape(z, {1, ql, hidden}));
  }
  mlx::core::array gate = layer.gate_proj.apply(z);
  mlx::core::array up = layer.up_proj.apply(z);
  mlx::core::array act = mlx::core::multiply(mlx_silu(gate), up);
  mlx::core::array ffn_out = layer.down_proj.apply(act);
  out = mlx::core::add(out, ffn_out);
  if (capture != nullptr && capture->on_array) {
    record("ffn_out", mlx::core::reshape(ffn_out, {1, ql, hidden}));
    record("residual2", mlx::core::reshape(out, {1, ql, hidden}));
  }

  return LayerForwardResult{std::move(out), std::move(k_full),
                            std::move(v_full), std::move(k_new),
                            std::move(v_new)};
}

} // namespace detail

LayerForwardResult layer_forward(const MlxModel &model,
                                 const MlxModel::Layer &layer,
                                 const mlx::core::array &x,
                                 const std::optional<mlx::core::array> &pk,
                                 const std::optional<mlx::core::array> &pv,
                                 std::uint32_t prior_kv) {
  return detail::layer_forward_capture(model, layer, x, pk, pv, prior_kv, 0,
                                       nullptr);
}

} // namespace edgellm::mlx_backend

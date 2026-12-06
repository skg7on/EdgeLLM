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

#include "weights.hpp"

namespace edgellm::mlx_backend {
namespace {

Error missing(std::string name) {
  return Error(StatusCode::invalid_argument,
               "bind_model: missing tensor " + std::move(name));
}

} // namespace

Result<MlxModel> bind_model(const ModelSpec &spec, const MlxWeights &weights) {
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

} // namespace edgellm::mlx_backend

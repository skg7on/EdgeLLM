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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ops.hpp"
#include "tensor.hpp"

namespace edgellm::cpuref {
namespace {

constexpr std::array<std::string_view, 16> kRequiredStages = {
    "embedding",  "attn_norm", "q_rot",   "k_rot",  "v",       "attn_out",
    "residual1",  "ffn_norm",  "gate",    "up",     "ffn_out", "residual2",
    "final_norm", "logits",    "k_cache", "v_cache"};

constexpr std::array<std::string_view, 13> kPerLayerStages = {
    "attn_norm", "q_rot",    "k_rot",  "v",  "attn_out",
    "residual1", "ffn_norm", "gate",   "up", "ffn_out",
    "residual2", "k_cache",  "v_cache"};

[[nodiscard]] Result<RefStep> invalid(std::string what) {
  return edgellm::fail<RefStep>(
      Error(StatusCode::invalid_argument, std::move(what)));
}

[[nodiscard]] std::string shape_text(std::uint64_t rows, std::uint64_t cols) {
  return "[" + std::to_string(rows) + ", " + std::to_string(cols) + "]";
}

[[nodiscard]] edgellm::Status require_matrix(const TinyWeights &weights,
                                             const std::string &name,
                                             std::uint64_t rows,
                                             std::uint64_t cols) {
  const auto found = weights.matrices.find(name);
  if (found == weights.matrices.end()) {
    return edgellm::fail(
        Error(StatusCode::invalid_argument, "missing tensor: " + name));
  }
  const DenseMatrix &matrix = found->second;
  if (matrix.rows != rows || matrix.cols != cols) {
    return edgellm::fail(Error(StatusCode::invalid_argument,
                               "tensor shape mismatch: " + name + " expected " +
                                   shape_text(rows, cols) + " got " +
                                   shape_text(matrix.rows, matrix.cols)));
  }
  const auto count = checked_element_count(rows, cols);
  if (!count) {
    return edgellm::fail(count.error());
  }
  if (matrix.data.size() != count.value()) {
    return edgellm::fail(Error(StatusCode::invalid_argument,
                               "tensor data length mismatch: " + name));
  }
  return edgellm::ok();
}

[[nodiscard]] edgellm::Status require_vector(const TinyWeights &weights,
                                             const std::string &name,
                                             std::size_t size) {
  const auto found = weights.vectors.find(name);
  if (found == weights.vectors.end()) {
    return edgellm::fail(
        Error(StatusCode::invalid_argument, "missing tensor: " + name));
  }
  if (found->second.size() != size) {
    return edgellm::fail(
        Error(StatusCode::invalid_argument, "tensor length mismatch: " + name));
  }
  return edgellm::ok();
}

[[nodiscard]] edgellm::Status validate_shapes(const ModelSpec &spec,
                                              const TinyWeights &weights) {
  const std::uint64_t hidden = spec.hidden_size;
  const std::uint64_t head_dim = spec.head_dim;
  const std::uint64_t intermediate = spec.intermediate_size;
  const std::uint64_t q_width =
      static_cast<std::uint64_t>(spec.num_attention_heads) * head_dim;
  const std::uint64_t kv_width =
      static_cast<std::uint64_t>(spec.num_key_value_heads) * head_dim;

  if (auto status = require_matrix(weights, "model.embed_tokens.weight",
                                   spec.vocab_size, hidden);
      !status) {
    return status;
  }
  if (auto status = require_vector(weights, "model.norm.weight", hidden);
      !status) {
    return status;
  }

  for (std::uint32_t layer = 0; layer < spec.num_hidden_layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    if (auto status =
            require_vector(weights, prefix + ".input_layernorm.weight", hidden);
        !status) {
      return status;
    }
    if (auto status = require_vector(
            weights, prefix + ".post_attention_layernorm.weight", hidden);
        !status) {
      return status;
    }
    if (spec.qk_norm) {
      if (auto status = require_vector(
              weights, prefix + ".self_attn.q_norm.weight", head_dim);
          !status) {
        return status;
      }
      if (auto status = require_vector(
              weights, prefix + ".self_attn.k_norm.weight", head_dim);
          !status) {
        return status;
      }
    }
    if (auto status = require_matrix(
            weights, prefix + ".self_attn.q_proj.weight", q_width, hidden);
        !status) {
      return status;
    }
    if (auto status = require_matrix(
            weights, prefix + ".self_attn.k_proj.weight", kv_width, hidden);
        !status) {
      return status;
    }
    if (auto status = require_matrix(
            weights, prefix + ".self_attn.v_proj.weight", kv_width, hidden);
        !status) {
      return status;
    }
    if (auto status = require_matrix(
            weights, prefix + ".self_attn.o_proj.weight", hidden, q_width);
        !status) {
      return status;
    }
    if (auto status = require_matrix(weights, prefix + ".mlp.gate_proj.weight",
                                     intermediate, hidden);
        !status) {
      return status;
    }
    if (auto status = require_matrix(weights, prefix + ".mlp.up_proj.weight",
                                     intermediate, hidden);
        !status) {
      return status;
    }
    if (auto status = require_matrix(weights, prefix + ".mlp.down_proj.weight",
                                     hidden, intermediate);
        !status) {
      return status;
    }
  }
  return edgellm::ok();
}

[[nodiscard]] std::vector<std::size_t> index_range(std::uint32_t count) {
  std::vector<std::size_t> out(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    out[index] = index;
  }
  return out;
}

[[nodiscard]] std::uint32_t capped(std::uint32_t count, std::uint32_t cap) {
  return std::min(count, cap);
}

} // namespace

std::vector<std::string> stage_keys(const ModelSpec &spec) {
  std::vector<std::string> keys;
  keys.reserve(kRequiredStages.size() +
               kPerLayerStages.size() * spec.num_hidden_layers);
  for (const std::string_view stage : kRequiredStages) {
    keys.emplace_back(stage);
  }
  for (std::uint32_t layer = 0; layer < spec.num_hidden_layers; ++layer) {
    for (const std::string_view stage : kPerLayerStages) {
      keys.push_back("layers." + std::to_string(layer) + "." +
                     std::string(stage));
    }
  }
  return keys;
}

Result<RefStep> reference_forward(const ModelSpec &spec,
                                  const TinyWeights &weights,
                                  const RefPast &past,
                                  std::span<const TokenId> token_ids,
                                  std::span<const std::uint32_t> positions) {
  if (token_ids.size() != positions.size()) {
    return invalid("reference_forward: token_ids and positions must match");
  }
  if (token_ids.empty()) {
    return invalid("reference_forward: empty token sequence");
  }
  if (spec.hidden_size == 0 || spec.num_attention_heads == 0 ||
      spec.num_key_value_heads == 0 || spec.head_dim == 0 ||
      spec.intermediate_size == 0 || spec.num_hidden_layers == 0 ||
      spec.vocab_size == 0) {
    return invalid("reference_forward: model spec is missing a dimension");
  }
  if (spec.num_attention_heads % spec.num_key_value_heads != 0) {
    return invalid("reference_forward: heads must be a multiple of kv_heads");
  }

  const std::size_t q_len = token_ids.size();
  const std::size_t layers = spec.num_hidden_layers;
  const std::size_t kv_heads = spec.num_key_value_heads;
  const std::size_t head_dim = spec.head_dim;
  const std::size_t hidden = spec.hidden_size;
  const std::size_t heads = spec.num_attention_heads;
  const std::size_t intermediate = spec.intermediate_size;

  if (past.cache_len > 0) {
    if (past.layers != layers || past.kv_heads != kv_heads ||
        past.head_dim != head_dim) {
      return invalid(
          "reference_forward: past dimensions do not match the spec");
    }
    const auto expected = checked_element_count(
        static_cast<std::uint64_t>(layers) * kv_heads,
        static_cast<std::uint64_t>(past.cache_len) * head_dim);
    if (!expected || past.k.size() != expected.value() ||
        past.v.size() != expected.value()) {
      return invalid("reference_forward: past cache size does not match");
    }
  } else if (!past.k.empty() || !past.v.empty()) {
    return invalid("reference_forward: empty cache carries data");
  }

  if (auto status = validate_shapes(spec, weights); !status) {
    return edgellm::fail<RefStep>(status.error());
  }

  for (const std::uint32_t position : positions) {
    if (spec.max_position_embeddings != 0 &&
        position >= spec.max_position_embeddings) {
      return invalid(
          "reference_forward: position exceeds max_position_embeddings");
    }
  }

  const std::uint32_t cache_len_after =
      past.cache_len + static_cast<std::uint32_t>(q_len);
  std::vector<std::size_t> position_indices = {0};
  if (q_len > 1) {
    position_indices.push_back(q_len - 1);
  }
  std::vector<std::size_t> cache_positions = {0};
  if (cache_len_after > 1) {
    cache_positions.push_back(cache_len_after - 1);
  }
  const std::vector<std::size_t> dims_hidden =
      index_range(capped(spec.hidden_size, 8));
  const std::vector<std::size_t> dims_four =
      index_range(capped(spec.head_dim, 4));
  const std::vector<std::size_t> dims_eight =
      index_range(capped(spec.intermediate_size, 8));
  const std::vector<std::size_t> q_heads =
      index_range(capped(spec.num_attention_heads, 2));
  const std::vector<std::size_t> kv_head_range =
      index_range(spec.num_key_value_heads);

  const auto slice_hidden = [](const std::vector<std::vector<float>> &rows,
                               const std::vector<std::size_t> &selected,
                               const std::vector<std::size_t> &dims) {
    std::vector<float> out;
    out.reserve(selected.size() * dims.size());
    for (const std::size_t position : selected) {
      for (const std::size_t dim : dims) {
        out.push_back(rows[position][dim]);
      }
    }
    return out;
  };
  const auto slice_heads =
      [](const std::vector<std::vector<std::vector<float>>> &rows,
         const std::vector<std::size_t> &selected,
         const std::vector<std::size_t> &heads_to_keep,
         const std::vector<std::size_t> &dims) {
        std::vector<float> out;
        out.reserve(selected.size() * heads_to_keep.size() * dims.size());
        for (const std::size_t position : selected) {
          for (const std::size_t head : heads_to_keep) {
            for (const std::size_t dim : dims) {
              out.push_back(rows[position][head][dim]);
            }
          }
        }
        return out;
      };
  const auto slice_cache =
      [cache_len_after, head_dim](const std::vector<float> &cache,
                                  const std::vector<std::size_t> &selected,
                                  const std::vector<std::size_t> &heads_to_keep,
                                  const std::vector<std::size_t> &dims) {
        std::vector<float> out;
        out.reserve(selected.size() * heads_to_keep.size() * dims.size());
        for (const std::size_t position : selected) {
          for (const std::size_t head : heads_to_keep) {
            for (const std::size_t dim : dims) {
              out.push_back(
                  cache[(head * cache_len_after + position) * head_dim + dim]);
            }
          }
        }
        return out;
      };

  std::map<std::string, std::vector<float>> slices;

  const DenseMatrix &embedding =
      weights.matrices.at("model.embed_tokens.weight");
  std::vector<std::vector<float>> h(q_len, std::vector<float>(hidden));
  for (std::size_t token = 0; token < q_len; ++token) {
    const TokenId id = token_ids[token];
    if (id < 0 || static_cast<std::uint64_t>(id) >= spec.vocab_size) {
      return invalid("reference_forward: token id out of vocabulary");
    }
    const std::size_t base = static_cast<std::size_t>(id) * hidden;
    for (std::size_t dim = 0; dim < hidden; ++dim) {
      h[token][dim] = f32(static_cast<double>(embedding.data[base + dim]));
    }
  }
  slices["embedding"] = slice_hidden(h, position_indices, dims_hidden);

  const auto new_count =
      checked_element_count(static_cast<std::uint64_t>(layers) * kv_heads,
                            static_cast<std::uint64_t>(q_len) * head_dim);
  if (!new_count) {
    return edgellm::fail<RefStep>(new_count.error());
  }
  RefStep step;
  step.k.assign(new_count.value(), 0.0f);
  step.v.assign(new_count.value(), 0.0f);

  const auto cache_count = checked_element_count(
      static_cast<std::uint64_t>(kv_heads) * cache_len_after, head_dim);
  if (!cache_count) {
    return edgellm::fail<RefStep>(cache_count.error());
  }

  for (std::size_t layer = 0; layer < layers; ++layer) {
    const std::string prefix = "model.layers." + std::to_string(layer);
    const std::string key_prefix = "layers." + std::to_string(layer);

    const auto &input_norm =
        weights.vectors.at(prefix + ".input_layernorm.weight");
    std::vector<std::vector<float>> normed(q_len);
    for (std::size_t token = 0; token < q_len; ++token) {
      auto normalized = rms_norm(h[token], input_norm, spec.rms_norm_eps);
      if (!normalized) {
        return edgellm::fail<RefStep>(normalized.error());
      }
      normed[token] = std::move(normalized).value();
    }
    slices[key_prefix + ".attn_norm"] =
        slice_hidden(normed, position_indices, dims_hidden);

    const DenseMatrix &q_proj =
        weights.matrices.at(prefix + ".self_attn.q_proj.weight");
    const DenseMatrix &k_proj =
        weights.matrices.at(prefix + ".self_attn.k_proj.weight");
    const DenseMatrix &v_proj =
        weights.matrices.at(prefix + ".self_attn.v_proj.weight");
    const auto *q_norm =
        spec.qk_norm ? &weights.vectors.at(prefix + ".self_attn.q_norm.weight")
                     : nullptr;
    const auto *k_norm =
        spec.qk_norm ? &weights.vectors.at(prefix + ".self_attn.k_norm.weight")
                     : nullptr;

    std::vector<std::vector<std::vector<float>>> q_all(q_len);
    std::vector<std::vector<std::vector<float>>> k_all(q_len);
    std::vector<std::vector<std::vector<float>>> v_all(q_len);
    std::vector<float> k_cache(cache_count.value(), 0.0f);
    std::vector<float> v_cache(cache_count.value(), 0.0f);

    for (std::size_t head = 0; head < kv_heads; ++head) {
      for (std::size_t position = 0; position < past.cache_len; ++position) {
        const std::size_t source =
            ((layer * kv_heads + head) * past.cache_len + position) * head_dim;
        const std::size_t target =
            (head * cache_len_after + position) * head_dim;
        for (std::size_t dim = 0; dim < head_dim; ++dim) {
          k_cache[target + dim] = past.k[source + dim];
          v_cache[target + dim] = past.v[source + dim];
        }
      }
    }

    for (std::size_t token = 0; token < q_len; ++token) {
      const std::uint32_t position = positions[token];
      const auto query = linear(normed[token], q_proj);
      if (!query) {
        return edgellm::fail<RefStep>(query.error());
      }
      const auto key = linear(normed[token], k_proj);
      if (!key) {
        return edgellm::fail<RefStep>(key.error());
      }
      const auto value = linear(normed[token], v_proj);
      if (!value) {
        return edgellm::fail<RefStep>(value.error());
      }
      const auto &q_flat = query.value();
      const auto &k_flat = key.value();
      const auto &v_flat = value.value();

      q_all[token].resize(heads);
      for (std::size_t head = 0; head < heads; ++head) {
        q_all[token][head].assign(q_flat.begin() + head * head_dim,
                                  q_flat.begin() + (head + 1) * head_dim);
        if (q_norm != nullptr) {
          auto normalized =
              rms_norm(q_all[token][head], *q_norm, spec.rms_norm_eps);
          if (!normalized) {
            return edgellm::fail<RefStep>(normalized.error());
          }
          q_all[token][head] = std::move(normalized).value();
        }
        q_all[token][head] =
            rope(q_all[token][head], position, spec.rope_theta);
      }

      k_all[token].resize(kv_heads);
      v_all[token].resize(kv_heads);
      for (std::size_t head = 0; head < kv_heads; ++head) {
        k_all[token][head].assign(k_flat.begin() + head * head_dim,
                                  k_flat.begin() + (head + 1) * head_dim);
        if (k_norm != nullptr) {
          auto normalized =
              rms_norm(k_all[token][head], *k_norm, spec.rms_norm_eps);
          if (!normalized) {
            return edgellm::fail<RefStep>(normalized.error());
          }
          k_all[token][head] = std::move(normalized).value();
        }
        k_all[token][head] =
            rope(k_all[token][head], position, spec.rope_theta);
        v_all[token][head].assign(v_flat.begin() + head * head_dim,
                                  v_flat.begin() + (head + 1) * head_dim);

        const std::size_t append =
            (head * cache_len_after + past.cache_len + token) * head_dim;
        for (std::size_t dim = 0; dim < head_dim; ++dim) {
          k_cache[append + dim] = k_all[token][head][dim];
          v_cache[append + dim] = v_all[token][head][dim];
          step.k[((layer * kv_heads + head) * q_len + token) * head_dim + dim] =
              k_all[token][head][dim];
          step.v[((layer * kv_heads + head) * q_len + token) * head_dim + dim] =
              v_all[token][head][dim];
        }
      }
    }

    slices[key_prefix + ".q_rot"] =
        slice_heads(q_all, position_indices, q_heads, dims_four);
    slices[key_prefix + ".k_rot"] =
        slice_heads(k_all, position_indices, kv_head_range, dims_four);
    slices[key_prefix + ".v"] =
        slice_heads(v_all, position_indices, kv_head_range, dims_four);

    const auto token_heads = checked_element_count(q_len, heads);
    if (!token_heads) {
      return edgellm::fail<RefStep>(token_heads.error());
    }
    const auto query_elements =
        checked_element_count(token_heads.value(), head_dim);
    if (!query_elements) {
      return edgellm::fail<RefStep>(query_elements.error());
    }
    std::vector<float> q_full(query_elements.value());
    for (std::size_t token = 0; token < q_len; ++token) {
      for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t dim = 0; dim < head_dim; ++dim) {
          q_full[(token * heads + head) * head_dim + dim] =
              q_all[token][head][dim];
        }
      }
    }
    auto attention =
        gqa_attention(q_full, k_cache, v_cache, spec.num_attention_heads,
                      spec.num_key_value_heads, spec.head_dim, past.cache_len,
                      static_cast<std::uint32_t>(q_len));
    if (!attention) {
      return edgellm::fail<RefStep>(attention.error());
    }
    const std::vector<float> &attended = attention.value();

    const DenseMatrix &o_proj =
        weights.matrices.at(prefix + ".self_attn.o_proj.weight");
    std::vector<std::vector<float>> attn_out(q_len);
    for (std::size_t token = 0; token < q_len; ++token) {
      const std::vector<float> flattened(
          attended.begin() +
              static_cast<std::ptrdiff_t>(token * heads * head_dim),
          attended.begin() +
              static_cast<std::ptrdiff_t>((token + 1) * heads * head_dim));
      auto projected = linear(flattened, o_proj);
      if (!projected) {
        return edgellm::fail<RefStep>(projected.error());
      }
      attn_out[token] = std::move(projected).value();
    }
    slices[key_prefix + ".attn_out"] =
        slice_hidden(attn_out, position_indices, dims_hidden);

    for (std::size_t token = 0; token < q_len; ++token) {
      for (std::size_t dim = 0; dim < hidden; ++dim) {
        h[token][dim] = f32(static_cast<double>(h[token][dim]) +
                            static_cast<double>(attn_out[token][dim]));
      }
    }
    slices[key_prefix + ".residual1"] =
        slice_hidden(h, position_indices, dims_hidden);

    const auto &post_norm =
        weights.vectors.at(prefix + ".post_attention_layernorm.weight");
    std::vector<std::vector<float>> ffn_norm(q_len);
    for (std::size_t token = 0; token < q_len; ++token) {
      auto normalized = rms_norm(h[token], post_norm, spec.rms_norm_eps);
      if (!normalized) {
        return edgellm::fail<RefStep>(normalized.error());
      }
      ffn_norm[token] = std::move(normalized).value();
    }
    slices[key_prefix + ".ffn_norm"] =
        slice_hidden(ffn_norm, position_indices, dims_hidden);

    const DenseMatrix &gate_proj =
        weights.matrices.at(prefix + ".mlp.gate_proj.weight");
    const DenseMatrix &up_proj =
        weights.matrices.at(prefix + ".mlp.up_proj.weight");
    std::vector<std::vector<float>> gate(q_len);
    std::vector<std::vector<float>> up(q_len);
    for (std::size_t token = 0; token < q_len; ++token) {
      auto projected_gate = linear(ffn_norm[token], gate_proj);
      if (!projected_gate) {
        return edgellm::fail<RefStep>(projected_gate.error());
      }
      auto projected_up = linear(ffn_norm[token], up_proj);
      if (!projected_up) {
        return edgellm::fail<RefStep>(projected_up.error());
      }
      gate[token] = std::move(projected_gate).value();
      up[token] = std::move(projected_up).value();
    }
    slices[key_prefix + ".gate"] =
        slice_hidden(gate, position_indices, dims_eight);
    slices[key_prefix + ".up"] = slice_hidden(up, position_indices, dims_eight);

    std::vector<std::vector<float>> activated(q_len,
                                              std::vector<float>(intermediate));
    for (std::size_t token = 0; token < q_len; ++token) {
      for (std::size_t index = 0; index < intermediate; ++index) {
        activated[token][index] =
            f32(silu(static_cast<double>(gate[token][index])) *
                static_cast<double>(up[token][index]));
      }
    }
    const DenseMatrix &down_proj =
        weights.matrices.at(prefix + ".mlp.down_proj.weight");
    std::vector<std::vector<float>> ffn_out(q_len);
    for (std::size_t token = 0; token < q_len; ++token) {
      auto projected = linear(activated[token], down_proj);
      if (!projected) {
        return edgellm::fail<RefStep>(projected.error());
      }
      ffn_out[token] = std::move(projected).value();
    }
    slices[key_prefix + ".ffn_out"] =
        slice_hidden(ffn_out, position_indices, dims_hidden);

    for (std::size_t token = 0; token < q_len; ++token) {
      for (std::size_t dim = 0; dim < hidden; ++dim) {
        h[token][dim] = f32(static_cast<double>(h[token][dim]) +
                            static_cast<double>(ffn_out[token][dim]));
      }
    }
    slices[key_prefix + ".residual2"] =
        slice_hidden(h, position_indices, dims_hidden);

    slices[key_prefix + ".k_cache"] =
        slice_cache(k_cache, cache_positions, kv_head_range, dims_four);
    slices[key_prefix + ".v_cache"] =
        slice_cache(v_cache, cache_positions, kv_head_range, dims_four);
  }

  const auto &final_norm_weight = weights.vectors.at("model.norm.weight");
  const auto final =
      rms_norm(h[q_len - 1], final_norm_weight, spec.rms_norm_eps);
  if (!final) {
    return edgellm::fail<RefStep>(final.error());
  }
  auto logits = linear(final.value(), embedding);
  if (!logits) {
    return edgellm::fail<RefStep>(logits.error());
  }
  std::vector<float> final_slice;
  final_slice.reserve(dims_hidden.size());
  for (const std::size_t dim : dims_hidden) {
    final_slice.push_back(final.value()[dim]);
  }
  slices["final_norm"] = std::move(final_slice);
  slices["logits"] = logits.value();

  for (const std::string_view stage : kPerLayerStages) {
    slices[std::string(stage)] = slices["layers.0." + std::string(stage)];
  }

  step.logits = std::move(logits).value();
  step.slices = std::move(slices);
  return edgellm::ok(std::move(step));
}

RefPast fresh_past(const ModelSpec &spec) {
  RefPast past;
  past.layers = spec.num_hidden_layers;
  past.kv_heads = spec.num_key_value_heads;
  past.head_dim = spec.head_dim;
  return past;
}

RefPast extend_past(const RefPast &past, const RefStep &step,
                    std::uint32_t q_len) {
  RefPast next = past;
  const std::size_t layers = past.layers;
  const std::size_t kv_heads = past.kv_heads;
  const std::size_t head_dim = past.head_dim;
  const std::size_t cache_len_after = past.cache_len + q_len;
  next.cache_len = static_cast<std::uint32_t>(cache_len_after);
  next.k.assign(layers * kv_heads * cache_len_after * head_dim, 0.0f);
  next.v.assign(layers * kv_heads * cache_len_after * head_dim, 0.0f);
  for (std::size_t layer = 0; layer < layers; ++layer) {
    for (std::size_t head = 0; head < kv_heads; ++head) {
      for (std::size_t position = 0; position < cache_len_after; ++position) {
        const std::size_t out =
            ((layer * kv_heads + head) * cache_len_after + position) * head_dim;
        if (position < past.cache_len) {
          const std::size_t in =
              ((layer * kv_heads + head) * past.cache_len + position) *
              head_dim;
          for (std::size_t dim = 0; dim < head_dim; ++dim) {
            next.k[out + dim] = past.k[in + dim];
            next.v[out + dim] = past.v[in + dim];
          }
        } else {
          const std::size_t token = position - past.cache_len;
          const std::size_t in =
              ((layer * kv_heads + head) * q_len + token) * head_dim;
          for (std::size_t dim = 0; dim < head_dim; ++dim) {
            next.k[out + dim] = step.k[in + dim];
            next.v[out + dim] = step.v[in + dim];
          }
        }
      }
    }
  }
  return next;
}

} // namespace edgellm::cpuref

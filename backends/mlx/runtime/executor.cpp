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

#include "executor.hpp"

#include <cstdint>
#include <utility>
#include <vector>

#include "model/qwen_profile.hpp"

namespace edgellm::mlx_backend {

namespace {

[[nodiscard]] bool has_shape(const mlx::core::array &value, int first,
                             int second, int third, int fourth) noexcept {
  const mlx::core::Shape &shape = value.shape();
  return shape.size() == 4 && shape[0] == first && shape[1] == second &&
         shape[2] == third && shape[3] == fourth;
}

[[nodiscard]] bool has_shape(const mlx::core::array &value, int first,
                             int second) noexcept {
  const mlx::core::Shape &shape = value.shape();
  return shape.size() == 2 && shape[0] == first && shape[1] == second;
}

} // namespace

Result<MlxStep> prepare_dense(const MlxModel &model, const MlxPast &past,
                              const StepInput &input) {
  auto forwarded = forward_dense(model, past, input);
  if (!forwarded) {
    return forwarded;
  }
  MlxStep step = std::move(forwarded).value();

  const std::size_t layers = model.layers.size();
  const int kv_heads = static_cast<int>(model.spec.num_key_value_heads);
  const int head_dim = static_cast<int>(model.spec.head_dim);
  const int q_len = static_cast<int>(input.token_ids.size());
  const int total = static_cast<int>(input.prior_kv) + q_len;

  if (step.k_roots.size() != layers || step.v_roots.size() != layers) {
    return fail<MlxStep>(Error(StatusCode::internal_invariant,
                               "dense candidate layer count mismatch"));
  }
  for (std::size_t layer = 0; layer < layers; ++layer) {
    if (!has_shape(step.k_roots[layer], 1, kv_heads, total, head_dim) ||
        !has_shape(step.v_roots[layer], 1, kv_heads, total, head_dim)) {
      return fail<MlxStep>(Error(StatusCode::internal_invariant,
                                 "dense candidate KV shape mismatch"));
    }
    if (step.k_roots[layer].dtype() != mlx::core::float32 ||
        step.v_roots[layer].dtype() != mlx::core::float32) {
      return fail<MlxStep>(Error(StatusCode::unsupported_capability,
                                 "dense candidate KV is not float32"));
    }
  }

  if (!input.selected_rows.empty()) {
    if (!step.logits.has_value()) {
      return fail<MlxStep>(Error(StatusCode::internal_invariant,
                                 "dense candidate omitted selected logits"));
    }
    if (!has_shape(*step.logits, static_cast<int>(input.selected_rows.size()),
                   static_cast<int>(model.spec.vocab_size))) {
      return fail<MlxStep>(Error(StatusCode::internal_invariant,
                                 "dense candidate logits shape mismatch"));
    }
    if (step.logits->dtype() != mlx::core::float32) {
      return fail<MlxStep>(Error(StatusCode::unsupported_capability,
                                 "dense candidate logits are not float32"));
    }
  } else if (step.logits.has_value()) {
    return fail<MlxStep>(Error(StatusCode::internal_invariant,
                               "dense candidate emitted unrequested logits"));
  }

  return ok(std::move(step));
}

Result<MlxStep> prepare_qwen_dense(const MlxModel &model, const MlxPast &past,
                                   const StepInput &input,
                                   const DenseConfig &config,
                                   std::uint32_t capacity) {
  const ModelSpec &spec = model.spec;
  if (!qualified_qwen_recipe(spec)) {
    return fail<MlxStep>(Error(StatusCode::unsupported_capability,
                               "qwen dense: unverified Qwen recipe"));
  }
  if (config.num_layers != spec.num_hidden_layers ||
      config.heads_kv != spec.num_key_value_heads ||
      config.head_dim != spec.head_dim ||
      config.kv_dtype != spec.quantization.scales_dtype) {
    return fail<MlxStep>(Error(StatusCode::invalid_argument,
                               "qwen dense: config does not match model"));
  }
  if (input.token_ids.empty() || input.prior_kv != past.prior_kv) {
    return fail<MlxStep>(
        Error(StatusCode::invalid_argument, "qwen dense: input mismatch"));
  }
  const std::uint64_t needed64 =
      static_cast<std::uint64_t>(input.prior_kv) + input.token_ids.size();
  if (needed64 > config.max_context) {
    return fail<MlxStep>(Error(StatusCode::resource_exhausted,
                               "qwen dense: context limit exceeded"));
  }
  const std::uint32_t needed = static_cast<std::uint32_t>(needed64);
  if (capacity < needed || capacity > config.max_context || capacity == 0) {
    return fail<MlxStep>(
        Error(StatusCode::resource_exhausted, "qwen dense: invalid capacity"));
  }
  mlx::core::Dtype expected_dtype = mlx::core::float16;
  switch (config.kv_dtype) {
  case DType::float16:
    expected_dtype = mlx::core::float16;
    break;
  case DType::bfloat16:
    expected_dtype = mlx::core::bfloat16;
    break;
  default:
    return fail<MlxStep>(Error(StatusCode::unsupported_capability,
                               "qwen dense: unsupported KV dtype"));
  }
  const std::size_t layers = model.layers.size();
  const int kv_heads = static_cast<int>(config.heads_kv);
  const int head_dim = static_cast<int>(config.head_dim);
  const int q_len = static_cast<int>(input.token_ids.size());
  const int prior = static_cast<int>(input.prior_kv);
  if (input.prior_kv > 0) {
    if (past.k.size() != layers || past.v.size() != layers) {
      return fail<MlxStep>(
          Error(StatusCode::invalid_argument, "qwen dense: past layer count"));
    }
    for (std::size_t layer = 0; layer < layers; ++layer) {
      if (!has_shape(past.k[layer], 1, kv_heads, prior, head_dim) ||
          !has_shape(past.v[layer], 1, kv_heads, prior, head_dim) ||
          past.k[layer].dtype() != expected_dtype ||
          past.v[layer].dtype() != expected_dtype) {
        return fail<MlxStep>(Error(StatusCode::invalid_argument,
                                   "qwen dense: past KV shape or dtype"));
      }
    }
  }
  auto forwarded = forward_dense_incremental(model, past, input);
  if (!forwarded) {
    return forwarded;
  }
  MlxStep incremental = std::move(forwarded).value();
  if (incremental.k_roots.size() != layers ||
      incremental.v_roots.size() != layers) {
    return fail<MlxStep>(Error(StatusCode::internal_invariant,
                               "qwen dense: candidate layer count mismatch"));
  }
  for (std::size_t layer = 0; layer < layers; ++layer) {
    if (!has_shape(incremental.k_roots[layer], 1, kv_heads, q_len, head_dim) ||
        !has_shape(incremental.v_roots[layer], 1, kv_heads, q_len, head_dim) ||
        incremental.k_roots[layer].dtype() != expected_dtype ||
        incremental.v_roots[layer].dtype() != expected_dtype) {
      return fail<MlxStep>(
          Error(StatusCode::unsupported_capability,
                "qwen dense: incremental KV shape or dtype mismatch"));
    }
  }
  if (!input.selected_rows.empty()) {
    if (!incremental.logits.has_value() ||
        !has_shape(*incremental.logits,
                   static_cast<int>(input.selected_rows.size()),
                   static_cast<int>(spec.vocab_size))) {
      return fail<MlxStep>(Error(StatusCode::internal_invariant,
                                 "qwen dense: selected logits shape mismatch"));
    }
    const mlx::core::Dtype logits_dtype = incremental.logits->dtype();
    if (logits_dtype != expected_dtype && logits_dtype != mlx::core::float32) {
      return fail<MlxStep>(Error(StatusCode::unsupported_capability,
                                 "qwen dense: unsupported logits dtype"));
    }
  } else if (incremental.logits.has_value()) {
    return fail<MlxStep>(Error(StatusCode::internal_invariant,
                               "qwen dense: unrequested logits"));
  }

  const int capacity_i = static_cast<int>(capacity);
  const std::uint32_t extra = capacity - needed;
  MlxStep step;
  step.k_roots.reserve(layers);
  step.v_roots.reserve(layers);
  for (std::size_t layer = 0; layer < layers; ++layer) {
    mlx::core::array k = incremental.k_roots[layer];
    mlx::core::array v = incremental.v_roots[layer];
    if (input.prior_kv > 0) {
      k = mlx::core::concatenate({past.k[layer], k}, /*axis=*/2);
      v = mlx::core::concatenate({past.v[layer], v}, /*axis=*/2);
    }
    if (extra > 0) {
      const mlx::core::Shape high{static_cast<int>(extra)};
      k = mlx::core::pad(k, {2}, {0}, high);
      v = mlx::core::pad(v, {2}, {0}, high);
    }
    if (!has_shape(k, 1, kv_heads, capacity_i, head_dim) ||
        !has_shape(v, 1, kv_heads, capacity_i, head_dim) ||
        k.dtype() != expected_dtype || v.dtype() != expected_dtype) {
      return fail<MlxStep>(Error(StatusCode::internal_invariant,
                                 "qwen dense: replacement root mismatch"));
    }
    step.k_roots.push_back(std::move(k));
    step.v_roots.push_back(std::move(v));
  }
  step.logits = std::move(incremental.logits);
  return ok(std::move(step));
}

} // namespace edgellm::mlx_backend

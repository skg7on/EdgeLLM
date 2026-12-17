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

} // namespace edgellm::mlx_backend

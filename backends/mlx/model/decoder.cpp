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

#include <cstdint>
#include <utility>
#include <vector>

namespace edgellm::mlx_backend {

namespace {

Result<MlxStep> forward_dense_impl(const MlxModel &model, const MlxPast &past,
                                   const StepInput &input, bool incremental,
                                   const ForwardCapture *capture) {
  if (input.token_ids.empty()) {
    return fail<MlxStep>(Error(StatusCode::invalid_argument,
                               "forward_dense: empty token sequence"));
  }
  if (input.prior_kv != past.prior_kv) {
    return fail<MlxStep>(Error(StatusCode::invalid_argument,
                               "forward_dense: prior_kv mismatch"));
  }
  if (!past.k.empty() && past.k.size() != model.layers.size()) {
    return fail<MlxStep>(
        Error(StatusCode::invalid_argument, "forward_dense: past layer count"));
  }
  for (const std::uint32_t row : input.selected_rows) {
    if (row >= input.token_ids.size()) {
      return fail<MlxStep>(Error(StatusCode::invalid_argument,
                                 "forward_dense: selected row out of range"));
    }
  }

  const std::uint32_t q_len =
      static_cast<std::uint32_t>(input.token_ids.size());
  std::vector<std::int32_t> ids(input.token_ids.begin(), input.token_ids.end());
  mlx::core::array ids_a(ids.data(), {static_cast<int>(q_len)},
                         mlx::core::int32);
  mlx::core::array x = mlx::core::take(model.embedding, ids_a, 0);
  if (capture != nullptr && capture->on_array) {
    capture->on_array(
        "embedding", std::nullopt,
        mlx::core::reshape(x, {1, static_cast<int>(q_len),
                               static_cast<int>(model.spec.hidden_size)}));
  }

  MlxStep step;
  step.k_roots.reserve(model.layers.size());
  step.v_roots.reserve(model.layers.size());
  for (std::size_t i = 0; i < model.layers.size(); ++i) {
    std::optional<mlx::core::array> pk;
    std::optional<mlx::core::array> pv;
    if (!past.k.empty()) {
      pk = past.k[i];
      pv = past.v[i];
    }
    LayerForwardResult out = detail::layer_forward_capture(
        model, model.layers[i], x, pk, pv, input.prior_kv, i, capture);
    x = out.out;
    step.k_roots.push_back(incremental ? std::move(out.k_new)
                                       : std::move(out.k_full));
    step.v_roots.push_back(incremental ? std::move(out.v_new)
                                       : std::move(out.v_full));
  }

  if (capture != nullptr && capture->on_array) {
    const mlx::core::array full_final = mlx::core::fast::rms_norm(
        x, model.final_norm_w, static_cast<float>(model.spec.rms_norm_eps));
    capture->on_array(
        "final_norm", std::nullopt,
        mlx::core::reshape(full_final,
                           {1, static_cast<int>(q_len),
                            static_cast<int>(model.spec.hidden_size)}));
  }
  if (!input.selected_rows.empty()) {
    std::vector<std::int32_t> rows(input.selected_rows.begin(),
                                   input.selected_rows.end());
    mlx::core::array rows_a(rows.data(),
                            {static_cast<int>(input.selected_rows.size())},
                            mlx::core::int32);
    mlx::core::array h_sel = mlx::core::take(x, rows_a, 0);
    mlx::core::array final = mlx::core::fast::rms_norm(
        h_sel, model.final_norm_w, static_cast<float>(model.spec.rms_norm_eps));
    step.logits = selected_logits(model, final);
  }
  return ok(std::move(step));
}

} // namespace

Result<MlxStep> forward_dense(const MlxModel &model, const MlxPast &past,
                              const StepInput &input) {
  return forward_dense_impl(model, past, input, /*incremental=*/false, nullptr);
}

Result<MlxStep> forward_dense_incremental(const MlxModel &model,
                                          const MlxPast &past,
                                          const StepInput &input) {
  return forward_dense_impl(model, past, input, /*incremental=*/true, nullptr);
}

Result<MlxStep>
forward_dense_incremental_capture(const MlxModel &model, const MlxPast &past,
                                  const StepInput &input,
                                  const ForwardCapture &capture) {
  return forward_dense_impl(model, past, input, /*incremental=*/true, &capture);
}

mlx::core::array selected_logits(const MlxModel &model,
                                 const mlx::core::array &final_hidden) {
  if (model.lm_head_weight.has_value() && model.lm_head_scales.has_value() &&
      model.lm_head_biases.has_value()) {
    return mlx::core::quantized_matmul(
        final_hidden, *model.lm_head_weight, *model.lm_head_scales,
        *model.lm_head_biases, /*transpose=*/true,
        static_cast<int>(model.lm_head_group_size),
        static_cast<int>(model.lm_head_bits), "affine");
  }
  return mlx::core::matmul(final_hidden, mlx::core::transpose(model.embedding));
}

mlx::core::array selected_logits(const mlx::core::array &final_hidden,
                                 const mlx::core::array &embedding) {
  return mlx::core::matmul(final_hidden, mlx::core::transpose(embedding));
}

} // namespace edgellm::mlx_backend

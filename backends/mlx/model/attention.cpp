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

#include <cmath>
#include <limits>
#include <vector>

namespace edgellm::mlx_backend {

mlx::core::array apply_rope(const mlx::core::array &x, std::uint32_t head_dim,
                            bool traditional, double rope_theta,
                            std::uint32_t prior_kv) {
  // x is [1, H, Q, head_dim]; the scalar offset is the absolute start position
  // (prior_kv). Position of query row i is prior_kv + i.
  return mlx::core::fast::rope(x, static_cast<int>(head_dim), traditional,
                               static_cast<float>(rope_theta), 1.0f,
                               static_cast<int>(prior_kv));
}

mlx::core::array causal_mask(std::uint32_t q_len, std::uint32_t prior_kv) {
  const std::uint32_t kv_len = prior_kv + q_len;
  std::vector<float> mask(static_cast<std::size_t>(q_len) * kv_len, 0.0f);
  for (std::uint32_t i = 0; i < q_len; ++i) {
    for (std::uint32_t j = 0; j < kv_len; ++j) {
      if (j > prior_kv + i) {
        mask[static_cast<std::size_t>(i) * kv_len + j] =
            -std::numeric_limits<float>::infinity();
      }
    }
  }
  const mlx::core::Shape shape{1, 1, static_cast<int>(q_len),
                               static_cast<int>(kv_len)};
  return mlx::core::array(mask.data(), shape, mlx::core::float32);
}

mlx::core::array mlx_silu(const mlx::core::array &x) {
  // SiLU activation: x * sigmoid(x) (MLX has no direct silu op).
  return mlx::core::multiply(x, mlx::core::sigmoid(x));
}

mlx::core::array gqa_attention(const mlx::core::array &q,
                               const mlx::core::array &k_full,
                               const mlx::core::array &v_full,
                               const mlx::core::array &mask,
                               std::uint32_t head_dim) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  // The causal mask is built as float32; when the packed projections produce
  // FP16/BF16 Q/K (real checkpoints with FP16/BF16 scales), SDPA requires the
  // mask to promote to that dtype, so cast it to match the query.
  const mlx::core::array typed_mask =
      mask.dtype() == q.dtype() ? mask : mlx::core::astype(mask, q.dtype());
  return mlx::core::fast::scaled_dot_product_attention(q, k_full, v_full, scale,
                                                       "", typed_mask);
}

} // namespace edgellm::mlx_backend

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

namespace edgellm::mlx_backend {

mlx::core::array QuantizedLinear::apply(const mlx::core::array &x) const {
  return mlx::core::quantized_matmul(x, weight, scales, biases,
                                     /*transpose=*/true,
                                     static_cast<int>(group_size),
                                     static_cast<int>(bits), "affine");
}

mlx::core::array dequantize_weight(const mlx::core::array &weight,
                                   const mlx::core::array &scales,
                                   const mlx::core::array &biases,
                                   std::uint32_t group_size,
                                   std::uint32_t bits) {
  return mlx::core::dequantize(weight, scales, biases,
                               static_cast<int>(group_size),
                               static_cast<int>(bits), "affine");
}

} // namespace edgellm::mlx_backend

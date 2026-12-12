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

#include "model/manifest_parse.hpp"

namespace edgellm::mlx_backend {

using edgellm::detail::is_float_dtype;

Result<AffineConfig> AffineConfig::from(const QuantizationSpec &spec) {
  if (spec.mode != QuantMode::affine) {
    return fail<AffineConfig>(
        Error(StatusCode::unsupported_capability,
              "affine config: quantization mode is not affine"));
  }
  if (spec.bits != 4) {
    return fail<AffineConfig>(Error(StatusCode::unsupported_capability,
                                    "affine config: bits must be 4"));
  }
  const std::uint32_t group = spec.group_size;
  if (group != 32 && group != 64 && group != 128) {
    return fail<AffineConfig>(Error(StatusCode::unsupported_capability,
                                    "affine config: unsupported group_size " +
                                        std::to_string(group)));
  }
  // Scales and biases are real-valued, so accept every floating-point dtype
  // MLX can lower (float32, float16, bfloat16) rather than a hardcoded subset.
  // The only non-float dtype in the portable DType enum is uint32 (the packed
  // weight word), which is not a valid scale/bias type.
  if (!is_float_dtype(spec.scales_dtype)) {
    return fail<AffineConfig>(
        Error(StatusCode::unsupported_capability,
              "affine config: scales dtype must be a floating-point type"));
  }
  if (!is_float_dtype(spec.biases_dtype)) {
    return fail<AffineConfig>(
        Error(StatusCode::unsupported_capability,
              "affine config: biases dtype must be a floating-point type"));
  }
  return ok(
      AffineConfig(spec.bits, group, spec.scales_dtype, spec.biases_dtype));
}

mlx::core::array QuantizedLinear::apply(const mlx::core::array &x) const {
  return mlx::core::quantized_matmul(x, weight, scales, biases,
                                     /*transpose=*/true,
                                     static_cast<int>(quant.group_size()),
                                     static_cast<int>(quant.bits()), "affine");
}

mlx::core::array dequantize_weight(const mlx::core::array &weight,
                                   const mlx::core::array &scales,
                                   const mlx::core::array &biases,
                                   const AffineConfig &quant) {
  mlx::core::array out = mlx::core::dequantize(
      weight, scales, biases, static_cast<int>(quant.group_size()),
      static_cast<int>(quant.bits()), "affine");
  // The embedding is the sole dequantized tensor, so its dtype sets the whole
  // forward's activation precision. Cast it to the scale dtype (float16 for
  // Qwen2.5, bfloat16 for Qwen3) so the native path matches MLX-LM instead of
  // running a wider float32 path that resolves near-ties differently.
  switch (quant.scales_dtype()) {
  case DType::float16:
    out = mlx::core::astype(out, mlx::core::float16);
    break;
  case DType::bfloat16:
    out = mlx::core::astype(out, mlx::core::bfloat16);
    break;
  case DType::float32:
  case DType::uint32:
    break; // dequantize already returns float32
  }
  return out;
}

} // namespace edgellm::mlx_backend

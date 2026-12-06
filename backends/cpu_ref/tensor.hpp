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

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <edgellm/types.hpp>

namespace edgellm::cpuref {

// Rounds a double-precision intermediate to the FP32 output exactly once. Every
// scalar op computes in double and calls f32() at each output element, mirroring
// the rnd() discipline in tools/oracle/export_fixture.py.
inline float f32(double v) { return static_cast<float>(v); }

// Row-major dense matrix: data[r * cols + c].
struct DenseMatrix {
  std::vector<float> data;
  std::uint32_t rows = 0;
  std::uint32_t cols = 0;
};

// MLX affine 4-bit packing: words are row-major, one word holds
// 32 / bits values, low-nibble-first. scales/biases are [rows][cols/group_size].
struct PackedMatrix {
  std::vector<std::uint32_t> words;
  std::vector<float> scales;
  std::vector<float> biases;
  std::uint32_t rows = 0;
  std::uint32_t cols = 0;
  std::uint32_t group_size = 0;
  std::uint32_t bits = 0;
};

// Multiplies two non-negative counts and fails with resource_exhausted on
// overflow instead of allowing a wrapped buffer size.
[[nodiscard]] Result<std::size_t> checked_element_count(std::uint64_t rows,
                                                        std::uint64_t cols);

// Dequantizes a packed affine tensor to FP32: w = q * scale + bias per group,
// rounded once to float. Returns invalid_argument when the packing descriptor
// or any array length is inconsistent.
[[nodiscard]] Result<DenseMatrix> affine_unpack(const PackedMatrix &packed);

} // namespace edgellm::cpuref

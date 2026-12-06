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

#include "tensor.hpp"

#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace edgellm::cpuref {
namespace {

[[nodiscard]] Result<DenseMatrix> invalid(std::string_view what) {
  return edgellm::fail<DenseMatrix>(
      Error(StatusCode::invalid_argument, std::string(what)));
}

} // namespace

Result<std::size_t> checked_element_count(std::uint64_t rows,
                                          std::uint64_t cols) {
  if (rows != 0 && cols > std::numeric_limits<std::uint64_t>::max() / rows) {
    return edgellm::fail<std::size_t>(Error(StatusCode::resource_exhausted,
                                            "element count overflows uint64"));
  }
  const std::uint64_t product = rows * cols;
  if (product > std::numeric_limits<std::size_t>::max()) {
    return edgellm::fail<std::size_t>(
        Error(StatusCode::resource_exhausted, "element count exceeds size_t"));
  }
  return edgellm::ok(static_cast<std::size_t>(product));
}

Result<DenseMatrix> affine_unpack(const PackedMatrix &packed) {
  constexpr std::uint32_t kWordBits = 32;
  if (packed.bits != 4) {
    return invalid("affine_unpack: only 4-bit packing is supported");
  }
  if (packed.group_size == 0) {
    return invalid("affine_unpack: group_size must be non-zero");
  }
  const std::uint32_t values_per_word = kWordBits / packed.bits;
  if (packed.cols % packed.group_size != 0) {
    return invalid("affine_unpack: cols must be a multiple of group_size");
  }
  if (packed.group_size % values_per_word != 0) {
    return invalid(
        "affine_unpack: group_size must be a multiple of values_per_word");
  }
  const std::uint32_t words_per_row = packed.cols / values_per_word;
  const std::uint32_t groups = packed.cols / packed.group_size;

  const auto word_count = checked_element_count(packed.rows, words_per_row);
  if (!word_count) {
    return edgellm::fail<DenseMatrix>(word_count.error());
  }
  if (packed.words.size() != word_count.value()) {
    return invalid("affine_unpack: words length does not match the packing");
  }
  const auto group_count = checked_element_count(packed.rows, groups);
  if (!group_count) {
    return edgellm::fail<DenseMatrix>(group_count.error());
  }
  if (packed.scales.size() != group_count.value() ||
      packed.biases.size() != group_count.value()) {
    return invalid("affine_unpack: scales/biases length does not match");
  }
  const auto element_count = checked_element_count(packed.rows, packed.cols);
  if (!element_count) {
    return edgellm::fail<DenseMatrix>(element_count.error());
  }

  DenseMatrix dense;
  dense.rows = packed.rows;
  dense.cols = packed.cols;
  dense.data.resize(element_count.value());

  const std::uint32_t mask = (1u << packed.bits) - 1u;
  for (std::uint32_t row = 0; row < packed.rows; ++row) {
    for (std::uint32_t col = 0; col < packed.cols; ++col) {
      const std::uint32_t group = col / packed.group_size;
      const std::uint32_t word_index =
          row * words_per_row + col / values_per_word;
      const std::uint32_t shift = (col % values_per_word) * packed.bits;
      const std::uint32_t quantized =
          (packed.words[word_index] >> shift) & mask;
      const std::size_t scale_index =
          static_cast<std::size_t>(row) * groups + group;
      const double dequantized =
          static_cast<double>(quantized) *
              static_cast<double>(packed.scales[scale_index]) +
          static_cast<double>(packed.biases[scale_index]);
      dense.data[static_cast<std::size_t>(row) * packed.cols + col] =
          f32(dequantized);
    }
  }
  return edgellm::ok(std::move(dense));
}

} // namespace edgellm::cpuref

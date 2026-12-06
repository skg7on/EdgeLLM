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

// T-M1-04.linear: the native quantized matmul over the fixture's low-nibble-
// first packed q_proj weight matches the cpuref dequantized linear reference.
// This pins the packed layout and transpose orientation before the full golden
// comparison, on the tiny fixture's real packed weights.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include "model/decoder.hpp"
#include "model/spec.hpp"
#include "ops.hpp"
#include "tensor.hpp"
#include "test_support.hpp"

namespace {

using edgellm::cpuref::DenseMatrix;
using edgellm::cpuref::PackedMatrix;
using nlohmann::json;

struct TensorEntry {
  std::vector<std::uint64_t> shape;
  std::uint64_t offset_bytes = 0;
  std::uint64_t nbytes = 0;
};

std::uint32_t read_u32(const std::string &blob, std::uint64_t offset) {
  const auto byte = [&](std::uint64_t i) {
    return static_cast<std::uint32_t>(
        static_cast<unsigned char>(blob[offset + i]));
  };
  return byte(0) | (byte(1) << 8) | (byte(2) << 16) | (byte(3) << 24);
}

float read_f32(const std::string &blob, std::uint64_t offset) {
  return std::bit_cast<float>(read_u32(blob, offset));
}

std::vector<float> read_floats(const mlx::core::array &value) {
  mlx::core::array readback =
      value.dtype() == mlx::core::float32
          ? mlx::core::contiguous(value)
          : mlx::core::astype(value, mlx::core::float32);
  mlx::core::eval(readback);
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

void require_close(const std::string &label, const std::vector<float> &actual,
                   const std::vector<float> &expected) {
  constexpr double atol = 1e-4;
  constexpr double rtol = 1e-4;
  if (actual.size() != expected.size()) {
    std::fprintf(stderr, "FAIL: %s size %zu != %zu\n", label.c_str(),
                 actual.size(), expected.size());
    ++edgellm::test::failures;
    return;
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
    if (diff > atol + rtol * std::fabs(expected[i])) {
      std::fprintf(stderr, "FAIL: %s[%zu] actual=%g expected=%g\n",
                   label.c_str(), i, static_cast<double>(actual[i]),
                   static_cast<double>(expected[i]));
      ++edgellm::test::failures;
      return;
    }
  }
}

} // namespace

int main() {
  const std::string manifest =
      edgellm::test::read_file("fixtures/manifests/tiny-gqa.json");
  auto spec = edgellm::parse_model_spec(manifest, edgellm::Limits{});
  if (!spec) {
    std::fprintf(stderr, "FAIL: parse_model_spec: %s\n",
                 std::string(spec.error().context()).c_str());
    return 1;
  }

  json index;
  try {
    index = json::parse(
        edgellm::test::read_file("fixtures/tiny-gqa/weights/index.json"));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: index.json: %s\n", error.what());
    return 1;
  }
  const std::string blob =
      edgellm::test::read_file("fixtures/tiny-gqa/weights/tensors.bin");

  std::unordered_map<std::string, TensorEntry> entries;
  for (const auto &tensor : index.at("tensors")) {
    TensorEntry entry;
    entry.shape = tensor.at("shape").get<std::vector<std::uint64_t>>();
    entry.offset_bytes = tensor.at("offset_bytes").get<std::uint64_t>();
    entry.nbytes = tensor.at("nbytes").get<std::uint64_t>();
    entries.emplace(tensor.at("name").get<std::string>(), std::move(entry));
  }

  const std::string base = "model.layers.0.self_attn.q_proj";
  const TensorEntry &weight = entries.at(base + ".weight");
  const TensorEntry &scales = entries.at(base + ".scales");
  const TensorEntry &biases = entries.at(base + ".biases");

  const std::uint32_t rows = static_cast<std::uint32_t>(weight.shape[0]);
  const std::uint32_t packed_cols = static_cast<std::uint32_t>(weight.shape[1]);
  const std::uint32_t values_per_word = 32 / spec.value().quantization.bits;
  const std::uint32_t cols = packed_cols * values_per_word;

  // cpuref reference: dequantize the packed words then multiply.
  PackedMatrix packed;
  packed.rows = rows;
  packed.cols = cols;
  packed.group_size = spec.value().quantization.group_size;
  packed.bits = spec.value().quantization.bits;
  packed.words.resize(weight.nbytes / 4);
  for (std::size_t i = 0; i < packed.words.size(); ++i) {
    packed.words[i] = read_u32(blob, weight.offset_bytes + i * 4);
  }
  packed.scales.resize(scales.nbytes / 4);
  for (std::size_t i = 0; i < packed.scales.size(); ++i) {
    packed.scales[i] = read_f32(blob, scales.offset_bytes + i * 4);
  }
  packed.biases.resize(biases.nbytes / 4);
  for (std::size_t i = 0; i < packed.biases.size(); ++i) {
    packed.biases[i] = read_f32(blob, biases.offset_bytes + i * 4);
  }
  auto dense = edgellm::cpuref::affine_unpack(packed);
  if (!dense) {
    std::fprintf(stderr, "FAIL: affine_unpack: %s\n",
                 std::string(dense.error().context()).c_str());
    return 1;
  }

  // MLX QuantizedLinear from the same raw bytes.
  mlx::core::Shape w_shape;
  for (const std::uint64_t dim : weight.shape) {
    w_shape.push_back(static_cast<int>(dim));
  }
  mlx::core::array w(packed.words.data(), w_shape, mlx::core::uint32);
  mlx::core::array s(
      packed.scales.data(),
      {static_cast<int>(rows), static_cast<int>(scales.shape[1])},
      mlx::core::float32);
  mlx::core::array b(
      packed.biases.data(),
      {static_cast<int>(rows), static_cast<int>(biases.shape[1])},
      mlx::core::float32);
  auto quant =
      edgellm::mlx_backend::AffineConfig::from(spec.value().quantization);
  if (!quant) {
    std::fprintf(stderr, "FAIL: AffineConfig::from: %s\n",
                 std::string(quant.error().context()).c_str());
    return 1;
  }
  edgellm::mlx_backend::QuantizedLinear linear{std::move(w), std::move(s),
                                               std::move(b), quant.value()};

  // Deterministic input row of length `cols`.
  std::vector<float> x(cols);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5F;
  }
  auto expected = edgellm::cpuref::linear(x, dense.value());
  if (!expected) {
    std::fprintf(stderr, "FAIL: linear reference: %s\n",
                 std::string(expected.error().context()).c_str());
    return 1;
  }

  mlx::core::array xa(x.data(), {1, static_cast<int>(cols)},
                      mlx::core::float32);
  mlx::core::array ya = linear.apply(xa);
  const std::vector<float> actual = read_floats(ya);

  require_close("q_proj", actual, expected.value());

  if (edgellm::test::failures == 0) {
    std::printf("mlx_linear: pass\n");
    return 0;
  }
  std::fprintf(stderr, "mlx_linear: %d failures\n", edgellm::test::failures);
  return 1;
}

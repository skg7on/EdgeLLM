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

#include "ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

namespace edgellm::cpuref {
namespace {

[[nodiscard]] Result<std::vector<float>> invalid(std::string_view what) {
  return edgellm::fail<std::vector<float>>(
      Error(StatusCode::invalid_argument, std::string(what)));
}

} // namespace

Result<std::vector<float>> linear(std::span<const float> x,
                                  const DenseMatrix &w) {
  const auto expected = checked_element_count(w.rows, w.cols);
  if (!expected) {
    return edgellm::fail<std::vector<float>>(expected.error());
  }
  if (x.size() != w.cols) {
    return invalid("linear: input length must match matrix columns");
  }
  if (w.data.size() != expected.value()) {
    return invalid("linear: weight storage does not match matrix shape");
  }
  std::vector<float> out(w.rows);
  for (std::uint32_t row = 0; row < w.rows; ++row) {
    const std::size_t offset = static_cast<std::size_t>(row) * w.cols;
    double sum = 0.0;
    for (std::size_t col = 0; col < x.size(); ++col) {
      sum += static_cast<double>(x[col]) *
             static_cast<double>(w.data[offset + col]);
    }
    out[row] = f32(sum);
  }
  return edgellm::ok(std::move(out));
}

Result<std::vector<float>> rms_norm(std::span<const float> x,
                                    std::span<const float> weight, float eps) {
  if (x.empty() || x.size() != weight.size()) {
    return invalid(
        "rms_norm: input and weight must have matching, nonzero lengths");
  }
  double sum_of_squares = 0.0;
  for (const float value : x) {
    const double wide = static_cast<double>(value);
    sum_of_squares += wide * wide;
  }
  const double mean_square = sum_of_squares / static_cast<double>(x.size());
  const double inverse =
      1.0 / std::sqrt(mean_square + static_cast<double>(eps));
  std::vector<float> out(x.size());
  for (std::size_t col = 0; col < x.size(); ++col) {
    out[col] = f32(static_cast<double>(x[col]) * inverse *
                   static_cast<double>(weight[col]));
  }
  return edgellm::ok(std::move(out));
}

std::vector<float> rope(std::span<const float> x, std::uint32_t position,
                        double theta) {
  std::vector<float> out(x.size(), 0.0f);
  const std::size_t head_dim = x.size();
  const std::size_t pairs = head_dim / 2;
  for (std::size_t index = 0; index < pairs; ++index) {
    const double exponent =
        2.0 * static_cast<double>(index) / static_cast<double>(head_dim);
    const double inverse_frequency = 1.0 / std::pow(theta, exponent);
    const double angle = static_cast<double>(position) * inverse_frequency;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double even = static_cast<double>(x[2 * index]);
    const double odd = static_cast<double>(x[2 * index + 1]);
    out[2 * index] = f32(even * cosine - odd * sine);
    out[2 * index + 1] = f32(even * sine + odd * cosine);
  }
  return out;
}

std::vector<float> softmax(std::span<const float> scores) {
  if (scores.empty()) {
    return {};
  }
  const float highest = *std::ranges::max_element(scores);
  std::vector<double> exponentials(scores.size());
  double total = 0.0;
  for (std::size_t index = 0; index < scores.size(); ++index) {
    exponentials[index] = std::exp(static_cast<double>(scores[index]) -
                                   static_cast<double>(highest));
    total += exponentials[index];
  }
  std::vector<float> out(scores.size());
  for (std::size_t index = 0; index < scores.size(); ++index) {
    out[index] = f32(exponentials[index] / total);
  }
  return out;
}

double silu(double value) {
  if (value >= 0.0) {
    return value / (1.0 + std::exp(-value));
  }
  const double exponential = std::exp(value);
  return value * exponential / (1.0 + exponential);
}

Result<std::vector<float>>
gqa_attention(std::span<const float> q, std::span<const float> k_cache,
              std::span<const float> v_cache, std::uint32_t heads,
              std::uint32_t kv_heads, std::uint32_t head_dim,
              std::uint32_t prior_kv, std::uint32_t valid_rows) {
  if (heads == 0 || kv_heads == 0 || head_dim == 0) {
    return invalid("gqa_attention: heads, kv_heads and head_dim must be > 0");
  }
  if (heads % kv_heads != 0) {
    return invalid("gqa_attention: heads must be a multiple of kv_heads");
  }

  const std::uint64_t query_stride =
      static_cast<std::uint64_t>(heads) * head_dim;
  const std::uint64_t cache_stride =
      static_cast<std::uint64_t>(kv_heads) * head_dim;
  if (q.size() % query_stride != 0 || k_cache.size() % cache_stride != 0 ||
      v_cache.size() % cache_stride != 0) {
    return invalid("gqa_attention: buffer size does not match the head layout");
  }
  const std::uint32_t q_len =
      static_cast<std::uint32_t>(q.size() / query_stride);
  const std::uint32_t cache_len =
      static_cast<std::uint32_t>(k_cache.size() / cache_stride);
  if (v_cache.size() / cache_stride != cache_len) {
    return invalid("gqa_attention: k_cache and v_cache lengths differ");
  }
  if (cache_len < prior_kv || cache_len - prior_kv != q_len) {
    return invalid("gqa_attention: cache_len must equal prior_kv + q_len");
  }
  if (valid_rows > q_len) {
    return invalid("gqa_attention: valid_rows must not exceed q_len");
  }

  std::vector<float> out(q.size(), 0.0f);
  const std::uint32_t group = heads / kv_heads;
  const double scale = std::sqrt(static_cast<double>(head_dim));

  for (std::uint32_t token = 0; token < valid_rows; ++token) {
    const std::uint32_t allowed = prior_kv + token + 1;
    for (std::uint32_t head = 0; head < heads; ++head) {
      const std::uint32_t kv_head = head / group;
      const std::size_t query_offset =
          static_cast<std::size_t>(token) * query_stride +
          static_cast<std::size_t>(head) * head_dim;
      std::vector<float> scores(allowed);
      for (std::uint32_t key = 0; key < allowed; ++key) {
        const std::size_t key_offset =
            static_cast<std::size_t>(kv_head) * cache_len * head_dim +
            static_cast<std::size_t>(key) * head_dim;
        double dot = 0.0;
        for (std::uint32_t dim = 0; dim < head_dim; ++dim) {
          dot += static_cast<double>(q[query_offset + dim]) *
                 static_cast<double>(k_cache[key_offset + dim]);
        }
        scores[key] = f32(dot / scale);
      }
      const std::vector<float> probabilities = softmax(scores);
      for (std::uint32_t dim = 0; dim < head_dim; ++dim) {
        double value = 0.0;
        for (std::uint32_t key = 0; key < allowed; ++key) {
          const std::size_t value_offset =
              static_cast<std::size_t>(kv_head) * cache_len * head_dim +
              static_cast<std::size_t>(key) * head_dim;
          value += static_cast<double>(probabilities[key]) *
                   static_cast<double>(v_cache[value_offset + dim]);
        }
        out[query_offset + dim] = f32(value);
      }
    }
  }
  return edgellm::ok(std::move(out));
}

} // namespace edgellm::cpuref

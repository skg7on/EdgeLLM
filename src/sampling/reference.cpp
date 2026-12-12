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

#include "sampling/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace edgellm {

namespace {

Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

std::uint64_t rotl(std::uint64_t value, int shift) {
  return (value << shift) | (value >> (64 - shift));
}

std::uint64_t splitmix64(std::uint64_t &state) {
  std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

// Indices of the `count` largest values, descending; ties break by lowest index.
std::vector<std::size_t> top_indices(const std::vector<double> &values,
                                     std::size_t count) {
  std::vector<std::size_t> indices(values.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  const std::size_t keep = std::min(count, indices.size());
  std::partial_sort(
      indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(keep),
      indices.end(), [&values](std::size_t left, std::size_t right) {
        if (values[left] != values[right]) {
          return values[left] > values[right];
        }
        return left < right;
      });
  indices.resize(keep);
  return indices;
}

} // namespace

SamplingOptions SamplingOptions::greedy() noexcept {
  return SamplingOptions(/*greedy=*/true, /*temperature=*/0.0, /*top_k=*/0,
                         /*top_p=*/1.0);
}

Result<SamplingOptions> SamplingOptions::stochastic(double temperature,
                                                    std::uint32_t top_k,
                                                    double top_p) {
  if (!std::isfinite(temperature) || temperature <= 0.0) {
    return fail<SamplingOptions>(
        invalid("sampling: temperature must be finite and positive"));
  }
  if (!std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0) {
    return fail<SamplingOptions>(invalid("sampling: top_p must be in (0, 1]"));
  }
  return ok(SamplingOptions(/*greedy=*/false, temperature, top_k, top_p));
}

SamplingOptions::SamplingOptions(bool greedy, double temperature,
                                 std::uint32_t top_k, double top_p) noexcept
    : greedy_(greedy), temperature_(temperature), top_k_(top_k), top_p_(top_p) {
}

RequestRng::RequestRng(std::uint64_t seed) noexcept {
  for (std::uint64_t &word : state_) {
    word = splitmix64(seed);
  }
}

std::uint64_t RequestRng::next_u64() noexcept {
  const std::uint64_t result = rotl(state_[1] * 5, 7) * 9;
  const std::uint64_t t = state_[1] << 17;
  state_[2] ^= state_[0];
  state_[3] ^= state_[1];
  state_[1] ^= state_[2];
  state_[0] ^= state_[3];
  state_[2] ^= t;
  state_[3] = rotl(state_[3], 45);
  return result;
}

double RequestRng::next_uniform() noexcept {
  return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
}

Result<TokenId> sample(std::span<const float> logits,
                       const SamplingOptions &options, RequestRng &rng) {
  if (logits.empty()) {
    return fail<TokenId>(invalid("sampling: empty logits"));
  }

  bool any_finite = false;
  for (const float value : logits) {
    if (std::isnan(value)) {
      return fail<TokenId>(invalid("sampling: NaN logit"));
    }
    if (value > 0.0f && std::isinf(value)) {
      return fail<TokenId>(invalid("sampling: +infinity logit"));
    }
    if (std::isfinite(value)) {
      any_finite = true;
    }
  }
  if (!any_finite) {
    return fail<TokenId>(invalid("sampling: all logits are masked"));
  }

  if (options.is_greedy()) {
    TokenId best = 0;
    for (std::size_t index = 1; index < logits.size(); ++index) {
      if (logits[index] > logits[static_cast<std::size_t>(best)]) {
        best = static_cast<TokenId>(index);
      }
    }
    return ok(best);
  }

  if (options.top_k() > logits.size()) {
    return fail<TokenId>(invalid("sampling: top_k exceeds the vocabulary"));
  }

  const double inverse_temperature = 1.0 / options.temperature();
  std::vector<double> scaled(logits.size());
  for (std::size_t index = 0; index < logits.size(); ++index) {
    scaled[index] =
        std::isfinite(logits[index])
            ? static_cast<double>(logits[index]) * inverse_temperature
            : -std::numeric_limits<double>::infinity();
  }

  if (options.top_k() > 0 && options.top_k() < scaled.size()) {
    const auto kept = top_indices(scaled, options.top_k());
    std::vector<double> masked(scaled.size(),
                               -std::numeric_limits<double>::infinity());
    for (const std::size_t index : kept) {
      masked[index] = scaled[index];
    }
    scaled = std::move(masked);
  }

  const double max_value = *std::max_element(scaled.begin(), scaled.end());
  std::vector<double> probabilities(scaled.size());
  double total = 0.0;
  for (std::size_t index = 0; index < scaled.size(); ++index) {
    probabilities[index] = std::exp(scaled[index] - max_value);
    total += probabilities[index];
  }
  for (double &probability : probabilities) {
    probability /= total;
  }

  if (options.top_p() < 1.0) {
    const auto order = top_indices(probabilities, probabilities.size());
    std::vector<bool> keep(probabilities.size(), false);
    double cumulative = 0.0;
    for (const std::size_t index : order) {
      keep[index] = true;
      cumulative += probabilities[index];
      if (cumulative >= options.top_p()) {
        break;
      }
    }
    double kept_total = 0.0;
    for (std::size_t index = 0; index < probabilities.size(); ++index) {
      if (!keep[index]) {
        probabilities[index] = 0.0;
      }
      kept_total += probabilities[index];
    }
    for (double &probability : probabilities) {
      probability /= kept_total;
    }
  }

  const double draw = rng.next_uniform();
  double cumulative = 0.0;
  for (std::size_t index = 0; index < probabilities.size(); ++index) {
    cumulative += probabilities[index];
    if (draw < cumulative) {
      return ok(static_cast<TokenId>(index));
    }
  }
  return ok(static_cast<TokenId>(probabilities.size() - 1));
}

} // namespace edgellm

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

#include <cstdint>
#include <span>

#include <edgellm/types.hpp>

namespace edgellm {

// Sampling policy. A SamplingOptions that exists is already valid: greedy mode
// ignores the stochastic fields; stochastic mode requires a finite positive
// temperature, top_k == 0 (unlimited) or >= 1, and 0 < top_p <= 1.
class SamplingOptions {
public:
  static SamplingOptions greedy() noexcept;
  static Result<SamplingOptions> stochastic(double temperature,
                                            std::uint32_t top_k, double top_p);

  bool is_greedy() const noexcept { return greedy_; }
  double temperature() const noexcept { return temperature_; }
  std::uint32_t top_k() const noexcept { return top_k_; }
  double top_p() const noexcept { return top_p_; }

private:
  SamplingOptions(bool greedy, double temperature, std::uint32_t top_k,
                  double top_p) noexcept;

  bool greedy_;
  double temperature_;
  std::uint32_t top_k_;
  double top_p_;
};

// Request-local deterministic RNG: xoshiro256** seeded from one 64-bit seed via
// splitmix64. Two instances with the same seed produce the same sequence;
// different seeds produce independent streams. next_uniform() returns a double
// in [0, 1) formed from the top 53 bits of next_u64(). The seed mapping is
// pinned by tests/unit/sampler.cpp.
class RequestRng {
public:
  explicit RequestRng(std::uint64_t seed) noexcept;

  std::uint64_t next_u64() noexcept;
  double next_uniform() noexcept;

private:
  std::uint64_t state_[4];
};

// Reference CPU sampler for one logits row. Greedy selects the lowest-ID argmax.
// Stochastic applies temperature -> top-k -> softmax -> top-p -> renormalize ->
// draw. NaN or +infinity anywhere, or an all-masked (all -inf) row, is
// invalid_argument; -inf is allowed alongside finite logits.
Result<TokenId> sample(std::span<const float> logits,
                       const SamplingOptions& options, RequestRng& rng);

} // namespace edgellm

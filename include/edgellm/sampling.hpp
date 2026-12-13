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

} // namespace edgellm

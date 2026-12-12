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

// T-M1-06.sampler: the reference sampler and request-local RNG.

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <span>
#include <vector>

#include "sampling/reference.hpp"
#include "test_support.hpp"

using edgellm::RequestRng;
using edgellm::sample;
using edgellm::SamplingOptions;
using edgellm::TokenId;

namespace {

void check_greedy(std::initializer_list<float> logits, TokenId expected) {
  std::vector<float> values(logits);
  RequestRng rng(0);
  const auto result = sample(values, SamplingOptions::greedy(), rng);
  CHECK(result.has_value());
  if (result) {
    CHECK(result.value() == expected);
  }
}

} // namespace

int main() {
  // Lowest-ID tie: [2,2,1] -> 0; a distinct argmax is honoured.
  check_greedy({2.0f, 2.0f, 1.0f}, 0);
  check_greedy({1.0f, 5.0f, 3.0f}, 1);

  // Interleaving two seeded requests over equal finite logits matches each solo
  // sequence, and the two streams differ.
  {
    SamplingOptions options = SamplingOptions::stochastic(1.0, 0, 1.0).value();
    const std::vector<float> logits(4, 0.0f);
    auto solo = [&](std::uint64_t seed, int count) {
      RequestRng rng(seed);
      std::vector<TokenId> out;
      for (int i = 0; i < count; ++i) {
        out.push_back(sample(logits, options, rng).value());
      }
      return out;
    };
    const auto solo_a = solo(11, 8);
    const auto solo_b = solo(22, 8);
    CHECK(solo_a.size() == 8);
    CHECK(solo_b.size() == 8);
    CHECK(solo_a != solo_b);

    RequestRng rng_a(11);
    RequestRng rng_b(22);
    std::vector<TokenId> interleaved;
    for (int i = 0; i < 8; ++i) {
      interleaved.push_back(sample(logits, options, rng_a).value());
      interleaved.push_back(sample(logits, options, rng_b).value());
    }
    for (int i = 0; i < 8; ++i) {
      CHECK(interleaved[2 * i] == solo_a[i]);
      CHECK(interleaved[2 * i + 1] == solo_b[i]);
    }
  }

  // Input validation: empty, NaN, +inf, all-masked are errors; -inf is allowed
  // alongside finite logits.
  {
    RequestRng rng(0);
    CHECK(!sample(std::span<const float>{}, SamplingOptions::greedy(), rng));
    CHECK(!sample(std::vector<float>{NAN}, SamplingOptions::greedy(), rng));
    CHECK(
        !sample(std::vector<float>{INFINITY}, SamplingOptions::greedy(), rng));
    CHECK(!sample(std::vector<float>{-INFINITY, -INFINITY},
                  SamplingOptions::greedy(), rng));
    const auto masked = sample(std::vector<float>{-INFINITY, 0.0f},
                               SamplingOptions::greedy(), rng);
    CHECK(masked.has_value());
    if (masked) {
      CHECK(masked.value() == 1);
    }
  }

  // Options validation.
  {
    CHECK(SamplingOptions::greedy().is_greedy());
    CHECK(!SamplingOptions::stochastic(0.0, 0, 1.0));
    CHECK(!SamplingOptions::stochastic(-1.0, 0, 1.0));
    CHECK(!SamplingOptions::stochastic(NAN, 0, 1.0));
    CHECK(!SamplingOptions::stochastic(1.0, 0, 0.0));
    CHECK(!SamplingOptions::stochastic(1.0, 0, 1.5));
    CHECK(SamplingOptions::stochastic(1.0, 0, 1.0).has_value());
    CHECK(SamplingOptions::stochastic(1.0, 3, 1.0).has_value());
  }

  // RNG seed mapping is pinned: the first draw for this seed is locked.
  {
    RequestRng rng(0x9e3779b97f4a7c15ull);
    CHECK(rng.next_u64() == 0x422ea740d0977210ull);
  }

  // top-k bounds are validated against the actual vocabulary size.
  {
    const std::vector<float> logits(4, 0.0f);
    RequestRng rng(0);
    const auto unlimited = SamplingOptions::stochastic(1.0, 0, 1.0);
    CHECK(unlimited.has_value());
    if (unlimited) {
      CHECK(sample(logits, unlimited.value(), rng).has_value());
    }
    const auto exact = SamplingOptions::stochastic(1.0, 4, 1.0);
    CHECK(exact.has_value());
    if (exact) {
      CHECK(sample(logits, exact.value(), rng).has_value());
    }
    const auto oversized = SamplingOptions::stochastic(1.0, 5, 1.0);
    CHECK(oversized.has_value());
    if (oversized) {
      CHECK(!sample(logits, oversized.value(), rng));
    }
  }

  // top-p frequency sanity: softmax([0, -1.0986]) ~ [0.75, 0.25].
  {
    SamplingOptions options = SamplingOptions::stochastic(1.0, 0, 0.9).value();
    const std::vector<float> logits{0.0f, -1.0986f};
    RequestRng rng(42);
    int token0 = 0;
    for (int i = 0; i < 20000; ++i) {
      if (sample(logits, options, rng).value() == 0) {
        ++token0;
      }
    }
    CHECK(token0 > 12000 && token0 < 18000);
  }

  if (edgellm::test::failures == 0) {
    std::printf("sampler: pass\n");
    return 0;
  }
  std::fprintf(stderr, "sampler: %d failures\n", edgellm::test::failures);
  return 1;
}

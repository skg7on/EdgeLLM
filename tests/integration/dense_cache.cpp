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

// T-M1-05.dense: the DenseCache growth policy and reservation byte math stay
// within the advertised budget, growing geometrically and clamped to the
// configured context.

#include <cstdint>
#include <cstdio>
#include <vector>

#include <mlx/mlx.h>

#include "cache/dense_cache.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"

namespace {

using edgellm::LocalBudget;
using edgellm::StatusCode;
using edgellm::mlx_backend::dense_buffer_bytes;
using edgellm::mlx_backend::DenseCache;
using edgellm::mlx_backend::DenseConfig;
using edgellm::mlx_backend::next_capacity;

DenseConfig test_config() {
  DenseConfig c;
  c.max_context = 64;
  c.initial_capacity = 4;
  c.num_layers = 1;
  c.heads_kv = 2;
  c.head_dim = 8;
  c.dtype_bytes = 2; // float16
  c.growth_factor = 2.0;
  return c;
}

// The slot pair is heads_kv*head_dim*dtype_bytes*2 (K+V) per layer.
void test_growth_boundaries() {
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  CHECK(cache.value().capacity() == 4);

  // Append to exactly the initial capacity (4): no grow.
  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  auto a2 = reserve_append(cache.value(), 2, 2, budget);
  CHECK(a2.has_value());

  // Append past capacity: grow 4 -> 8 (max(5, 4*2)).
  auto a3 = reserve_append(cache.value(), 4, 1, budget);
  CHECK(a3.has_value());
  if (a3)
    CHECK(next_capacity(cfg, 4, 5) == 8);
}

void test_exact_and_one_byte_under_cap() {
  const DenseConfig cfg = test_config();
  // Budget must cover create (bytes(4)) plus the grow's reserve
  // (extra_resident = bytes(8) - bytes(4), extra_peak_temp = bytes(4)):
  //   bytes(4) + (bytes(8) - bytes(4)) + bytes(4) == bytes(8) + bytes(4).
  const std::uint64_t exact =
      dense_buffer_bytes(cfg, 8) + dense_buffer_bytes(cfg, 4);

  {
    LocalBudget exact_budget(exact);
    auto cache = DenseCache::create(cfg, exact_budget); // charges bytes(4)
    CHECK(cache.has_value());
    if (!cache)
      return;
    // Reserve a 5-slot append (grows 4 -> 8) against the exact remaining cap.
    auto append = reserve_append(cache.value(), 0, 5, exact_budget);
    CHECK(append.has_value());
  }
  {
    LocalBudget one_under(exact - 1);
    auto cache = DenseCache::create(cfg, one_under);
    CHECK(cache.has_value());
    if (!cache)
      return;
    auto append = reserve_append(cache.value(), 0, 5, one_under);
    CHECK(!append.has_value());
    if (!append)
      CHECK(append.error().code() == StatusCode::resource_exhausted);
  }
}

} // namespace

int main() {
  test_growth_boundaries();
  test_exact_and_one_byte_under_cap();
  if (edgellm::test::failures == 0) {
    std::printf("dense_cache: pass\n");
    return 0;
  }
  std::fprintf(stderr, "dense_cache: %d failures\n", edgellm::test::failures);
  return 1;
}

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
#include <string_view>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include "cache/dense_cache.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"

namespace {

using edgellm::LocalBudget;
using edgellm::StatusCode;
using edgellm::mlx_backend::commit_step;
using edgellm::mlx_backend::dense_buffer_bytes;
using edgellm::mlx_backend::DenseCache;
using edgellm::mlx_backend::DenseConfig;
using edgellm::mlx_backend::next_capacity;
using edgellm::mlx_backend::reserve_append;

DenseConfig test_config() {
  DenseConfig c;
  c.max_context = 64;
  c.initial_capacity = 4;
  c.num_layers = 1;
  c.heads_kv = 2;
  c.head_dim = 8;
  c.kv_dtype = edgellm::DType::float16;
  c.growth_factor = 2.0;
  return c;
}

// M1.05 is single-request with one command in flight, so each scenario uses a
// fresh cache and a single reservation (publish and sequential appends belong
// to Task 3).
void test_growth_boundaries() {
  const DenseConfig cfg = test_config();

  // Filling exactly the initial capacity does not grow: no resident delta.
  {
    LocalBudget budget(1ull << 30);
    auto cache = DenseCache::create(cfg, budget);
    CHECK(cache.has_value());
    if (!cache)
      return;
    CHECK(cache.value().capacity() == 4);
    auto append = reserve_append(cache.value(), 0, 4, budget);
    CHECK(append.has_value());
    if (append)
      CHECK(append.value().estimate().extra_resident_bytes == 0);
    CHECK(cache.value().capacity() == 4); // not grown until publish
  }

  // One slot past capacity: grow 4 -> 8 (max(5, 4*2)).
  {
    LocalBudget budget(1ull << 30);
    auto cache = DenseCache::create(cfg, budget);
    CHECK(cache.has_value());
    if (!cache)
      return;
    auto append = reserve_append(cache.value(), 0, 5, budget);
    CHECK(append.has_value());
    if (append)
      CHECK(append.value().estimate().extra_resident_bytes ==
            dense_buffer_bytes(cfg, 8) - dense_buffer_bytes(cfg, 4));
    CHECK(next_capacity(cfg, 4, 5) == 8);
    CHECK(cache.value().capacity() == 4);
  }

  // Needed length above the geometric step: grow 4 -> 9 (max(8, 9)).
  {
    LocalBudget budget(1ull << 30);
    auto cache = DenseCache::create(cfg, budget);
    CHECK(cache.has_value());
    if (!cache)
      return;
    auto append = reserve_append(cache.value(), 0, 9, budget);
    CHECK(append.has_value());
    if (append)
      CHECK(append.value().estimate().extra_resident_bytes ==
            dense_buffer_bytes(cfg, 9) - dense_buffer_bytes(cfg, 4));
    CHECK(next_capacity(cfg, 4, 9) == 9);
    CHECK(cache.value().capacity() == 4);
  }
}

void test_exact_and_one_byte_under_cap() {
  const DenseConfig cfg = test_config();
  // Budget must cover create (bytes(4)) plus the grow's reserve:
  //   extra_resident = bytes(8) - bytes(4),
  //   extra_peak_temp = bytes(4) old/replacement copy + bytes(5) candidates.
  // Total peak = bytes(8) + bytes(4) + bytes(5).
  const std::uint64_t exact = dense_buffer_bytes(cfg, 8) +
                              dense_buffer_bytes(cfg, 4) +
                              dense_buffer_bytes(cfg, 5);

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

// One layer, float16, initial_capacity=4, so two 2-token appends fill it and a
// third grows it. Incremental candidates are [1,2,Q,8] float16.
std::vector<mlx::core::array> ones_kv(std::uint32_t q, float value) {
  std::vector<float> data(2u * q * 8u, value);
  const int queries = static_cast<int>(q);
  return {
      mlx::core::array(data.data(), {1, 2, queries, 8}, mlx::core::float16)};
}

// float32 candidates, to exercise dtype rejection against a float16 cache.
std::vector<mlx::core::array> ones_kv_f32(std::uint32_t q, float value) {
  std::vector<float> data(2u * q * 8u, value);
  const int queries = static_cast<int>(q);
  return {
      mlx::core::array(data.data(), {1, 2, queries, 8}, mlx::core::float32)};
}

// Read the committed K/V slice back as float32 scalars. The committed prefix is
// contiguous over positions, so min/max over the slice prove the candidate
// values and the retained old prefix landed where publish promises.
std::pair<float, float> slice_min_max(const mlx::core::array &slice) {
  const mlx::core::array f32 = mlx::core::astype(slice, mlx::core::float32);
  return {mlx::core::min(f32).item<float>(), mlx::core::max(f32).item<float>()};
}

void test_publish_advances_committed() {
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (!a1)
    return;
  a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
  CHECK(a1.value().publish().has_value());
  CHECK(cache.value().committed_kv() == 2);
  CHECK(cache.value().capacity() == 4);
  {
    const auto k = slice_min_max(cache.value().committed_k()[0]);
    const auto v = slice_min_max(cache.value().committed_v()[0]);
    CHECK(k.first == 1.0f && k.second == 1.0f);
    CHECK(v.first == 2.0f && v.second == 2.0f);
  }

  auto a2 = reserve_append(cache.value(), 2, 2, budget);
  CHECK(a2.has_value());
  if (!a2)
    return;
  a2.value().attach_candidates(ones_kv(2, 3.0f), ones_kv(2, 4.0f));
  CHECK(a2.value().publish().has_value());
  CHECK(cache.value().committed_kv() == 4);
  {
    // The new candidates [3,3] concatenate onto the retained prefix [1,1].
    const auto k = slice_min_max(cache.value().committed_k()[0]);
    CHECK(k.first == 1.0f && k.second == 3.0f);
  }

  auto a3 = reserve_append(cache.value(), 4, 1, budget); // grows 4 -> 8
  CHECK(a3.has_value());
  if (!a3)
    return;
  a3.value().attach_candidates(ones_kv(1, 5.0f), ones_kv(1, 6.0f));
  CHECK(a3.value().publish().has_value());
  CHECK(cache.value().committed_kv() == 5);
  CHECK(cache.value().capacity() == 8);
  CHECK(cache.value().bytes_moved() > 0); // the prefix copy is recorded
  {
    // All three appends survive the growth copy; the padded headroom is not
    // part of the committed prefix.
    const auto k = slice_min_max(cache.value().committed_k()[0]);
    const auto v = slice_min_max(cache.value().committed_v()[0]);
    CHECK(k.first == 1.0f && k.second == 5.0f);
    CHECK(v.first == 2.0f && v.second == 6.0f);
  }
}

void test_delayed_completion_keeps_old_roots() {
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (!a1)
    return;
  a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
  // No publish yet: the old (empty) roots are still retained, the write range
  // is reserved, and committed_kv has not advanced.
  CHECK(cache.value().committed_kv() == 0);
  CHECK(a1.value().write_begin() == 0 && a1.value().write_end() == 2);
  // A delayed fence does not change the committed prefix.
  mlx::core::synchronize();
  CHECK(cache.value().committed_kv() == 0);
  CHECK(a1.value().publish().has_value());
  CHECK(cache.value().committed_kv() == 2);
}

void test_forced_failure_aborts_and_preserves_state() {
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (!a1)
    return;
  a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
  a1.value().abort();
  // Old state preserved: nothing committed, capacity unchanged.
  CHECK(cache.value().committed_kv() == 0);
  CHECK(cache.value().capacity() == 4);
}

void test_commit_step_advances_cursor() {
  using edgellm::CompletedStep;
  using edgellm::Sequence;

  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;

  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  // 2/2/1 prefill, then decode, driving both the cache and the cursor together.
  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (a1) {
    a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 1.0f));
    CHECK(commit_step(seq.value(), std::move(a1.value()),
                      CompletedStep{2, false, false})
              .has_value());
  }
  CHECK(seq.value().cursor().committed_kv == 2);

  auto a2 = reserve_append(cache.value(), 2, 2, budget);
  CHECK(a2.has_value());
  if (a2) {
    a2.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 1.0f));
    CHECK(commit_step(seq.value(), std::move(a2.value()),
                      CompletedStep{2, false, false})
              .has_value());
  }
  auto a3 = reserve_append(cache.value(), 4, 1, budget);
  CHECK(a3.has_value());
  if (a3) {
    a3.value().attach_candidates(ones_kv(1, 1.0f), ones_kv(1, 1.0f));
    CHECK(commit_step(seq.value(), std::move(a3.value()),
                      CompletedStep{1, true, false})
              .has_value());
  }
  // (committed, history, emitted) == (5, 6, 1).
  CHECK(seq.value().cursor().committed_kv == 5);
  CHECK(seq.value().cursor().history_len == 6);
  CHECK(seq.value().cursor().emitted == 1);
}

void test_rejected_candidates_preserve_state() {
  using edgellm::CompletedStep;
  using edgellm::Sequence;
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  // A wrong-dtype candidate is rejected before any state changes.
  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (a1) {
    a1.value().attach_candidates(ones_kv_f32(2, 1.0f), ones_kv_f32(2, 2.0f));
    CHECK(!commit_step(seq.value(), std::move(a1.value()),
                       CompletedStep{2, false, false})
               .has_value());
  }
  CHECK(cache.value().committed_kv() == 0);
  CHECK(seq.value().cursor().committed_kv == 0);

  // A valid retry at the same position succeeds.
  auto a2 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a2.has_value());
  if (a2) {
    a2.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
    CHECK(commit_step(seq.value(), std::move(a2.value()),
                      CompletedStep{2, false, false})
              .has_value());
  }
  CHECK(cache.value().committed_kv() == 2);
  CHECK(seq.value().cursor().committed_kv == 2);
}

void test_commit_step_rejects_mismatched_step() {
  using edgellm::CompletedStep;
  using edgellm::Sequence;
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  // A step whose query count differs from the append's write range is rejected.
  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (a1) {
    a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
    CHECK(!commit_step(seq.value(), std::move(a1.value()),
                       CompletedStep{1, false, false})
               .has_value());
  }
  CHECK(cache.value().committed_kv() == 0);
  CHECK(seq.value().cursor().committed_kv == 0);
}

void test_overflowing_product_rejected() {
  // Every factor fits in an int32 shape axis, but the combined byte product
  // overflows uint64. create must reject before allocating or reserving.
  DenseConfig cfg;
  cfg.max_context = 1u << 20;
  cfg.initial_capacity = 1u << 20;
  cfg.num_layers = 1u << 20;
  cfg.heads_kv = 1u << 20;
  cfg.head_dim = 1u << 20;
  cfg.kv_dtype = edgellm::DType::float16;
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(!cache.has_value());
  if (!cache)
    CHECK(cache.error().code() == StatusCode::resource_exhausted);
  CHECK(budget.charged_resident_bytes() == 0);
}

void test_dimension_exceeds_shape_range() {
  // A head count above int32 cannot be lowered to an MLX shape axis.
  DenseConfig cfg = test_config();
  cfg.heads_kv = 0x80000000u; // 2^31 > INT_MAX
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(!cache.has_value());
  if (!cache)
    CHECK(cache.error().code() == StatusCode::invalid_argument);
  CHECK(budget.charged_resident_bytes() == 0);
}

void test_stale_append_rejected() {
  const DenseConfig cfg = test_config();
  LocalBudget budget(1ull << 30);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  // Reserve two appends at the same start before either publishes.
  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  auto a2 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value() && a2.has_value());
  if (!a1 || !a2)
    return;

  a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
  CHECK(a1.value().publish().has_value());
  CHECK(cache.value().committed_kv() == 2);

  // The second append is now stale: its start no longer matches the committed
  // prefix, so publish rejects it without touching the cache.
  a2.value().attach_candidates(ones_kv(2, 3.0f), ones_kv(2, 4.0f));
  CHECK(!a2.value().publish().has_value());
  a2.value().abort();

  CHECK(cache.value().committed_kv() == 2);
  CHECK(cache.value().capacity() == 4);
  const auto k = slice_min_max(cache.value().committed_k()[0]);
  CHECK(k.first == 1.0f && k.second == 1.0f);
}

// M1.09 Task 5: full-size FP16 KV geometry, 128 -> 256 growth peak, rejection
// at exact peak minus one byte, abort rollback and retained-root charging.
std::vector<mlx::core::array> zero_layer_kv(std::uint32_t layers,
                                            std::uint32_t heads,
                                            std::uint32_t queries,
                                            std::uint32_t dim) {
  std::vector<mlx::core::array> result;
  result.reserve(layers);
  for (std::uint32_t layer = 0; layer < layers; ++layer) {
    result.push_back(
        mlx::core::zeros({1, static_cast<int>(heads), static_cast<int>(queries),
                          static_cast<int>(dim)},
                         mlx::core::float16));
  }
  return result;
}

void test_real_geometry_growth_bounds() {
  DenseConfig cfg;
  cfg.max_context = 2048;
  cfg.initial_capacity = 128;
  cfg.num_layers = 28;
  cfg.heads_kv = 2;
  cfg.head_dim = 128;
  cfg.kv_dtype = edgellm::DType::float16;
  cfg.growth_factor = 2.0;
  CHECK(dense_buffer_bytes(cfg, 1) == 28672);
  CHECK(dense_buffer_bytes(cfg, 128) == 3670016);
  CHECK(dense_buffer_bytes(cfg, 256) == 7340032);

  const std::uint64_t b128 = dense_buffer_bytes(cfg, 128);
  const std::uint64_t b256 = dense_buffer_bytes(cfg, 256);
  const std::uint64_t b1 = dense_buffer_bytes(cfg, 1);
  const std::uint64_t exact_peak = b256 + b128 + b1;

  // Fresh cache at exact combined peak: fill capacity 128, then grow to 256.
  {
    LocalBudget budget(exact_peak);
    auto cache = DenseCache::create(cfg, budget);
    CHECK(cache.has_value());
    if (!cache)
      return;
    CHECK(budget.charged_resident_bytes() == b128);
    auto fill = reserve_append(cache.value(), 0, 128, budget);
    CHECK(fill.has_value());
    if (!fill)
      return;
    CHECK(fill.value().estimate().extra_resident_bytes == 0);
    CHECK(fill.value().estimate().extra_peak_temp_bytes == 2 * b128);
    fill.value().attach_candidates(zero_layer_kv(28, 2, 128, 128),
                                   zero_layer_kv(28, 2, 128, 128));
    CHECK(fill.value().publish().has_value());
    CHECK(cache.value().committed_kv() == 128);
    CHECK(cache.value().capacity() == 128);
    CHECK(budget.charged_resident_bytes() == b128);
    CHECK(budget.reserved_peak_bytes() == 0);
    CHECK(budget.peak_charge_bytes() == 3 * b128);

    auto grow = reserve_append(cache.value(), 128, 1, budget);
    CHECK(grow.has_value());
    if (!grow)
      return;
    CHECK(grow.value().estimate().extra_resident_bytes == b256 - b128);
    CHECK(grow.value().estimate().extra_peak_temp_bytes == b128 + b1);
    // Old allocation remains charged until publish retires it: charged
    // resident is the replacement capacity and the old root is the peak temp.
    CHECK(budget.charged_resident_bytes() == b256);
    CHECK(budget.reserved_peak_bytes() == b128 + b1);
    CHECK(budget.charged_resident_bytes() + budget.reserved_peak_bytes() ==
          exact_peak);
    CHECK(cache.value().capacity() == 128);
    CHECK(cache.value().committed_kv() == 128);
    grow.value().attach_candidates(zero_layer_kv(28, 2, 1, 128),
                                   zero_layer_kv(28, 2, 1, 128));
    CHECK(grow.value().publish().has_value());
    CHECK(cache.value().capacity() == 256);
    CHECK(cache.value().committed_kv() == 129);
    CHECK(budget.charged_resident_bytes() == b256);
    CHECK(budget.reserved_peak_bytes() == 0);
    CHECK(budget.peak_charge_bytes() == exact_peak);
    const auto kdtypes = cache.value().k_buffer_dtypes();
    const auto vdtypes = cache.value().v_buffer_dtypes();
    CHECK(kdtypes.size() == 28 && vdtypes.size() == 28);
    for (const auto dtype : kdtypes) {
      CHECK(dtype == mlx::core::float16);
    }
    for (const auto dtype : vdtypes) {
      CHECK(dtype == mlx::core::float16);
    }
    CHECK(cache.value().all_buffers_available());
  }

  // One byte below exact peak: fill succeeds, growth rejects and preserves the
  // prior state and resident charges.
  {
    LocalBudget budget(exact_peak - 1);
    auto cache = DenseCache::create(cfg, budget);
    CHECK(cache.has_value());
    if (!cache)
      return;
    auto fill = reserve_append(cache.value(), 0, 128, budget);
    CHECK(fill.has_value());
    if (!fill)
      return;
    fill.value().attach_candidates(zero_layer_kv(28, 2, 128, 128),
                                   zero_layer_kv(28, 2, 128, 128));
    CHECK(fill.value().publish().has_value());
    auto grow = reserve_append(cache.value(), 128, 1, budget);
    CHECK(!grow.has_value());
    if (!grow) {
      CHECK(grow.error().code() == StatusCode::resource_exhausted);
    }
    CHECK(cache.value().committed_kv() == 128);
    CHECK(cache.value().capacity() == 128);
    CHECK(budget.charged_resident_bytes() == b128);
    CHECK(budget.reserved_peak_bytes() == 0);
  }

  // Abort a growth reservation after reservation: the resident delta and peak
  // both release and the old capacity remains charged.
  {
    LocalBudget budget(exact_peak);
    auto cache = DenseCache::create(cfg, budget);
    CHECK(cache.has_value());
    if (!cache)
      return;
    auto fill = reserve_append(cache.value(), 0, 128, budget);
    CHECK(fill.has_value());
    if (!fill)
      return;
    fill.value().attach_candidates(zero_layer_kv(28, 2, 128, 128),
                                   zero_layer_kv(28, 2, 128, 128));
    CHECK(fill.value().publish().has_value());
    auto grow = reserve_append(cache.value(), 128, 1, budget);
    CHECK(grow.has_value());
    if (!grow)
      return;
    CHECK(budget.charged_resident_bytes() == b256);
    grow.value().attach_candidates(zero_layer_kv(28, 2, 1, 128),
                                   zero_layer_kv(28, 2, 1, 128));
    grow.value().abort();
    CHECK(budget.charged_resident_bytes() == b128);
    CHECK(budget.reserved_peak_bytes() == 0);
    CHECK(cache.value().capacity() == 128);
    CHECK(cache.value().committed_kv() == 128);
  }
}

// Evidence instrumentation (M1.05 Task 4): drive a capacity-4 cache through
// appends 0->2->4 and a grow 4->8 to committed=5, then print the measured copy
// bytes and the LocalBudget demand sampled at the in-flight grow peak (the
// moment both the new resident buffer and the retained old buffer coexist).
// This runs only with --report; the default no-argument run above is unchanged.
void report_growth() {
  const DenseConfig cfg = test_config();
  const std::uint64_t exact =
      dense_buffer_bytes(cfg, 8) + dense_buffer_bytes(cfg, 4);
  LocalBudget budget(exact);
  auto cache = DenseCache::create(cfg, budget);
  CHECK(cache.has_value());
  if (!cache)
    return;

  auto a1 = reserve_append(cache.value(), 0, 2, budget);
  CHECK(a1.has_value());
  if (!a1)
    return;
  a1.value().attach_candidates(ones_kv(2, 1.0f), ones_kv(2, 2.0f));
  CHECK(a1.value().publish().has_value());

  auto a2 = reserve_append(cache.value(), 2, 2, budget);
  CHECK(a2.has_value());
  if (!a2)
    return;
  a2.value().attach_candidates(ones_kv(2, 3.0f), ones_kv(2, 4.0f));
  CHECK(a2.value().publish().has_value());

  // Grow 4 -> 8; sample the budget while the reservation is in flight.
  auto a3 = reserve_append(cache.value(), 4, 1, budget);
  CHECK(a3.has_value());
  if (!a3)
    return;
  const std::uint64_t charged = budget.charged_resident_bytes();
  const std::uint64_t peak = budget.reserved_peak_bytes();
  a3.value().attach_candidates(ones_kv(1, 5.0f), ones_kv(1, 6.0f));
  CHECK(a3.value().publish().has_value());
  CHECK(cache.value().committed_kv() == 5);
  CHECK(cache.value().capacity() == 8);

  std::printf("bytes_moved=%llu\n",
              static_cast<unsigned long long>(cache.value().bytes_moved()));
  std::printf("final_capacity=%u\n", cache.value().capacity());
  std::printf("charged_resident_bytes=%llu\n",
              static_cast<unsigned long long>(charged));
  std::printf("reserved_peak_bytes=%llu\n",
              static_cast<unsigned long long>(peak));
}

} // namespace

int main(int argc, char **argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--report") {
      report_growth();
      if (edgellm::test::failures == 0)
        return 0;
      std::fprintf(stderr, "dense_cache report: %d failures\n",
                   edgellm::test::failures);
      return 1;
    }
  }
  test_growth_boundaries();
  test_exact_and_one_byte_under_cap();
  test_publish_advances_committed();
  test_delayed_completion_keeps_old_roots();
  test_forced_failure_aborts_and_preserves_state();
  test_commit_step_advances_cursor();
  test_rejected_candidates_preserve_state();
  test_commit_step_rejects_mismatched_step();
  test_overflowing_product_rejected();
  test_dimension_exceeds_shape_range();
  test_stale_append_rejected();
  test_real_geometry_growth_bounds();
  if (edgellm::test::failures == 0) {
    std::printf("dense_cache: pass\n");
    return 0;
  }
  std::fprintf(stderr, "dense_cache: %d failures\n", edgellm::test::failures);
  return 1;
}

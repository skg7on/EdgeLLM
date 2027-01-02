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
#include <vector>

#include <mlx/mlx.h>

#include "model/spec.hpp"
#include "state/local_budget.hpp"
#include "state/sequence_cursor.hpp"

namespace edgellm::mlx_backend {

struct DenseConfig {
  std::uint32_t max_context = 0;      // growth clamp
  std::uint32_t initial_capacity = 0; // slots at construction
  std::uint32_t num_layers = 0;
  std::uint32_t heads_kv = 0;
  std::uint32_t head_dim = 0;
  DType kv_dtype = DType::float16; // FP16/BF16/FP32 KV element type
  double growth_factor = 2.0;      // bounded geometric growth step
};

// Total bytes for all layers' K+V at `slots` positions.
std::uint64_t dense_buffer_bytes(const DenseConfig &config,
                                 std::uint32_t slots);

// Checked total bytes for all layers' K+V at `slots` positions: rejects an
// unsupported KV dtype, an unrepresentable MLX shape dimension or an overflow.
[[nodiscard]] Result<std::uint64_t>
checked_dense_bytes(const DenseConfig &config, std::uint32_t slots);

// Next capacity for a needed length, grown geometrically and clamped to
// max_context. Precondition: needed > capacity.
std::uint32_t next_capacity(const DenseConfig &config, std::uint32_t capacity,
                            std::uint32_t needed);

class DenseAppend;

class DenseCache {
public:
  DenseCache(DenseCache &&) noexcept;
  DenseCache &operator=(DenseCache &&) noexcept;
  DenseCache(const DenseCache &) = delete;
  DenseCache &operator=(const DenseCache &) = delete;
  ~DenseCache();

  static Result<DenseCache> create(const DenseConfig &config,
                                   LocalBudget &budget);

  std::uint32_t committed_kv() const noexcept { return committed_; }
  std::uint32_t capacity() const noexcept { return capacity_; }
  std::uint64_t bytes_moved() const noexcept { return bytes_moved_; }

  // Committed-prefix K/V slices [1,Hkv,committed,D] per layer (M1.06 assembles
  // an MlxPast from these).
  std::vector<mlx::core::array> committed_k() const;
  std::vector<mlx::core::array> committed_v() const;

  // Actual resident buffer dtypes per layer after each commit, used to prove
  // the physical KV dtype independently of the upstream config declaration.
  std::vector<mlx::core::Dtype> k_buffer_dtypes() const;
  std::vector<mlx::core::Dtype> v_buffer_dtypes() const;

  // True when every resident K/V buffer root reports materialized completion.
  bool all_buffers_available() const;

private:
  friend Result<DenseAppend> reserve_append(DenseCache &, std::uint32_t,
                                            std::uint32_t, LocalBudget &);
  friend class DenseAppend;
  DenseCache(DenseConfig config, std::uint32_t capacity,
             std::vector<mlx::core::array> k, std::vector<mlx::core::array> v,
             LocalBudget *budget);

  DenseConfig config_;
  std::uint32_t capacity_ = 0;
  std::uint32_t committed_ = 0;
  std::uint64_t bytes_moved_ = 0;
  std::vector<mlx::core::array> k_buffers_;
  std::vector<mlx::core::array> v_buffers_;
  LocalBudget *budget_ = nullptr; // release the resident charge on destruction
};

// A move-only in-flight reservation. Holds the old roots (retained through the
// fence), the private write range [write_begin, write_end), and the estimate.
class DenseAppend {
public:
  DenseAppend(DenseAppend &&) noexcept;
  DenseAppend &operator=(DenseAppend &&) noexcept;
  DenseAppend(const DenseAppend &) = delete;
  DenseAppend &operator=(const DenseAppend &) = delete;
  ~DenseAppend(); // aborts (releases the reservation) if not consumed

  std::uint32_t write_begin() const noexcept { return write_begin_; }
  std::uint32_t write_end() const noexcept { return write_end_; }
  const MemoryEstimate &estimate() const noexcept { return estimate_; }

  // Attach the incremental new tokens [1,Hkv,Q,D] before the fence.
  void attach_candidates(std::vector<mlx::core::array> k_new,
                         std::vector<mlx::core::array> v_new);
  Result<void> publish(); // commit candidates into the cache after the fence
  void abort();           // keep old state, release the reservation

private:
  friend Result<DenseAppend> reserve_append(DenseCache &, std::uint32_t,
                                            std::uint32_t, LocalBudget &);
  DenseAppend(DenseCache *cache, std::uint32_t write_begin,
              std::uint32_t write_end, std::uint32_t new_capacity,
              MemoryEstimate estimate, LocalBudget *budget);

  DenseCache *cache_ = nullptr;
  std::uint32_t write_begin_ = 0;
  std::uint32_t write_end_ = 0;
  std::uint32_t new_capacity_ = 0;
  MemoryEstimate estimate_;
  LocalBudget *budget_ = nullptr;
  std::vector<mlx::core::array> old_k_; // retained through the fence
  std::vector<mlx::core::array> old_v_;
  std::vector<mlx::core::array> cand_k_; // incremental new tokens
  std::vector<mlx::core::array> cand_v_;
  bool consumed_ = false;
};

Result<DenseAppend> reserve_append(DenseCache &cache, std::uint32_t prior_kv,
                                   std::uint32_t query_count,
                                   LocalBudget &budget);

// Glue (Task 3): publish the append into the cache, then advance the cursor.
Result<void> commit_step(Sequence &sequence, DenseAppend &&append,
                         const CompletedStep &step);

} // namespace edgellm::mlx_backend

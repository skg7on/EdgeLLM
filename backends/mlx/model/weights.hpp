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
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <mlx/mlx.h>

#include <edgellm/types.hpp>

#include "state/local_budget.hpp"
#include "weights/weight_manifest.hpp"

namespace edgellm {

// Owns the MLX arrays bound to a validated checkpoint. Arrays are keyed by the
// stored tensor name; a tied alias resolves to the embedding array so the
// shared storage is charged exactly once. The arrays are materialized before
// publication; the destructor drains and releases the budget charge.
class MlxWeights {
public:
  MlxWeights(const MlxWeights &) = delete;
  MlxWeights &operator=(const MlxWeights &) = delete;
  MlxWeights(MlxWeights &&other) noexcept;
  MlxWeights &operator=(MlxWeights &&other) noexcept;
  ~MlxWeights();

  // Number of currently-live (published) weight sets.
  static int live_models() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return arrays_.size(); }

  // Returns the array bound to `name`, resolving a tied alias to its target,
  // or nullptr when absent.
  [[nodiscard]] const mlx::core::array *find(std::string_view name) const;

private:
  friend Result<MlxWeights> load_weights(const ValidatedCheckpoint &,
                                         LocalBudget &);

  MlxWeights(LocalBudget &budget,
             std::unordered_map<std::string, mlx::core::array> arrays,
             std::vector<TiedAlias> aliases, std::uint64_t resident_bytes);

  LocalBudget *budget_ = nullptr;
  std::uint64_t resident_bytes_ = 0;
  std::unordered_map<std::string, mlx::core::array> arrays_;
  std::vector<TiedAlias> aliases_;
};

// Binds the packed tensors of a validated checkpoint into materialized MLX
// arrays, staging one shard at a time and charging the single-request budget.
// Publication is atomic: on any failure the outstanding work is drained, owned
// arrays released, and no live model is recorded.
Result<MlxWeights> load_weights(const ValidatedCheckpoint &checkpoint,
                                LocalBudget &budget);

} // namespace edgellm

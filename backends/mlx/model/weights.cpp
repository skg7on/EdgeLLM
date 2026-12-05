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

#include "weights.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace edgellm {
namespace {

namespace fs = std::filesystem;

std::atomic<int> g_live_models{0};

Error io_error(std::string context) {
  return Error(StatusCode::io_error, std::move(context));
}

std::uint64_t read_u64_le(const std::uint8_t *pointer) {
  return static_cast<std::uint64_t>(pointer[0]) |
         (static_cast<std::uint64_t>(pointer[1]) << 8) |
         (static_cast<std::uint64_t>(pointer[2]) << 16) |
         (static_cast<std::uint64_t>(pointer[3]) << 24) |
         (static_cast<std::uint64_t>(pointer[4]) << 32) |
         (static_cast<std::uint64_t>(pointer[5]) << 40) |
         (static_cast<std::uint64_t>(pointer[6]) << 48) |
         (static_cast<std::uint64_t>(pointer[7]) << 56);
}

std::string read_whole_file(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

// MLX's array(It, Shape, Dtype) constructor is templated on the pointer type,
// so a typed pointer must be passed (a `const void*` would do pointer
// arithmetic on void). The packed fixture tensors are 4-byte aligned, so the
// reinterpret cast is safe here.
mlx::core::array make_typed_array(const char *data,
                                  const mlx::core::Shape &shape, DType dtype) {
  switch (dtype) {
  case DType::float32:
    return mlx::core::array(reinterpret_cast<const float *>(data), shape,
                            mlx::core::float32);
  case DType::float16:
    return mlx::core::array(
        reinterpret_cast<const mlx::core::float16_t *>(data), shape,
        mlx::core::float16);
  case DType::bfloat16:
    return mlx::core::array(
        reinterpret_cast<const mlx::core::bfloat16_t *>(data), shape,
        mlx::core::bfloat16);
  case DType::uint32:
    return mlx::core::array(reinterpret_cast<const std::uint32_t *>(data),
                            shape, mlx::core::uint32);
  }
  return mlx::core::array(reinterpret_cast<const std::uint32_t *>(data), shape,
                          mlx::core::uint32);
}

} // namespace

MlxWeights::MlxWeights(LocalBudget &budget,
                       std::unordered_map<std::string, mlx::core::array> arrays,
                       std::vector<TiedAlias> aliases,
                       std::uint64_t resident_bytes)
    : budget_(&budget), resident_bytes_(resident_bytes),
      arrays_(std::move(arrays)), aliases_(std::move(aliases)) {
  g_live_models.fetch_add(1, std::memory_order_relaxed);
}

MlxWeights::MlxWeights(MlxWeights &&other) noexcept
    : budget_(std::exchange(other.budget_, nullptr)),
      resident_bytes_(std::exchange(other.resident_bytes_, 0)),
      arrays_(std::move(other.arrays_)), aliases_(std::move(other.aliases_)) {}

MlxWeights &MlxWeights::operator=(MlxWeights &&other) noexcept {
  if (this != &other) {
    if (budget_ != nullptr) {
      budget_->release(MemoryEstimate{resident_bytes_, 0, 0, 0});
    }
    budget_ = std::exchange(other.budget_, nullptr);
    resident_bytes_ = std::exchange(other.resident_bytes_, 0);
    arrays_ = std::move(other.arrays_);
    aliases_ = std::move(other.aliases_);
  }
  return *this;
}

MlxWeights::~MlxWeights() {
  arrays_.clear();
  mlx::core::synchronize();
  if (budget_ != nullptr) {
    budget_->release(MemoryEstimate{resident_bytes_, 0, 0, 0});
    g_live_models.fetch_sub(1, std::memory_order_relaxed);
  }
}

int MlxWeights::live_models() noexcept {
  return g_live_models.load(std::memory_order_relaxed);
}

const mlx::core::array *MlxWeights::find(std::string_view name) const {
  std::string resolved(name);
  for (const TiedAlias &alias : aliases_) {
    if (alias.alias == name) {
      resolved = alias.target;
      break;
    }
  }
  const auto it = arrays_.find(resolved);
  return it == arrays_.end() ? nullptr : &it->second;
}

Result<MlxWeights> load_weights(const ValidatedCheckpoint &checkpoint,
                                LocalBudget &budget) {
  std::vector<std::string> shards;
  std::unordered_map<std::string, std::vector<const ValidatedRange *>> by_shard;
  for (const ValidatedRange &range : checkpoint.ranges) {
    if (by_shard.find(range.shard) == by_shard.end()) {
      shards.push_back(range.shard);
    }
    by_shard[range.shard].push_back(&range);
  }

  std::unordered_map<std::string, mlx::core::array> arrays;
  arrays.reserve(checkpoint.ranges.size());
  std::uint64_t charged = 0;

  auto cleanup = [&]() {
    arrays.clear();
    mlx::core::synchronize();
    if (charged > 0) {
      budget.release(MemoryEstimate{charged, 0, 0, 0});
    }
  };

  for (const std::string &shard : shards) {
    const std::vector<const ValidatedRange *> &ranges = by_shard.at(shard);
    std::uint64_t shard_resident = 0;
    for (const ValidatedRange *range : ranges) {
      shard_resident += range->length;
    }

    const fs::path shard_path = fs::path(checkpoint.root) / shard;
    const std::string bytes = read_whole_file(shard_path);
    if (bytes.empty() && !fs::is_regular_file(shard_path)) {
      cleanup();
      return fail<MlxWeights>(io_error("cannot read shard " + shard));
    }

    const MemoryEstimate estimate{shard_resident, bytes.size(), 0, 0};
    if (!budget.reserve(estimate)) {
      cleanup();
      return fail<MlxWeights>(
          Error(StatusCode::resource_exhausted,
                "load_weights: budget reserve failed at shard " + shard));
    }

    if (bytes.size() < 8) {
      cleanup();
      return fail<MlxWeights>(io_error("shard " + shard + " is truncated"));
    }
    const std::uint64_t data_start =
        8 + read_u64_le(reinterpret_cast<const std::uint8_t *>(bytes.data()));

    std::vector<mlx::core::array> shard_arrays;
    shard_arrays.reserve(ranges.size());
    for (const ValidatedRange *range : ranges) {
      mlx::core::Shape shape;
      shape.reserve(range->shape.size());
      for (const std::uint64_t dim : range->shape) {
        shape.push_back(static_cast<int>(dim));
      }
      const std::size_t offset =
          static_cast<std::size_t>(data_start + range->offset);
      mlx::core::array array =
          make_typed_array(bytes.data() + offset, shape, range->dtype);
      shard_arrays.push_back(array);
      arrays.emplace(range->name, std::move(array));
    }

    mlx::core::eval(shard_arrays);
    mlx::core::synchronize();

    budget.commit(estimate);
    charged += shard_resident;
  }

  MlxWeights result(budget, std::move(arrays), checkpoint.tied_aliases,
                    charged);
  return ok(std::move(result));
}

} // namespace edgellm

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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <mlx/allocator.h>

namespace edgellm {
namespace {

namespace fs = std::filesystem;

std::atomic<int> g_live_models{0};

Error io_error(std::string context) {
  return Error(StatusCode::io_error, std::move(context));
}

std::uint64_t read_u64_le(std::string_view bytes) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < sizeof(value); ++i) {
    const auto byte = static_cast<unsigned char>(bytes[i]);
    value |= static_cast<std::uint64_t>(byte) << (8 * i);
  }
  return value;
}

std::string read_whole_file(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

Result<mlx::core::array> copy_tensor(std::string_view bytes,
                                     const ValidatedRange &range) {
  auto dtype = mlx::core::uint32;
  switch (range.dtype) {
  case DType::float32:
    dtype = mlx::core::float32;
    break;
  case DType::float16:
    dtype = mlx::core::float16;
    break;
  case DType::bfloat16:
    dtype = mlx::core::bfloat16;
    break;
  case DType::uint32:
    break;
  default:
    return fail<mlx::core::array>(Error(StatusCode::unsupported_capability,
                                        "unsupported dtype for " + range.name));
  }

  mlx::core::Shape shape;
  shape.reserve(range.shape.size());
  for (const std::uint64_t dim : range.shape) {
    shape.push_back(static_cast<mlx::core::ShapeElem>(dim));
  }

  namespace allocator = mlx::core::allocator;
  auto buffer = allocator::malloc(bytes.size());
  const auto free_buffer = [buffer](void *) { allocator::free(buffer); };
  std::unique_ptr<void, decltype(free_buffer)> owner(buffer.ptr(), free_buffer);
  if (!bytes.empty()) {
    std::memcpy(buffer.raw_ptr(), bytes.data(), bytes.size());
  }
  // The buffer constructor adopts this allocation without a second copy.
  mlx::core::array array(buffer, std::move(shape), dtype);
  owner.release();
  return ok(std::move(array));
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
    const auto [entry, inserted] = by_shard.try_emplace(range.shard);
    if (inserted) {
      shards.push_back(range.shard);
    }
    entry->second.push_back(&range);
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
    const fs::path shard_path = fs::path(checkpoint.root) / shard;
    const std::string bytes = read_whole_file(shard_path);
    constexpr std::size_t kHeaderLengthBytes = sizeof(std::uint64_t);
    if (bytes.size() < kHeaderLengthBytes) {
      cleanup();
      return fail<MlxWeights>(io_error("cannot read shard header: " + shard));
    }
    const std::uint64_t header_size = read_u64_le(bytes);
    if (header_size > bytes.size() - kHeaderLengthBytes) {
      cleanup();
      return fail<MlxWeights>(
          io_error("invalid shard header length: " + shard));
    }
    const auto payload =
        std::string_view(bytes).substr(kHeaderLengthBytes + header_size);

    const auto &ranges = by_shard.at(shard);
    std::uint64_t shard_resident = 0;
    for (const ValidatedRange *range : ranges) {
      if (range->offset > payload.size() ||
          range->length > payload.size() - range->offset) {
        cleanup();
        return fail<MlxWeights>(io_error(
            "shard " + shard + " does not contain tensor " + range->name));
      }
      shard_resident += range->length;
    }

    const MemoryEstimate estimate{shard_resident, bytes.size(), 0, 0};
    if (!budget.reserve(estimate)) {
      cleanup();
      return fail<MlxWeights>(
          Error(StatusCode::resource_exhausted,
                "load_weights: budget reserve failed at shard " + shard));
    }

    charged += shard_resident;
    const Status staged = [&]() -> Status {
      try {
        std::vector<mlx::core::array> shard_arrays;
        shard_arrays.reserve(ranges.size());
        for (const ValidatedRange *range : ranges) {
          auto array =
              copy_tensor(payload.substr(range->offset, range->length), *range);
          if (!array) {
            return fail<void>(array.error());
          }
          shard_arrays.push_back(array.value());
          arrays.emplace(range->name, std::move(array).value());
        }
        mlx::core::eval(shard_arrays);
        mlx::core::synchronize();
        return ok();
      } catch (const std::bad_alloc &) {
        return fail<void>(Error(StatusCode::resource_exhausted,
                                "cannot allocate MLX weights for " + shard));
      } catch (const std::runtime_error &error) {
        return fail<void>(io_error("cannot materialize shard " + shard + ": " +
                                   error.what()));
      }
    }();

    budget.commit(estimate);
    if (!staged) {
      cleanup();
      return fail<MlxWeights>(staged.error());
    }
  }

  MlxWeights result(budget, std::move(arrays), checkpoint.tied_aliases,
                    charged);
  return ok(std::move(result));
}

} // namespace edgellm

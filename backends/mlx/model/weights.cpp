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

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/allocator.h>

#include "model/checked_arith.hpp"
#include "model/sha256.hpp"

namespace edgellm {
namespace {

namespace fs = std::filesystem;

std::atomic<int> g_live_models{0};

Error io_error(std::string context) {
  return Error(StatusCode::io_error, std::move(context));
}

std::uint64_t dtype_width(DType dtype) {
  switch (dtype) {
  case DType::float16:
  case DType::bfloat16:
    return 2;
  case DType::float32:
  case DType::uint32:
    return 4;
  }
  return 0;
}

std::uint64_t read_u64_le(const std::uint8_t *bytes) {
  std::uint64_t value = 0;
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    value |= static_cast<std::uint64_t>(bytes[index]) << (8 * index);
  }
  return value;
}

struct AllocatedTensor {
  mlx::core::allocator::Buffer buffer;
  mlx::core::Shape shape;
  mlx::core::Dtype dtype = mlx::core::uint32;
  std::size_t bytes = 0;
};

Result<AllocatedTensor> allocate_tensor(const ValidatedRange &range) {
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
    return fail<AllocatedTensor>(Error(StatusCode::unsupported_capability,
                                       "unsupported dtype for " + range.name));
  }

  std::uint64_t elements = 1;
  for (const std::uint64_t dim : range.shape) {
    auto next = detail::checked_mul(elements, dim, range.name);
    if (!next) {
      return fail<AllocatedTensor>(next.error());
    }
    elements = next.value();
  }
  auto expected_bytes =
      detail::checked_mul(elements, dtype_width(range.dtype), range.name);
  if (!expected_bytes) {
    return fail<AllocatedTensor>(expected_bytes.error());
  }
  if (expected_bytes.value() != range.length) {
    return fail<AllocatedTensor>(
        Error(StatusCode::invalid_argument,
              "tensor " + range.name + ": stored byte length mismatch"));
  }

  mlx::core::Shape shape;
  shape.reserve(range.shape.size());
  for (const std::uint64_t dim : range.shape) {
    shape.push_back(static_cast<mlx::core::ShapeElem>(dim));
  }
  namespace allocator = mlx::core::allocator;
  auto buffer = allocator::malloc(static_cast<std::size_t>(range.length));
  return ok(AllocatedTensor{std::move(buffer), std::move(shape), dtype,
                            static_cast<std::size_t>(range.length)});
}

// Reads exactly `bytes` from `input` into `destination`, hashing each chunk on
// the bytes actually consumed. Returns io_error on a short or failed read.
Status read_and_hash(std::ifstream &input, std::uint8_t *destination,
                     std::uint64_t bytes, Sha256 &hasher,
                     const std::string &shard) {
  constexpr std::uint64_t kChunk = 1u << 20;
  std::uint64_t offset = 0;
  while (offset < bytes) {
    const std::uint64_t take = std::min(kChunk, bytes - offset);
    input.read(reinterpret_cast<char *>(destination + offset),
               static_cast<std::streamsize>(take));
    if (input.gcount() != static_cast<std::streamsize>(take)) {
      return fail<void>(
          io_error("shard " + shard + " changed during loading"));
    }
    hasher.update(std::span<const std::uint8_t>(destination + offset,
                                               static_cast<std::size_t>(take)));
    offset += take;
  }
  return ok();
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
  std::unordered_map<std::string, std::vector<const ValidatedRange *>>
      by_shard;
  for (const ValidatedRange &range : checkpoint.ranges) {
    const auto [entry, inserted] = by_shard.try_emplace(range.shard);
    if (inserted) {
      shards.push_back(range.shard);
    }
    entry->second.push_back(&range);
  }
  std::ranges::sort(shards);

  std::unordered_map<std::string, const ValidatedCheckpoint::ShardExpectation *>
      expectations;
  for (const ValidatedCheckpoint::ShardExpectation &expectation :
       checkpoint.shards) {
    if (!expectations.emplace(expectation.name, &expectation).second) {
      return fail<MlxWeights>(
          Error(StatusCode::invalid_argument,
                "load_weights: duplicate shard expectation " +
                    expectation.name));
    }
  }

  std::unordered_map<std::string, mlx::core::array> arrays;
  arrays.reserve(checkpoint.ranges.size());
  std::uint64_t published_resident = 0;

  auto cleanup = [&]() {
    arrays.clear();
    mlx::core::synchronize();
    if (published_resident > 0) {
      budget.release(MemoryEstimate{published_resident, 0, 0, 0});
      published_resident = 0;
    }
  };

  for (const std::string &shard : shards) {
    const fs::path shard_path = fs::path(checkpoint.root) / shard;
    auto &ranges = by_shard.at(shard);
    std::ranges::sort(ranges, [](const ValidatedRange *left,
                                 const ValidatedRange *right) {
      return left->offset < right->offset;
    });

    const ValidatedCheckpoint::ShardExpectation *expectation = nullptr;
    const auto expectation_it = expectations.find(shard);
    if (expectation_it != expectations.end()) {
      expectation = expectation_it->second;
    }

    std::error_code error;
    const std::uint64_t actual_size = fs::file_size(shard_path, error);
    if (error) {
      cleanup();
      return fail<MlxWeights>(
          io_error("cannot stat shard " + shard));
    }
    if (expectation != nullptr && actual_size != expectation->bytes) {
      cleanup();
      return fail<MlxWeights>(
          io_error("shard " + shard + " size changed during loading"));
    }

    // Determine where the payload starts. A validated checkpoint records it;
    // a synthetic checkpoint used by unit tests has its header re-read here.
    std::uint64_t data_start = 0;
    if (expectation != nullptr) {
      data_start = expectation->data_start;
      if (data_start < 8 || data_start > expectation->bytes) {
        cleanup();
        return fail<MlxWeights>(
            Error(StatusCode::invalid_argument,
                  "load_weights: invalid shard expectation " + shard));
      }
    } else {
      std::ifstream probe(shard_path, std::ios::binary);
      std::array<std::uint8_t, 8> prefix{};
      probe.read(reinterpret_cast<char *>(prefix.data()),
                 static_cast<std::streamsize>(prefix.size()));
      if (probe.gcount() != static_cast<std::streamsize>(prefix.size())) {
        cleanup();
        return fail<MlxWeights>(io_error("cannot read shard header: " + shard));
      }
      data_start = prefix.size() + read_u64_le(prefix.data());
      if (data_start > actual_size) {
        cleanup();
        return fail<MlxWeights>(
            io_error("invalid shard header length: " + shard));
      }
    }

    std::uint64_t shard_resident = 0;
    std::uint64_t cursor = 0;
    for (const ValidatedRange *range : ranges) {
      if (range->offset != cursor) {
        cleanup();
        return fail<MlxWeights>(
            Error(StatusCode::invalid_argument,
                  "load_weights: noncontiguous tensor ranges in " + shard));
      }
      auto next = detail::checked_add(shard_resident, range->length,
                                      "load_weights resident");
      if (!next) {
        cleanup();
        return fail<MlxWeights>(next.error());
      }
      shard_resident = next.value();
      auto cursor_next =
          detail::checked_add(cursor, range->length, "load_weights offset");
      if (!cursor_next) {
        cleanup();
        return fail<MlxWeights>(cursor_next.error());
      }
      cursor = cursor_next.value();
    }
    if (data_start + shard_resident != actual_size) {
      cleanup();
      return fail<MlxWeights>(
          io_error("load_weights: shard payload length mismatch for " + shard));
    }

    // Admit the shard's resident arrays plus the bounded header frame. The
    // payload is copied straight from the file into MLX buffers in chunks and
    // hashed on the same bytes, so no whole-shard staging buffer exists.
    const MemoryEstimate estimate{shard_resident, data_start, 0, 0};
    if (!budget.reserve(estimate)) {
      cleanup();
      return fail<MlxWeights>(
          Error(StatusCode::resource_exhausted,
                "load_weights: budget reserve failed at shard " + shard));
    }

    const Status staged = [&]() -> Status {
      try {
        std::ifstream input(shard_path, std::ios::binary);
        if (!input) {
          return fail<void>(io_error("cannot open shard " + shard));
        }
        Sha256 hasher;
        std::array<std::uint8_t, 64 * 1024> header_window{};
        std::uint64_t header_remaining = data_start;
        while (header_remaining > 0) {
          const std::uint64_t take =
              std::min<std::uint64_t>(header_remaining, header_window.size());
          input.read(reinterpret_cast<char *>(header_window.data()),
                     static_cast<std::streamsize>(take));
          if (input.gcount() != static_cast<std::streamsize>(take)) {
            return fail<void>(
                io_error("shard " + shard + " changed during loading"));
          }
          hasher.update(std::span<const std::uint8_t>(
              header_window.data(), static_cast<std::size_t>(take)));
          header_remaining -= take;
        }

        std::vector<mlx::core::array> shard_arrays;
        shard_arrays.reserve(ranges.size());
        for (const ValidatedRange *range : ranges) {
          auto allocated = allocate_tensor(*range);
          if (!allocated) {
            return fail<void>(allocated.error());
          }
          AllocatedTensor &tensor = allocated.value();
          auto *destination =
              reinterpret_cast<std::uint8_t *>(tensor.buffer.raw_ptr());
          if (auto status = read_and_hash(input, destination, range->length,
                                          hasher, shard);
              !status) {
            mlx::core::allocator::free(tensor.buffer);
            return status;
          }
          mlx::core::array array(tensor.buffer, std::move(tensor.shape),
                                 tensor.dtype);
          shard_arrays.push_back(array);
          arrays.emplace(range->name, std::move(array));
        }

        std::uint8_t extra = 0;
        input.read(reinterpret_cast<char *>(&extra), 1);
        if (input.gcount() != 0) {
          return fail<void>(
              io_error("shard " + shard + " grew during loading"));
        }
        const std::string digest = "sha256:" + hex_encode(hasher.finish());
        if (expectation != nullptr && digest != expectation->sha256) {
          return fail<void>(
              io_error("shard " + shard + " hash mismatch"));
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

    if (!staged) {
      budget.rollback(estimate);
      cleanup();
      return fail<MlxWeights>(staged.error());
    }
    budget.commit(estimate);
    published_resident += shard_resident;
  }

  MlxWeights result(budget, std::move(arrays), checkpoint.tied_aliases,
                    published_resident);
  return ok(std::move(result));
}

} // namespace edgellm

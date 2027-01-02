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

#include "cache/dense_cache.hpp"

#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "model/checked_arith.hpp"

namespace edgellm::mlx_backend {

namespace {

// Element byte width for the supported KV dtypes; 0 for unsupported dtypes.
std::uint32_t kv_dtype_bytes(DType dtype) {
  switch (dtype) {
  case DType::float16:
  case DType::bfloat16:
    return 2;
  case DType::float32:
    return 4;
  default:
    return 0;
  }
}

// The MLX dtype for a supported KV dtype.
mlx::core::Dtype kv_mlx_dtype(DType dtype) {
  switch (dtype) {
  case DType::float16:
    return mlx::core::float16;
  case DType::bfloat16:
    return mlx::core::bfloat16;
  case DType::float32:
    return mlx::core::float32;
  default:
    return mlx::core::float32; // unreachable for a validated config
  }
}

// Slice the committed prefix [1,Hkv,committed,D] out of each layer buffer.
std::vector<mlx::core::array>
committed_slices(const std::vector<mlx::core::array> &buffers,
                 const DenseConfig &config, std::uint32_t committed) {
  const mlx::core::Shape start = {0, 0, 0, 0};
  const mlx::core::Shape stop = {1, static_cast<int>(config.heads_kv),
                                 static_cast<int>(committed),
                                 static_cast<int>(config.head_dim)};
  std::vector<mlx::core::array> slices;
  slices.reserve(buffers.size());
  for (const mlx::core::array &buffer : buffers) {
    slices.push_back(mlx::core::slice(buffer, start, stop));
  }
  return slices;
}

// Largest value an MLX shape axis (int32) can represent. A config dimension or
// slot count above this cannot be lowered to a shape without wrapping.
constexpr std::uint64_t kMlxDimMax =
    static_cast<std::uint64_t>(std::numeric_limits<int>::max());

// Checked byte product for `slots` positions across every layer's K+V. Rejects
// an unsupported dtype and any multiplication that overflows std::uint64_t, so
// an impossible allocation is caught before it can under-report a charge.
Result<std::uint64_t> checked_buffer_bytes(const DenseConfig &config,
                                           std::uint32_t slots) {
  const std::uint64_t width = kv_dtype_bytes(config.kv_dtype);
  if (width == 0) {
    return fail<std::uint64_t>(Error(StatusCode::unsupported_capability,
                                     "dense cache: unsupported KV dtype"));
  }
  using edgellm::detail::checked_mul;
  const std::uint64_t factors[] = {
      2ull, config.num_layers, config.heads_kv, config.head_dim, width, slots};
  std::uint64_t product = 1;
  for (const std::uint64_t factor : factors) {
    auto next = checked_mul(product, factor, "dense cache");
    if (!next) {
      return fail<std::uint64_t>(next.error());
    }
    product = next.value();
  }
  return ok(product);
}

// Validates the dimensions lowered into MLX shapes. The layer, head, head-dim
// and slot counts must each fit in an int32 shape axis; a larger value would
// wrap when cast, so it is rejected before any array or reservation exists.
Result<void> check_dimensions(const DenseConfig &config, std::uint32_t slots) {
  if (config.num_layers > kMlxDimMax || config.heads_kv > kMlxDimMax ||
      config.head_dim > kMlxDimMax || slots > kMlxDimMax) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "dense cache: dimension exceeds MLX shape range"));
  }
  return ok();
}

} // namespace

std::uint64_t dense_buffer_bytes(const DenseConfig &config,
                                 std::uint32_t slots) {
  // 2 * layers * heads_kv * head_dim * dtype_bytes, all in uint64 to avoid
  // overflow before the multiplication.
  return 2ull * config.num_layers * config.heads_kv * config.head_dim *
         kv_dtype_bytes(config.kv_dtype) * slots;
}

Result<std::uint64_t> checked_dense_bytes(const DenseConfig &config,
                                          std::uint32_t slots) {
  auto dims = check_dimensions(config, slots);
  if (!dims) {
    return fail<std::uint64_t>(dims.error());
  }
  return checked_buffer_bytes(config, slots);
}

std::uint32_t next_capacity(const DenseConfig &config, std::uint32_t capacity,
                            std::uint32_t needed) {
  const std::uint64_t grown = static_cast<std::uint64_t>(
      static_cast<double>(capacity) * config.growth_factor);
  const std::uint64_t target = grown > needed ? grown : needed;
  const std::uint64_t clamped =
      target > config.max_context ? config.max_context : target;
  return static_cast<std::uint32_t>(clamped);
}

DenseCache::DenseCache(DenseConfig config, std::uint32_t capacity,
                       std::vector<mlx::core::array> k,
                       std::vector<mlx::core::array> v, LocalBudget *budget)
    : config_(config), capacity_(capacity), k_buffers_(std::move(k)),
      v_buffers_(std::move(v)), budget_(budget) {}

DenseCache::DenseCache(DenseCache &&other) noexcept
    : config_(other.config_), capacity_(other.capacity_),
      committed_(other.committed_), bytes_moved_(other.bytes_moved_),
      k_buffers_(std::move(other.k_buffers_)),
      v_buffers_(std::move(other.v_buffers_)), budget_(other.budget_) {
  other.budget_ = nullptr;
  other.capacity_ = 0;
  other.committed_ = 0;
}

DenseCache &DenseCache::operator=(DenseCache &&other) noexcept {
  if (this == &other) {
    return *this;
  }
  if (budget_ != nullptr) {
    MemoryEstimate estimate;
    estimate.extra_resident_bytes = dense_buffer_bytes(config_, capacity_);
    budget_->release(estimate);
  }
  config_ = other.config_;
  capacity_ = other.capacity_;
  committed_ = other.committed_;
  bytes_moved_ = other.bytes_moved_;
  k_buffers_ = std::move(other.k_buffers_);
  v_buffers_ = std::move(other.v_buffers_);
  budget_ = other.budget_;
  other.budget_ = nullptr;
  other.capacity_ = 0;
  other.committed_ = 0;
  return *this;
}

DenseCache::~DenseCache() {
  if (budget_ != nullptr) {
    MemoryEstimate estimate;
    estimate.extra_resident_bytes = dense_buffer_bytes(config_, capacity_);
    budget_->release(estimate);
  }
  k_buffers_.clear();
  v_buffers_.clear();
}

Result<DenseCache> DenseCache::create(const DenseConfig &config,
                                      LocalBudget &budget) {
  if (kv_dtype_bytes(config.kv_dtype) == 0) {
    return fail<DenseCache>(Error(StatusCode::unsupported_capability,
                                  "dense cache: unsupported KV dtype"));
  }
  if (config.num_layers == 0 || config.heads_kv == 0 || config.head_dim == 0) {
    return fail<DenseCache>(
        Error(StatusCode::invalid_argument, "dense cache: zero dimension"));
  }
  if (config.initial_capacity == 0 ||
      config.initial_capacity > config.max_context) {
    return fail<DenseCache>(
        Error(StatusCode::invalid_argument, "dense cache: invalid capacity"));
  }
  auto dims = check_dimensions(config, config.initial_capacity);
  if (!dims) {
    return fail<DenseCache>(dims.error());
  }
  auto resident = checked_buffer_bytes(config, config.initial_capacity);
  if (!resident) {
    return fail<DenseCache>(resident.error());
  }
  MemoryEstimate estimate;
  estimate.extra_resident_bytes = resident.value();
  const Status reserved = budget.reserve(estimate);
  if (!reserved) {
    return fail<DenseCache>(reserved.error());
  }

  const mlx::core::Shape shape = {1, static_cast<int>(config.heads_kv),
                                  static_cast<int>(config.initial_capacity),
                                  static_cast<int>(config.head_dim)};
  std::vector<mlx::core::array> k;
  std::vector<mlx::core::array> v;
  k.reserve(config.num_layers);
  v.reserve(config.num_layers);
  for (std::uint32_t layer = 0; layer < config.num_layers; ++layer) {
    k.push_back(mlx::core::zeros(shape, kv_mlx_dtype(config.kv_dtype)));
    v.push_back(mlx::core::zeros(shape, kv_mlx_dtype(config.kv_dtype)));
  }
  return ok(DenseCache(config, config.initial_capacity, std::move(k),
                       std::move(v), &budget));
}

std::vector<mlx::core::array> DenseCache::committed_k() const {
  return committed_slices(k_buffers_, config_, committed_);
}

std::vector<mlx::core::array> DenseCache::committed_v() const {
  return committed_slices(v_buffers_, config_, committed_);
}

std::vector<mlx::core::Dtype> DenseCache::k_buffer_dtypes() const {
  std::vector<mlx::core::Dtype> dtypes;
  dtypes.reserve(k_buffers_.size());
  for (const mlx::core::array &buffer : k_buffers_) {
    dtypes.push_back(buffer.dtype());
  }
  return dtypes;
}

std::vector<mlx::core::Dtype> DenseCache::v_buffer_dtypes() const {
  std::vector<mlx::core::Dtype> dtypes;
  dtypes.reserve(v_buffers_.size());
  for (const mlx::core::array &buffer : v_buffers_) {
    dtypes.push_back(buffer.dtype());
  }
  return dtypes;
}

bool DenseCache::all_buffers_available() const {
  for (const mlx::core::array &buffer : k_buffers_) {
    if (!buffer.is_available()) {
      return false;
    }
  }
  for (const mlx::core::array &buffer : v_buffers_) {
    if (!buffer.is_available()) {
      return false;
    }
  }
  return true;
}

DenseAppend::DenseAppend(DenseCache *cache, std::uint32_t write_begin,
                         std::uint32_t write_end, std::uint32_t new_capacity,
                         MemoryEstimate estimate, LocalBudget *budget)
    : cache_(cache), write_begin_(write_begin), write_end_(write_end),
      new_capacity_(new_capacity), estimate_(estimate), budget_(budget),
      old_k_(cache->k_buffers_), old_v_(cache->v_buffers_) {}

DenseAppend::DenseAppend(DenseAppend &&other) noexcept
    : cache_(other.cache_), write_begin_(other.write_begin_),
      write_end_(other.write_end_), new_capacity_(other.new_capacity_),
      estimate_(other.estimate_), budget_(other.budget_),
      old_k_(std::move(other.old_k_)), old_v_(std::move(other.old_v_)),
      cand_k_(std::move(other.cand_k_)), cand_v_(std::move(other.cand_v_)),
      consumed_(other.consumed_) {
  other.cache_ = nullptr;
  other.budget_ = nullptr;
  other.consumed_ = true;
}

DenseAppend &DenseAppend::operator=(DenseAppend &&other) noexcept {
  if (this != &other) {
    abort(); // release any reservation this object still holds
    cache_ = other.cache_;
    write_begin_ = other.write_begin_;
    write_end_ = other.write_end_;
    new_capacity_ = other.new_capacity_;
    estimate_ = other.estimate_;
    budget_ = other.budget_;
    old_k_ = std::move(other.old_k_);
    old_v_ = std::move(other.old_v_);
    cand_k_ = std::move(other.cand_k_);
    cand_v_ = std::move(other.cand_v_);
    consumed_ = other.consumed_;
    other.cache_ = nullptr;
    other.budget_ = nullptr;
    other.consumed_ = true;
  }
  return *this;
}

DenseAppend::~DenseAppend() { abort(); }

void DenseAppend::abort() {
  if (consumed_) {
    return;
  }
  consumed_ = true;
  if (budget_ != nullptr) {
    budget_->commit(estimate_);
    budget_->release(estimate_);
  }
}

void DenseAppend::attach_candidates(std::vector<mlx::core::array> k_new,
                                    std::vector<mlx::core::array> v_new) {
  cand_k_ = std::move(k_new);
  cand_v_ = std::move(v_new);
}

Result<void> DenseAppend::publish() {
  if (consumed_) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "dense append: already consumed"));
  }
  // Reject a stale append whose start no longer matches the committed prefix;
  // the cache may have advanced under a competing reservation since this append
  // was reserved.
  if (write_begin_ != cache_->committed_) {
    return fail<void>(
        Error(StatusCode::invalid_argument, "dense append: stale write range"));
  }
  if (cand_k_.size() != old_k_.size() || cand_v_.size() != old_v_.size()) {
    return fail<void>(Error(StatusCode::invalid_argument,
                            "dense append: candidate layer count"));
  }

  // Validate every candidate against the expected shape and KV dtype before
  // changing any cache state.
  const std::uint32_t query = write_end_ - write_begin_;
  const mlx::core::Dtype expected_dtype =
      kv_mlx_dtype(cache_->config_.kv_dtype);
  const int exp_heads = static_cast<int>(cache_->config_.heads_kv);
  const int exp_query = static_cast<int>(query);
  const int exp_dim = static_cast<int>(cache_->config_.head_dim);
  for (std::size_t layer = 0; layer < cand_k_.size(); ++layer) {
    const mlx::core::Shape &kshape = cand_k_[layer].shape();
    const mlx::core::Shape &vshape = cand_v_[layer].shape();
    if (kshape.size() != 4 || vshape.size() != 4 || kshape[0] != 1 ||
        kshape[1] != exp_heads || kshape[2] != exp_query ||
        kshape[3] != exp_dim || vshape[0] != 1 || vshape[1] != exp_heads ||
        vshape[2] != exp_query || vshape[3] != exp_dim) {
      return fail<void>(
          Error(StatusCode::invalid_argument, "dense append: candidate shape"));
    }
    if (cand_k_[layer].dtype() != expected_dtype ||
        cand_v_[layer].dtype() != expected_dtype) {
      return fail<void>(
          Error(StatusCode::invalid_argument, "dense append: candidate dtype"));
    }
  }

  const std::uint32_t heads = cache_->config_.heads_kv;
  const std::uint32_t dim = cache_->config_.head_dim;
  const int prefix_stop = static_cast<int>(write_begin_);
  const int heads_i = static_cast<int>(heads);
  const int dim_i = static_cast<int>(dim);

  std::vector<mlx::core::array> new_k;
  std::vector<mlx::core::array> new_v;
  new_k.reserve(old_k_.size());
  new_v.reserve(old_v_.size());

  // Pad the headroom to the new capacity so the buffer stays fixed-size.
  const std::uint32_t extra = new_capacity_ - write_end_;
  const mlx::core::Shape start = {0, 0, 0, 0};
  const mlx::core::Shape stop = {1, heads_i, prefix_stop, dim_i};

  for (std::size_t layer = 0; layer < old_k_.size(); ++layer) {
    const mlx::core::array prefix_k =
        mlx::core::slice(old_k_[layer], start, stop);
    const mlx::core::array prefix_v =
        mlx::core::slice(old_v_[layer], start, stop);
    const mlx::core::array combined_k =
        mlx::core::concatenate({prefix_k, cand_k_[layer]}, /*axis=*/2);
    const mlx::core::array combined_v =
        mlx::core::concatenate({prefix_v, cand_v_[layer]}, /*axis=*/2);
    if (extra > 0) {
      const mlx::core::Shape high = {static_cast<int>(extra)};
      new_k.push_back(mlx::core::pad(combined_k, {2}, {0}, high));
      new_v.push_back(mlx::core::pad(combined_v, {2}, {0}, high));
    } else {
      new_k.push_back(combined_k);
      new_v.push_back(combined_v);
    }
  }

  // Materialize the replacement roots while the old roots and the reservation
  // are still held, so the copy completes under the reservation and a
  // materialization failure leaves the live cache untouched.
  const Status materialized = [&]() -> Status {
    try {
      std::vector<mlx::core::array> roots = new_k;
      roots.insert(roots.end(), new_v.begin(), new_v.end());
      mlx::core::eval(roots);
      mlx::core::synchronize();
      return ok();
    } catch (const std::bad_alloc &) {
      return fail<void>(
          Error(StatusCode::resource_exhausted,
                "dense append: cannot materialize replacement roots"));
    } catch (const std::runtime_error &error) {
      return fail<void>(
          Error(StatusCode::io_error,
                std::string("dense append: materialization failed: ") +
                    error.what()));
    }
  }();
  if (!materialized) {
    abort(); // release the reservation, keep the old state
    return fail<void>(materialized.error());
  }

  cache_->k_buffers_ = std::move(new_k);
  cache_->v_buffers_ = std::move(new_v);
  cache_->capacity_ = new_capacity_;
  cache_->committed_ = write_end_;
  cache_->bytes_moved_ += static_cast<std::uint64_t>(write_begin_) * 2ull *
                          cache_->config_.heads_kv * cache_->config_.head_dim *
                          kv_dtype_bytes(cache_->config_.kv_dtype) *
                          cache_->config_.num_layers;

  // Drop the obsolete root references before releasing the transient charge so
  // the old buffers are actually reclaimable.
  old_k_.clear();
  old_v_.clear();
  cand_k_.clear();
  cand_v_.clear();

  consumed_ = true;
  if (budget_ != nullptr) {
    budget_->commit(estimate_); // release the transient peak (old buffer)
  }
  return ok();
}

Result<DenseAppend> reserve_append(DenseCache &cache, std::uint32_t prior_kv,
                                   std::uint32_t query_count,
                                   LocalBudget &budget) {
  if (prior_kv != cache.committed_) {
    return fail<DenseAppend>(Error(StatusCode::invalid_argument,
                                   "dense cache: append not contiguous"));
  }
  if (query_count == 0) {
    return fail<DenseAppend>(
        Error(StatusCode::invalid_argument, "dense cache: empty append"));
  }
  const std::uint64_t needed64 =
      static_cast<std::uint64_t>(prior_kv) + query_count;
  if (needed64 > cache.config_.max_context) {
    return fail<DenseAppend>(
        Error(StatusCode::resource_exhausted, "dense cache: context limit"));
  }
  const std::uint32_t needed = static_cast<std::uint32_t>(needed64);

  const std::uint32_t new_capacity =
      needed > cache.capacity_
          ? next_capacity(cache.config_, cache.capacity_, needed)
          : cache.capacity_;

  auto dims = check_dimensions(cache.config_, new_capacity);
  if (!dims) {
    return fail<DenseAppend>(dims.error());
  }
  auto resident = checked_buffer_bytes(cache.config_, new_capacity);
  if (!resident) {
    return fail<DenseAppend>(resident.error());
  }
  auto old_resident = checked_buffer_bytes(cache.config_, cache.capacity_);
  if (!old_resident) {
    return fail<DenseAppend>(old_resident.error());
  }

  auto candidate = checked_buffer_bytes(cache.config_, query_count);
  if (!candidate) {
    return fail<DenseAppend>(candidate.error());
  }
  auto peak_temp = detail::checked_add(old_resident.value(), candidate.value(),
                                       "dense cache append");
  if (!peak_temp) {
    return fail<DenseAppend>(peak_temp.error());
  }

  MemoryEstimate estimate;
  estimate.extra_resident_bytes = resident.value() - old_resident.value();
  // While the append is in flight the old/replacement buffers and the
  // incremental candidate K/V roots coexist. Shared old-root handles count
  // once; candidates are payload B(query_count).
  estimate.extra_peak_temp_bytes = peak_temp.value();

  const Status reserved = budget.reserve(estimate);
  if (!reserved) {
    return fail<DenseAppend>(reserved.error());
  }

  return ok(
      DenseAppend(&cache, prior_kv, needed, new_capacity, estimate, &budget));
}

Result<void> commit_step(Sequence &sequence, DenseAppend &&append,
                         const CompletedStep &step) {
  // The append's write range must match the logical cursor and step.
  if (sequence.cursor().committed_kv != append.write_begin()) {
    append.abort();
    return fail<void>(Error(StatusCode::invalid_argument,
                            "dense append: cursor does not match"));
  }
  if (step.query_count != append.write_end() - append.write_begin()) {
    append.abort();
    return fail<void>(Error(StatusCode::invalid_argument,
                            "dense append: query count mismatch"));
  }
  // Prepare the cursor before any cache state changes.
  auto prepared = sequence.prepare_commit(step);
  if (!prepared) {
    append.abort();
    return fail<void>(prepared.error());
  }
  // Publish the append (which validates candidates), then apply the cursor.
  Result<void> published = append.publish();
  if (!published) {
    append.abort();
    return published;
  }
  std::move(prepared.value()).publish();
  return ok();
}

} // namespace edgellm::mlx_backend

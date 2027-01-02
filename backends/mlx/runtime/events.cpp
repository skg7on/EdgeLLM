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

#include "events.hpp"

#include <atomic>
#include <cstddef>
#include <new>
#include <utility>

namespace edgellm::mlx_backend {

namespace {

std::atomic<FenceObserver *> &observer_slot() noexcept {
  static std::atomic<FenceObserver *> slot{nullptr};
  return slot;
}

std::atomic<std::uint64_t> &sequence_slot() noexcept {
  static std::atomic<std::uint64_t> slot{0};
  return slot;
}

// Materializes an already-available root into host floats. This must only run
// after the fence proved availability; it is not a completion check.
std::vector<float> read_back_available(const mlx::core::array &value) {
  mlx::core::array readback =
      value.dtype() == mlx::core::float32
          ? mlx::core::contiguous(value)
          : mlx::core::astype(value, mlx::core::float32);
  mlx::core::eval(readback);
  const float *data = readback.data<float>();
  return std::vector<float>(data, data + readback.size());
}

} // namespace

FenceObserver *set_fence_observer_for_test(FenceObserver *observer) noexcept {
  return observer_slot().exchange(observer);
}

FenceObserver *fence_observer_for_test() noexcept {
  return observer_slot().load();
}

std::uint64_t next_fence_sequence() noexcept {
  return sequence_slot().fetch_add(1, std::memory_order_relaxed) + 1;
}

void FenceTestControls::arm(Fault fault) {
  std::lock_guard<std::mutex> lock(mutex_);
  fault_ = fault;
  barrier_entered_ = false;
  barrier_released_ = false;
}

void FenceTestControls::disarm() { arm(Fault::none); }

FenceTestControls::Fault FenceTestControls::fault() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return fault_;
}

void FenceTestControls::pause_after_enqueue() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (fault_ != Fault::post_enqueue_barrier) {
    return;
  }
  barrier_entered_ = true;
  cv_.notify_all();
  cv_.wait(lock, [&] { return barrier_released_; });
}

bool FenceTestControls::wait_barrier_entered(
    std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  return cv_.wait_for(lock, timeout, [&] { return barrier_entered_; });
}

void FenceTestControls::release_barrier() {
  std::lock_guard<std::mutex> lock(mutex_);
  barrier_released_ = true;
  cv_.notify_all();
}

FenceTestControls &fence_test_controls() noexcept {
  static FenceTestControls controls;
  return controls;
}

DenseEvent::DenseEvent(MlxStep step, std::uint32_t layers,
                       std::uint32_t kv_heads, std::uint32_t head_dim,
                       std::uint32_t prior_kv, std::uint32_t q_len,
                       std::vector<TokenId> tokens, std::uint32_t request_slot,
                       std::uint32_t request_generation,
                       std::uint64_t plan_epoch,
                       std::optional<mlx::core::Dtype> expected_root_dtype,
                       std::uint32_t expected_capacity)
    : step_(std::move(step)), expected_root_dtype_(expected_root_dtype),
      expected_capacity_(expected_capacity) {
  observation_.layers = layers;
  observation_.kv_heads = kv_heads;
  observation_.head_dim = head_dim;
  observation_.root_capacity = expected_capacity;
  observation_.prior_kv = prior_kv;
  observation_.q_len = q_len;
  observation_.request_slot = request_slot;
  observation_.request_generation = request_generation;
  observation_.plan_epoch = plan_epoch;
  observation_.tokens = std::move(tokens);
  observation_.expected_k = step_.k_roots.size();
  observation_.expected_v = step_.v_roots.size();
  observation_.expected_outputs = step_.logits.has_value() ? 1u : 0u;

  // The root list is counted per category, independently of the shape claims:
  // every K, every V and the single contiguous selected output when present.
  submit_k_ = step_.k_roots;
  submit_v_ = step_.v_roots;
  v_submitted_.assign(submit_v_.size(), true);
  if (step_.logits.has_value()) {
    submit_output_ = *step_.logits;
  }
}

DenseEvent::~DenseEvent() {
  if (!fence_proven_) {
    // Roots were released without a proven fence. This is the observation the
    // caller must treat as a containment failure, never as success.
    observation_.early_releases += 1;
    if (observation_.observe_status == StatusCode::ok) {
      observation_.observe_status = StatusCode::internal_invariant;
    }
  }
  observation_.retirement_sequence = next_fence_sequence();
  observation_.retired = true;
  notify_stage(FenceStage::retired);
  notify_observer();
}

void DenseEvent::notify_observer() noexcept {
  if (FenceObserver *observer = fence_observer_for_test();
      observer != nullptr) {
    observer->on_fence(observation_);
  }
}

void DenseEvent::notify_stage(FenceStage stage) noexcept {
  if (FenceObserver *observer = fence_observer_for_test();
      observer != nullptr) {
    observer->on_fence_stage(observation_, stage);
  }
}

Status DenseEvent::enqueue(MlxContext &context) {
  observation_.submit_sequence = next_fence_sequence();
  observation_.submitted = true;

  // The missing-root control omits the final V root while the expectation
  // (expected_v) keeps the geometry the model requires.
  const FenceTestControls::Fault fault = fence_test_controls().fault();
  if (fault == FenceTestControls::Fault::missing_last_v &&
      !v_submitted_.empty()) {
    v_submitted_.back() = false;
  }
  if (fault == FenceTestControls::Fault::wrong_kv_dtype && !submit_v_.empty() &&
      v_submitted_[0]) {
    submit_v_[0] = mlx::core::astype(submit_v_[0], mlx::core::float32);
  }

  std::vector<mlx::core::array> roots;
  roots.reserve(submit_k_.size() + submit_v_.size() +
                (submit_output_.has_value() ? 1u : 0u));
  for (const mlx::core::array &root : submit_k_) {
    roots.push_back(root);
  }
  for (std::size_t index = 0; index < submit_v_.size(); ++index) {
    if (v_submitted_[index]) {
      roots.push_back(submit_v_[index]);
    }
  }
  if (submit_output_.has_value()) {
    roots.push_back(*submit_output_);
  }

  try {
    context.submit(roots);
  } catch (const std::bad_alloc &) {
    observation_.enqueue_status = StatusCode::resource_exhausted;
    enqueued_ = false;
    return fail<void>(
        Error(StatusCode::resource_exhausted, "dense enqueue allocation"));
  } catch (...) {
    observation_.enqueue_status = StatusCode::internal_invariant;
    enqueued_ = false;
    return fail<void>(
        Error(StatusCode::internal_invariant, "dense enqueue failed"));
  }
  observation_.enqueue_status = StatusCode::ok;
  enqueued_ = true;

  if (fence_test_controls().fault() ==
      FenceTestControls::Fault::post_enqueue_barrier) {
    fence_test_controls().pause_after_enqueue();
  }
  return ok();
}

void DenseEvent::count_availability() noexcept {
  observation_.available_k = 0;
  for (const mlx::core::array &root : submit_k_) {
    if (root.is_available()) {
      observation_.available_k += 1;
    }
  }
  observation_.available_v = 0;
  for (std::size_t index = 0; index < submit_v_.size(); ++index) {
    if (v_submitted_[index] && submit_v_[index].is_available()) {
      observation_.available_v += 1;
    }
  }
  observation_.available_outputs = 0;
  if (observation_.expected_outputs != 0 && submit_output_.has_value() &&
      submit_output_->is_available()) {
    observation_.available_outputs = 1;
  }
}

Status DenseEvent::observe(MlxContext &context) {
  if (observed_) {
    return status_ == StatusCode::ok ? ok() : fail<void>(Error(status_));
  }
  observed_ = true;

  bool synchronized = false;
  if (fence_test_controls().fault() !=
      FenceTestControls::Fault::skip_synchronize) {
    try {
      context.synchronize();
      synchronized = true;
      observation_.synchronize_status = StatusCode::ok;
    } catch (const std::bad_alloc &) {
      observation_.synchronize_status = StatusCode::resource_exhausted;
    } catch (...) {
      observation_.synchronize_status = StatusCode::internal_invariant;
    }
  }
  observation_.synchronized = synchronized;
  count_availability();

  bool geometry_ok = true;
  observation_.kv_dtype_mismatches = 0;
  if (expected_root_dtype_.has_value()) {
    const auto check_root = [&](const mlx::core::array &root,
                                bool submitted) noexcept {
      if (!submitted) {
        return;
      }
      if (root.dtype() != *expected_root_dtype_) {
        observation_.kv_dtype_mismatches += 1;
      }
      const mlx::core::Shape &shape = root.shape();
      if (shape.size() != 4 || shape[0] != 1 ||
          shape[1] != static_cast<int>(observation_.kv_heads) ||
          shape[2] != static_cast<int>(expected_capacity_) ||
          shape[3] != static_cast<int>(observation_.head_dim)) {
        geometry_ok = false;
      }
    };
    for (const mlx::core::array &root : submit_k_) {
      check_root(root, true);
    }
    for (std::size_t index = 0; index < submit_v_.size(); ++index) {
      check_root(submit_v_[index], v_submitted_[index]);
    }
  }
  observation_.root_geometry_ok = geometry_ok;

  if (!enqueued_) {
    status_ = StatusCode::internal_invariant;
  } else if (!synchronized) {
    // Availability alone is not a fence: it was never synchronized, or a
    // synchronization failure leaves the command unproven. Both fail closed.
    status_ = observation_.synchronize_status == StatusCode::ok
                  ? StatusCode::internal_invariant
                  : observation_.synchronize_status;
  } else if (observation_.synchronize_status != StatusCode::ok) {
    status_ = observation_.synchronize_status;
  } else if (!geometry_ok) {
    status_ = StatusCode::internal_invariant;
  } else if (observation_.kv_dtype_mismatches != 0) {
    status_ = StatusCode::unsupported_capability;
  } else if (observation_.available_k != observation_.expected_k ||
             observation_.available_v != observation_.expected_v ||
             observation_.available_outputs != observation_.expected_outputs) {
    status_ = StatusCode::internal_invariant;
  } else {
    status_ = StatusCode::ok;
  }
  observation_.observe_status = status_;

  if (status_ != StatusCode::ok) {
    return fail<void>(Error(status_, "dense fence not proven"));
  }

  // Every expected root is proven available. Only now may the values be read
  // back for parity observation. This proves the fence; it does not claim the
  // owner committed or suppressed the step.
  observation_.fence_sequence = next_fence_sequence();
  observation_.fence_proven = true;
  fence_proven_ = true;
  notify_stage(FenceStage::fenced);
  try {
    if (FenceObserver *observer = fence_observer_for_test();
        observer != nullptr && observer->wants_kv_readback()) {
      observation_.k_roots.clear();
      observation_.v_roots.clear();
      for (const mlx::core::array &root : step_.k_roots) {
        observation_.k_roots.push_back(read_back_available(root));
      }
      for (const mlx::core::array &root : step_.v_roots) {
        observation_.v_roots.push_back(read_back_available(root));
      }
    }
    if (step_.logits.has_value()) {
      observation_.logits = read_back_available(*step_.logits);
    }
  } catch (const std::bad_alloc &) {
    status_ = StatusCode::resource_exhausted;
    observation_.observe_status = status_;
    // The fence itself was proven, but the payload cannot be delivered.
    return fail<void>(Error(status_, "dense readback allocation"));
  }
  return ok();
}

} // namespace edgellm::mlx_backend

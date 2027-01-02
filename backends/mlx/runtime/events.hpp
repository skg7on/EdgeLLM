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

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include <mlx/mlx.h>

#include <edgellm/types.hpp>

#include "model/decoder.hpp"
#include "runtime/context.hpp"

namespace edgellm::mlx_backend {

// The ordered observations of one fenced dense step. They are kept separate on
// purpose: enqueue return, synchronization return and root availability are
// distinct facts, and a successful readback is never evidence that an earlier
// observation succeeded.
enum class FenceStage : std::uint8_t {
  fenced,  // synchronization and every expected root were proven available
  retired, // the event's roots were physically released
};

struct FenceObservation {
  // Monotonic process-wide tickets. Physical submit precedes the proven fence,
  // which precedes retirement of the owned roots. The owner's commit or
  // suppression decision is recorded separately by the driver; the backend
  // never infers it from root availability.
  std::uint64_t submit_sequence = 0;
  std::uint64_t fence_sequence = 0;
  std::uint64_t retirement_sequence = 0;

  // Physical plan identity of the step that produced this destination. A
  // direct destination test with no engine request leaves these zero; the
  // native engine path stamps the real RequestKey and plan epoch.
  std::uint32_t request_slot = 0;
  std::uint32_t request_generation = 0;
  std::uint64_t plan_epoch = 0;

  StatusCode enqueue_status = StatusCode::ok;
  StatusCode synchronize_status = StatusCode::ok;
  StatusCode observe_status = StatusCode::ok;

  bool submitted = false;
  bool synchronized = false;
  bool fence_proven = false;
  bool retired = false;
  std::uint32_t early_releases = 0;
  // Qwen capacity-root audit: shape/geometry and physical KV dtype counts
  // observed after synchronization and before the fence is proven.
  bool root_geometry_ok = false;
  std::uint32_t kv_dtype_mismatches = 0;
  std::uint32_t root_capacity = 0;

  // The independently counted expectation and the availability actually
  // observed over the submitted roots.
  std::size_t expected_k = 0;
  std::size_t expected_v = 0;
  std::size_t expected_outputs = 0;
  std::size_t available_k = 0;
  std::size_t available_v = 0;
  std::size_t available_outputs = 0;

  // Geometry of the step, for parity checks.
  std::uint32_t layers = 0;
  std::uint32_t kv_heads = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t prior_kv = 0;
  std::uint32_t q_len = 0;
  std::vector<TokenId> tokens;

  // Host copies taken only after every expected root was proven available.
  std::vector<std::vector<float>> k_roots;
  std::vector<std::vector<float>> v_roots;
  std::vector<float> logits;
};

// Backend-private test observer installed on the actual fenced destination. It
// is process-wide because the registration owns the destination; the portable
// core never sees it. Setting a null observer disables all host copies.
class FenceObserver {
public:
  FenceObserver() = default;
  FenceObserver(const FenceObserver &) = delete;
  FenceObserver &operator=(const FenceObserver &) = delete;
  virtual ~FenceObserver() = default;

  // Called exactly once per event, when the event (and its roots) is released.
  // Implementations must not throw.
  virtual void on_fence(const FenceObservation &observation) noexcept = 0;

  // Called at each distinct fence stage. Default no-op; test drivers use this
  // to record fence proof and physical retirement separately from the owner's
  // commit or suppression decision.
  virtual void on_fence_stage(const FenceObservation &observation,
                              FenceStage stage) noexcept {
    (void)observation;
    (void)stage;
  }

  // Whether the fence observation should copy every K/V root back to host
  // memory. Default true for the M1 parity fixtures; the large capacity Qwen
  // path returns false so only the selected logits are converted for sampling.
  virtual bool wants_kv_readback() const noexcept { return true; }
};

// Installs `observer` and returns the previous one. Thread-safe.
FenceObserver *set_fence_observer_for_test(FenceObserver *observer) noexcept;

// Current observer without changing it.
FenceObserver *fence_observer_for_test() noexcept;

// Next ticket from the process-wide monotonic observation counter.
std::uint64_t next_fence_sequence() noexcept;

// Test-only fault injection and a controlled barrier after enqueue. The
// controls are read on the worker thread; arming one is not itself evidence of
// a defect, but each one must withhold success.
class FenceTestControls {
public:
  enum class Fault {
    none,
    missing_last_v,       // submit every root except the final V root
    skip_synchronize,     // never synchronize, even if availability is true
    wrong_kv_dtype,       // submit one V root with the wrong physical dtype
    post_enqueue_barrier, // pause after enqueue until released
  };

  void arm(Fault fault);
  void disarm();
  [[nodiscard]] Fault fault() const;

  // Pauses when the post-enqueue barrier is armed. Returns immediately
  // otherwise. Never blocks the test thread.
  void pause_after_enqueue();
  [[nodiscard]] bool wait_barrier_entered(std::chrono::milliseconds timeout);
  void release_barrier();

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  Fault fault_ = Fault::none;
  bool barrier_entered_ = false;
  bool barrier_released_ = false;
};

FenceTestControls &fence_test_controls() noexcept;

// Owns one prepared dense candidate: the full K/V roots and the optional
// selected logits. `enqueue` hands the roots to the context; `observe` is the
// only place a fence is proven. Roots are retained until the event is released,
// so a failed enqueue is never silently discarded.
class DenseEvent {
public:
  DenseEvent(MlxStep step, std::uint32_t layers, std::uint32_t kv_heads,
             std::uint32_t head_dim, std::uint32_t prior_kv,
             std::uint32_t q_len, std::vector<TokenId> tokens,
             std::uint32_t request_slot = 0,
             std::uint32_t request_generation = 0, std::uint64_t plan_epoch = 0,
             std::optional<mlx::core::Dtype> expected_root_dtype = std::nullopt,
             std::uint32_t expected_capacity = 0);
  DenseEvent(const DenseEvent &) = delete;
  DenseEvent &operator=(const DenseEvent &) = delete;
  DenseEvent(DenseEvent &&) = delete;
  DenseEvent &operator=(DenseEvent &&) = delete;
  ~DenseEvent();

  // Submits every owned root through `async_eval`. An exception is recorded as
  // an unproven enqueue; the roots stay owned.
  [[nodiscard]] Status enqueue(MlxContext &context);

  // Synchronizes and requires every expected root to be available before any
  // host readback. Idempotent: a repeat returns the same typed status.
  [[nodiscard]] Status observe(MlxContext &context);

  [[nodiscard]] const FenceObservation &observation() const noexcept {
    return observation_;
  }
  [[nodiscard]] const MlxStep &step() const noexcept { return step_; }
  [[nodiscard]] bool fence_proven() const noexcept { return fence_proven_; }
  [[nodiscard]] const std::vector<float> &logits() const noexcept {
    return observation_.logits;
  }

private:
  void count_availability() noexcept;
  void notify_observer() noexcept;
  void notify_stage(FenceStage stage) noexcept;

  MlxStep step_;
  // The submitted root list is counted per category; the missing-root control
  // omits one V layer without shifting the others into its place.
  std::vector<mlx::core::array> submit_k_;
  std::vector<mlx::core::array> submit_v_;
  std::vector<bool> v_submitted_;
  std::optional<mlx::core::array> submit_output_;
  std::optional<mlx::core::Dtype> expected_root_dtype_;
  std::uint32_t expected_capacity_ = 0;
  bool enqueued_ = false;
  bool observed_ = false;
  bool fence_proven_ = false;
  StatusCode status_ = StatusCode::ok;
  FenceObservation observation_;
};

} // namespace edgellm::mlx_backend

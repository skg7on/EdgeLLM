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

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include <edgellm/types.hpp>

namespace edgellm {

// OS pressure observation independent of the tracked byte ledger.
enum class PressureLevel : std::uint8_t {
  normal = 0,
  warning = 1,
  critical = 2,
};

// One owner-injected observation sample. A sample that is not fresh, has no
// footprint reading or is safety-blocked can never resume admission.
struct PressureSample {
  bool fresh = false;
  bool footprint_available = false;
  std::uint64_t footprint_bytes = 0;
  bool pressure_available = false;
  PressureLevel pressure = PressureLevel::normal;
  // An unresolved safety block (for example a quarantined physical prefix or
  // incomplete cleanup) holds admission paused even below the low watermark.
  bool safety_blocked = false;
};

// Validated hysteresis thresholds in footprint bytes.
struct PressureLimits {
  std::uint64_t high_bytes = 0;
  std::uint64_t low_bytes = 0;
};

// One low-priority preemption candidate supplied by the owner. Eligibility is
// deliberate: only fenced, Runnable, retained-history low-priority sessions
// without a pending close or quarantine can be selected.
struct PressureVictim {
  bool low_priority = false;
  bool fenced_runnable = false;
  bool has_retained_history = false;
  bool pending_close = false;
  bool quarantined = false;
  // Smaller values are more important; the lowest-priority victim has the
  // largest value. Ties break toward the oldest victim (largest age).
  std::uint32_t priority = 0;
  std::uint64_t age = 0;
};

// Ordered remediation stages attempted after admission pauses, in order. The
// owner reassesses after each stage before advancing to the next.
enum class PressureStage : std::uint8_t {
  disable_overlap = 0,
  trim_scratch = 1,
  evict_cache = 2,
  preempt_session = 3,
};

inline constexpr std::array<PressureStage, 4> kPressureRemediationOrder{
    PressureStage::disable_overlap, PressureStage::trim_scratch,
    PressureStage::evict_cache, PressureStage::preempt_session};

// Outcome of one observation. `paused` is the admission state after applying
// this sample. `resumed` is true only on the paused -> open transition.
// `victim` names the selected low-priority preemption victim (if any); when
// pressure persists and no victim is eligible, `no_victim` is true.
struct PressureDecision {
  bool paused = false;
  bool resumed = false;
  bool triggered = false;
  bool resume_blocked_by_safety = false;
  std::optional<std::size_t> victim;
  bool no_victim = false;
};

// Pure admission-pressure policy with hysteresis: pause when footprint reaches
// the high watermark or the OS reports warning/critical pressure; resume only
// on a fresh normal sample strictly below the low watermark after safety
// blocks clear. The governor never touches device state; the owner applies the
// selected remediation stages and preemption victim.
class BudgetGovernor {
public:
  [[nodiscard]] static Result<BudgetGovernor> from(PressureLimits limits);

  [[nodiscard]] PressureDecision
  observe(const PressureSample &sample,
          std::span<const PressureVictim> victims);

  [[nodiscard]] bool paused() const noexcept { return paused_; }
  [[nodiscard]] const PressureLimits &limits() const noexcept {
    return limits_;
  }

private:
  BudgetGovernor(PressureLimits limits) noexcept : limits_(limits) {}

  PressureLimits limits_{};
  bool paused_ = false;
};

} // namespace edgellm

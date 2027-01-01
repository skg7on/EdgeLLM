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

#include "state/budget_governor.hpp"

#include <limits>

namespace edgellm {
namespace {

[[nodiscard]] bool eligible_victim(const PressureVictim &victim) noexcept {
  return victim.low_priority && victim.fenced_runnable &&
         victim.has_retained_history && !victim.pending_close &&
         !victim.quarantined;
}

// Lowest priority (largest priority value) first, oldest eligible second.
[[nodiscard]] bool victim_precedes(const PressureVictim &left,
                                   const PressureVictim &right,
                                   std::uint64_t left_age,
                                   std::uint64_t right_age) noexcept {
  if (left.priority != right.priority) {
    return left.priority > right.priority;
  }
  return left_age > right_age;
}

} // namespace

Result<BudgetGovernor> BudgetGovernor::from(PressureLimits limits) {
  if (limits.high_bytes == 0 || limits.low_bytes == 0) {
    return fail<BudgetGovernor>(
        Error(StatusCode::invalid_argument,
              "pressure governor: thresholds must be positive"));
  }
  if (limits.low_bytes >= limits.high_bytes) {
    return fail<BudgetGovernor>(
        Error(StatusCode::invalid_argument,
              "pressure governor: low watermark must be below high watermark"));
  }
  return ok(BudgetGovernor(limits));
}

PressureDecision
BudgetGovernor::observe(const PressureSample &sample,
                        std::span<const PressureVictim> victims) {
  PressureDecision decision;
  const bool high_footprint = sample.footprint_available &&
                              sample.footprint_bytes >= limits_.high_bytes;
  const bool os_pressure =
      sample.pressure_available && sample.pressure != PressureLevel::normal;
  const bool pause_trigger = high_footprint || os_pressure;

  if (!paused_ && pause_trigger) {
    paused_ = true;
    decision.triggered = true;
  }

  if (paused_ && !pause_trigger) {
    // Recovery needs a fresh, normal, available sample strictly below the low
    // watermark with no unresolved safety block.
    const bool fresh_normal = sample.fresh && sample.footprint_available &&
                              sample.footprint_bytes < limits_.low_bytes &&
                              (!sample.pressure_available ||
                               sample.pressure == PressureLevel::normal);
    if (fresh_normal && !sample.safety_blocked) {
      paused_ = false;
      decision.resumed = true;
    } else if (fresh_normal && sample.safety_blocked) {
      decision.resume_blocked_by_safety = true;
    }
  }

  decision.paused = paused_;
  if (paused_) {
    decision.triggered = decision.triggered || pause_trigger;
    std::size_t best = 0;
    bool have_best = false;
    for (std::size_t index = 0; index < victims.size(); ++index) {
      const PressureVictim &candidate = victims[index];
      if (!eligible_victim(candidate)) {
        continue;
      }
      if (!have_best) {
        best = index;
        have_best = true;
      } else if (victim_precedes(candidate, victims[best], candidate.age,
                                 victims[best].age)) {
        best = index;
      }
    }
    if (have_best) {
      decision.victim = best;
    } else {
      decision.no_victim = true;
    }
  }
  return decision;
}

} // namespace edgellm

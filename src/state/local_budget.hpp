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

#include <edgellm/types.hpp>

#include "model/checked_arith.hpp"

namespace edgellm {

// Incremental cost of one admission, mirroring RFC §14.3 / ADR 0005 §2. M1.02
// keeps `required_free_slots` at zero; M2.04 replaces this single-request
// budget with the engine-wide ledger and slot occupancy.
struct MemoryEstimate {
  std::uint64_t extra_resident_bytes = 0;
  std::uint64_t extra_peak_temp_bytes = 0;
  std::uint64_t required_free_slots = 0;
  std::uint64_t confidence_margin = 0;
};

// A single-request byte budget over tracked allocations, not a promise that OS
// process footprint is bounded. `reserve` runs the checked-addition admission
// predicate and rejects any sum that would wrap uint64 rather than saturating
// into an accidental acceptance. While a reservation is outstanding its
// transient peak and confidence margin are both held in `reserved_peak_`;
// `commit` releases that held peak and `release` returns physically freed
// resident bytes. `rollback` reverses a reservation that never transferred.
class LocalBudget {
public:
  explicit LocalBudget(std::uint64_t application_limit)
      : limit_(application_limit) {}

  [[nodiscard]] std::uint64_t application_limit() const noexcept {
    return limit_;
  }
  [[nodiscard]] std::uint64_t charged_resident_bytes() const noexcept {
    return charged_resident_;
  }
  [[nodiscard]] std::uint64_t reserved_peak_bytes() const noexcept {
    return reserved_peak_;
  }

  Status reserve(const MemoryEstimate &estimate) {
    auto total =
        detail::checked_add(charged_resident_, estimate.extra_resident_bytes,
                            "local budget: resident");
    if (total) {
      total = detail::checked_add(total.value(), reserved_peak_,
                                  "local budget: outstanding peak");
    }
    if (total) {
      total = detail::checked_add(total.value(), estimate.extra_peak_temp_bytes,
                                  "local budget: temporary peak");
    }
    if (total) {
      total = detail::checked_add(total.value(), estimate.confidence_margin,
                                  "local budget: confidence margin");
    }
    if (!total) {
      return fail<void>(total.error());
    }
    if (total.value() > limit_) {
      return fail<void>(Error(StatusCode::resource_exhausted,
                              "local budget: reservation exceeds application "
                              "limit"));
    }
    // The checked sum above proves both increments cannot wrap.
    charged_resident_ += estimate.extra_resident_bytes;
    reserved_peak_ += held_peak(estimate);
    return ok();
  }

  // Called after the reserved work binds and materializes: the transient peak
  // and its confidence margin are no longer needed.
  void commit(const MemoryEstimate &estimate) noexcept {
    release_held_peak(estimate);
  }

  // Called after owned arrays are physically freed (post-drain).
  void release(const MemoryEstimate &estimate) noexcept {
    charged_resident_ =
        subtract_floor(charged_resident_, estimate.extra_resident_bytes);
  }

  // Reverses a reserve whose work never transferred: both the resident delta
  // and the held peak are returned exactly once. This path calls no backend.
  void rollback(const MemoryEstimate &estimate) noexcept {
    release_held_peak(estimate);
    release(estimate);
  }

private:
  // Peak bytes held for as long as the reservation is outstanding.
  [[nodiscard]] static std::uint64_t
  held_peak(const MemoryEstimate &estimate) noexcept {
    return estimate.extra_peak_temp_bytes + estimate.confidence_margin;
  }

  [[nodiscard]] static std::uint64_t
  subtract_floor(std::uint64_t value, std::uint64_t amount) noexcept {
    return value >= amount ? value - amount : 0;
  }

  void release_held_peak(const MemoryEstimate &estimate) noexcept {
    reserved_peak_ = subtract_floor(reserved_peak_, held_peak(estimate));
  }

  std::uint64_t limit_;
  std::uint64_t charged_resident_ = 0;
  std::uint64_t reserved_peak_ = 0;
};

} // namespace edgellm

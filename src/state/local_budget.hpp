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
#include <limits>

#include <edgellm/types.hpp>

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
// predicate; `commit` folds a reserved peak into resident and releases the
// transient part; `release` returns physically freed resident bytes. All
// arithmetic saturates so an overflow can never under-report a charge.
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
    std::uint64_t total =
        sat_add(charged_resident_, estimate.extra_resident_bytes);
    total = sat_add(total, reserved_peak_);
    total = sat_add(total, estimate.extra_peak_temp_bytes);
    total = sat_add(total, estimate.confidence_margin);
    if (total > limit_) {
      return fail<void>(Error(StatusCode::resource_exhausted,
                              "local budget: reservation exceeds application "
                              "limit"));
    }
    charged_resident_ =
        sat_add(charged_resident_, estimate.extra_resident_bytes);
    reserved_peak_ = sat_add(reserved_peak_, estimate.extra_peak_temp_bytes);
    return ok();
  }

  // Called after the reserved work binds and materializes: the transient peak
  // reservation is no longer needed.
  void commit(const MemoryEstimate &estimate) {
    reserved_peak_ = reserved_peak_ >= estimate.extra_peak_temp_bytes
                         ? reserved_peak_ - estimate.extra_peak_temp_bytes
                         : 0;
  }

  // Called after owned arrays are physically freed (post-drain).
  void release(const MemoryEstimate &estimate) {
    charged_resident_ = charged_resident_ >= estimate.extra_resident_bytes
                            ? charged_resident_ - estimate.extra_resident_bytes
                            : 0;
  }

private:
  static std::uint64_t sat_add(std::uint64_t left, std::uint64_t right) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    return left + right;
  }

  std::uint64_t limit_;
  std::uint64_t charged_resident_ = 0;
  std::uint64_t reserved_peak_ = 0;
};

} // namespace edgellm

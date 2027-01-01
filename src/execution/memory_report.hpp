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

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/types.hpp>

#include "state/allocator.hpp"
#include "state/memory_estimate.hpp"

namespace edgellm {

// Storage bounds shared with the built-in backend MemoryTracker
// (backends/common/memory_report.hpp). The core reserves the per-device
// tracker's table and the worker's simultaneous report buffers in the static
// host baseline before any device is opened, so both sides use these values.
inline constexpr std::size_t kMemoryTrackerMaxAllocations = 128;
inline constexpr std::size_t kMemoryTrackerMaxChanges = 512;
// Per-allocation slot allowance covering subject, serial, generation, class
// and capacity with alignment padding.
inline constexpr std::size_t kMemoryTrackerSlotBytes = 48;
// Fixed tracker counters (device lifetime, live/peak/high-water bytes, serial
// and log indices).
inline constexpr std::size_t kMemoryTrackerCounterBytes = 128;

[[nodiscard]] constexpr std::size_t memory_tracker_storage_bytes() noexcept {
  return kMemoryTrackerMaxAllocations * kMemoryTrackerSlotBytes +
         kMemoryTrackerMaxChanges * sizeof(ellm_memory_change) +
         kMemoryTrackerCounterBytes;
}

// Validated, bounded, owned copy of one ELLM_FEATURE_MEMORY_REPORT response.
// `from` proves the descriptor size, tag, reserved fields, pointer/count
// pairs, device owner, change-record generations and monotonic serials before
// adopting any fact, so a malformed or stale backend report can never reach
// the ledger.
class MemoryReport {
public:
  enum class Kind : std::uint8_t { quote_load, changes, sample };

  static constexpr std::size_t kMaxChanges = 256;
  static constexpr std::size_t kMaxPathBytes = 4096;

  struct Change {
    std::uint64_t serial = 0;
    std::uint64_t device_lifetime = 0;
    ellm_handle subject = ELLM_HANDLE_INVALID;
    std::uint64_t subject_serial = 0;
    AllocationId backing{};
    std::uint32_t kind = 0;
    AllocationClass cls = AllocationClass::host;
    std::uint64_t capacity_bytes = 0;

    [[nodiscard]] bool operator==(const Change &) const noexcept = default;
  };

  struct Sample {
    std::uint64_t device_lifetime = 0;
    std::uint64_t serial = 0;
    std::uint32_t available = 0;
    std::uint32_t pressure_level = 0;
    std::uint64_t active_bytes = 0;
    std::uint64_t cache_bytes = 0;
    std::uint64_t peak_bytes = 0;
    std::uint64_t owned_device_bytes = 0;
    std::uint64_t retained_bytes = 0;
    std::uint64_t reserved_bytes = 0;
    std::uint64_t process_footprint_bytes = 0;
    std::uint64_t swap_bytes = 0;

    [[nodiscard]] bool has(std::uint32_t flag) const noexcept {
      return (available & flag) != 0;
    }
  };

  [[nodiscard]] static Result<MemoryReport>
  from(const ellm_memory_report_desc &desc);

  [[nodiscard]] Kind kind() const noexcept { return kind_; }
  [[nodiscard]] ellm_handle device() const noexcept { return device_; }

  [[nodiscard]] const std::string &manifest_path() const noexcept {
    return manifest_path_;
  }
  [[nodiscard]] const std::string &fixture_path() const noexcept {
    return fixture_path_;
  }
  [[nodiscard]] const MemoryEstimate &quote() const noexcept { return quote_; }

  [[nodiscard]] std::uint64_t acknowledged_serial() const noexcept {
    return acknowledged_serial_;
  }
  [[nodiscard]] std::span<const Change> changes() const noexcept {
    return changes_;
  }

  [[nodiscard]] const Sample &sample() const noexcept { return sample_; }

private:
  Kind kind_ = Kind::changes;
  ellm_handle device_ = ELLM_HANDLE_INVALID;
  std::string manifest_path_;
  std::string fixture_path_;
  MemoryEstimate quote_{};
  std::uint64_t acknowledged_serial_ = 0;
  std::vector<Change> changes_;
  Sample sample_{};
};

} // namespace edgellm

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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include <edgellm/backend/abi.h>

#include "execution/memory_report.hpp"

// Backend-side helpers shared by the built-in memory-report implementations.
// This header stays private to the backend targets: the portable core has its
// own validated `MemoryReport` copy.

namespace edgellm::backend {

// How a telemetry-slot call relates to the ELLM_FEATURE_MEMORY_REPORT
// extension. `absent` is the unchanged legacy telemetry call, `invalid` is a
// malformed or partially extended request, `present` is a validated report
// query whose payload may be read.
enum class ReportExtensionStatus {
  absent,
  invalid,
  present,
};

inline ReportExtensionStatus
report_extension_status(const ellm_telemetry_desc *desc) noexcept {
  if (desc == nullptr) {
    return ReportExtensionStatus::invalid;
  }
  if (desc->header.struct_size ==
      static_cast<std::uint32_t>(sizeof(ellm_telemetry_desc))) {
    return ReportExtensionStatus::absent;
  }
  if (desc->header.struct_size <
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc))) {
    return ReportExtensionStatus::invalid;
  }
  const auto *report = reinterpret_cast<const ellm_memory_report_desc *>(desc);
  if (report->reserved != 0) {
    return ReportExtensionStatus::invalid;
  }
  switch (report->tag) {
  case ELLM_MEMORY_REPORT_QUOTE_LOAD:
  case ELLM_MEMORY_REPORT_CHANGES:
  case ELLM_MEMORY_REPORT_SAMPLE:
    return ReportExtensionStatus::present;
  default:
    return ReportExtensionStatus::invalid;
  }
}

inline const ellm_memory_report_desc *
memory_report_of(const ellm_telemetry_desc *desc) noexcept {
  return reinterpret_cast<const ellm_memory_report_desc *>(desc);
}

static_assert(offsetof(ellm_memory_report_desc, base) == 0,
              "memory report base must be the first member");

// Writes a quote through the caller's estimate record after validating its
// header. Only the known fields are written; the caller's header is preserved.
inline ellm_status write_quote(ellm_memory_estimate *estimate,
                               std::uint64_t resident_delta,
                               std::uint64_t temporary_peak,
                               std::uint64_t slots,
                               std::uint64_t margin) noexcept {
  if (estimate == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (ellm_check_header(&estimate->header, static_cast<std::uint32_t>(
                                               sizeof(ellm_memory_estimate))) !=
      ELLM_STATUS_OK) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  estimate->resident_delta = resident_delta;
  estimate->temporary_peak = temporary_peak;
  estimate->slots = slots;
  estimate->margin = margin;
  return ELLM_STATUS_OK;
}

// Validates the sized model source view for a load quote. Both paths must be
// nonempty views with matching pointer/size pairs; nothing is materialized.
inline bool valid_quote_source(const ellm_model_source *source) noexcept {
  if (source == nullptr) {
    return false;
  }
  if (ellm_check_header(&source->header, static_cast<std::uint32_t>(
                                             sizeof(ellm_model_source))) !=
      ELLM_STATUS_OK) {
    return false;
  }
  if (source->manifest_path_size == 0 || source->fixture_path_size == 0) {
    return false;
  }
  if (source->manifest_path == nullptr || source->fixture_path == nullptr) {
    return false;
  }
  return true;
}

// One device's bounded backing-allocation table and ordered change log. Each
// allocation gets a stable physical identity (device lifetime, arena 0, slot
// index, reuse generation); aliases share that identity rather than adding a
// charge. The table, log, serial and high-water counters are all bounded and
// maintained independently of the legacy aggregate telemetry counters.
class MemoryTracker {
public:
  static constexpr std::size_t kMaxAllocations = kMemoryTrackerMaxAllocations;
  static constexpr std::size_t kMaxChanges = kMemoryTrackerMaxChanges;

  struct Identity {
    std::uint64_t domain = 0;
    std::uint64_t arena = 0;
    std::uint64_t index = 0;
    std::uint64_t generation = 0;
  };

  explicit MemoryTracker(std::uint64_t device_lifetime = 0) noexcept
      : device_lifetime_(device_lifetime) {}

  [[nodiscard]] std::uint64_t device_lifetime() const noexcept {
    return device_lifetime_;
  }
  [[nodiscard]] std::uint64_t live_bytes() const noexcept {
    return live_bytes_;
  }
  [[nodiscard]] std::uint64_t peak_bytes() const noexcept {
    return peak_bytes_;
  }
  [[nodiscard]] std::uint64_t live_allocations() const noexcept {
    return live_allocations_;
  }
  [[nodiscard]] std::uint64_t last_serial() const noexcept {
    return last_serial_;
  }

  // Sum of the capacities of live allocations in one class.
  [[nodiscard]] std::uint64_t
  live_class_bytes(std::uint32_t class_id) const noexcept {
    std::uint64_t total = 0;
    for (const Slot &slot : slots_) {
      if (slot.live && slot.class_id == class_id) {
        total += slot.capacity_bytes;
      }
    }
    return total;
  }

  // Records one new backing allocation and returns its identity. Returns
  // nullopt without recording anything when the bounded allocation table is
  // exhausted, the byte counter would overflow or the serial space is spent.
  [[nodiscard]] std::optional<Identity>
  allocate(ellm_handle subject, std::uint64_t subject_serial,
           std::uint32_t class_id, std::uint64_t capacity_bytes) noexcept {
    if (class_id > ELLM_MEMORY_CLASS_ALLOCATOR_RETAINED ||
        last_serial_ == std::numeric_limits<std::uint64_t>::max()) {
      return std::nullopt;
    }
    if (capacity_bytes >
        std::numeric_limits<std::uint64_t>::max() - live_bytes_) {
      return std::nullopt;
    }
    for (std::size_t index = 0; index < kMaxAllocations; ++index) {
      Slot &slot = slots_[index];
      if (slot.live) {
        continue;
      }
      if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
        continue;
      }
      const std::uint64_t generation = slot.generation + 1;
      slot.live = true;
      slot.generation = generation;
      slot.subject = subject;
      slot.subject_serial = subject_serial;
      slot.class_id = class_id;
      slot.capacity_bytes = capacity_bytes;
      live_bytes_ += capacity_bytes;
      if (live_bytes_ > peak_bytes_) {
        peak_bytes_ = live_bytes_;
      }
      ++live_allocations_;
      const Identity identity{device_lifetime_, 0, index, generation};
      append(ELLM_MEMORY_CHANGE_ALLOCATION, subject, subject_serial, identity,
             class_id, capacity_bytes);
      return identity;
    }
    return std::nullopt;
  }

  // Adds one ALIAS / RETAIN change for an existing live identity.
  void alias(ellm_handle subject, std::uint64_t subject_serial,
             const Identity &identity) noexcept {
    record_existing(ELLM_MEMORY_CHANGE_ALIAS, subject, subject_serial,
                    identity);
  }
  void retain(ellm_handle subject, std::uint64_t subject_serial,
              const Identity &identity) noexcept {
    record_existing(ELLM_MEMORY_CHANGE_RETAIN, subject, subject_serial,
                    identity);
  }

  // Marks the charge logically retired without freeing its bytes.
  void retire(ellm_handle subject, std::uint64_t subject_serial,
              const Identity &identity) noexcept {
    record_existing(ELLM_MEMORY_CHANGE_RETIRE, subject, subject_serial,
                    identity);
  }

  // Records physical release of one identity and frees its bounded slot.
  bool release(ellm_handle subject, std::uint64_t subject_serial,
               const Identity &identity) noexcept {
    Slot *slot = find(identity);
    if (slot == nullptr) {
      return false;
    }
    append(ELLM_MEMORY_CHANGE_RETIRE, subject, subject_serial, identity,
           slot->class_id, slot->capacity_bytes);
    append(ELLM_MEMORY_CHANGE_PHYSICAL_RELEASE, subject, subject_serial,
           identity, slot->class_id, slot->capacity_bytes);
    live_bytes_ = slot->capacity_bytes <= live_bytes_
                      ? live_bytes_ - slot->capacity_bytes
                      : 0;
    if (live_allocations_ > 0) {
      --live_allocations_;
    }
    const std::uint64_t generation = slot->generation;
    *slot = Slot{};
    slot->generation = generation;
    return true;
  }

  // Retires and physically releases every live allocation owned by `subject`.
  std::size_t release_subject(ellm_handle subject,
                              std::uint64_t subject_serial) noexcept {
    std::size_t released = 0;
    for (std::size_t index = 0; index < kMaxAllocations; ++index) {
      Slot &slot = slots_[index];
      if (!slot.live || slot.subject != subject) {
        continue;
      }
      const Identity identity{device_lifetime_, 0, index, slot.generation};
      if (release(subject, subject_serial, identity)) {
        ++released;
      }
    }
    return released;
  }

  // Releases every remaining live allocation during verified device teardown.
  std::size_t release_all(ellm_handle subject,
                          std::uint64_t subject_serial) noexcept {
    std::size_t released = 0;
    for (std::size_t index = 0; index < kMaxAllocations; ++index) {
      Slot &slot = slots_[index];
      if (!slot.live) {
        continue;
      }
      const Identity identity{device_lifetime_, 0, index, slot.generation};
      if (release(subject, subject_serial, identity)) {
        ++released;
      }
    }
    return released;
  }

  // Answers the `changes` query. Records are copied in ascending serial order
  // for every serial greater than `acknowledged_serial`. A short output
  // buffer reports the required count and returns resource_exhausted without
  // truncating or changing the log; a gap caused by bounded-log overflow, an
  // acknowledgement ahead of the history or a malformed descriptor fails
  // closed. On success, records with serial <= acknowledged_serial are pruned.
  [[nodiscard]] ellm_status
  copy_changes(const ellm_memory_report_desc &report) noexcept {
    if (report.change_count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (report.change_capacity != 0 && report.changes == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const std::uint64_t acknowledged = report.acknowledged_serial;
    if (acknowledged > last_serial_) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (dropped_until_ > acknowledged) {
      return ELLM_STATUS_INTERNAL_INVARIANT;
    }
    std::uint64_t pending = 0;
    for (std::size_t offset = 0; offset < count_; ++offset) {
      const ellm_memory_change &change = log_[(head_ + offset) % kMaxChanges];
      if (change.serial > acknowledged) {
        ++pending;
      }
    }
    *report.change_count_out = pending;
    if (report.change_capacity < pending) {
      return pending == 0 ? ELLM_STATUS_OK : ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    std::uint64_t written = 0;
    for (std::size_t offset = 0; offset < count_; ++offset) {
      const ellm_memory_change &change = log_[(head_ + offset) % kMaxChanges];
      if (change.serial > acknowledged) {
        report.changes[written] = change;
        ++written;
      }
    }
    *report.change_count_out = written;
    while (count_ > 0 && log_[head_].serial <= acknowledged) {
      head_ = (head_ + 1) % kMaxChanges;
      --count_;
    }
    return ELLM_STATUS_OK;
  }

  // Fills a sample from the tracked live and high-water byte counters. Only
  // observations this tracker actually maintains are marked available.
  void fill_sample(ellm_memory_sample &sample) const noexcept {
    sample.device_lifetime = device_lifetime_;
    sample.serial = last_serial_;
    sample.available = ELLM_MEMORY_SAMPLE_ACTIVE | ELLM_MEMORY_SAMPLE_PEAK;
    sample.pressure_level = 0;
    sample.active_bytes = live_bytes_;
    sample.cache_bytes = 0;
    sample.peak_bytes = peak_bytes_;
    sample.owned_device_bytes = 0;
    sample.retained_bytes = 0;
    sample.reserved_bytes = 0;
    sample.process_footprint_bytes = 0;
    sample.swap_bytes = 0;
  }

private:
  struct Slot {
    ellm_handle subject = ELLM_HANDLE_INVALID;
    std::uint64_t subject_serial = 0;
    std::uint64_t generation = 0;
    std::uint64_t capacity_bytes = 0;
    std::uint32_t class_id = 0;
    bool live = false;
  };

  [[nodiscard]] Slot *find(const Identity &identity) noexcept {
    if (identity.index >= kMaxAllocations) {
      return nullptr;
    }
    Slot &slot = slots_[identity.index];
    if (!slot.live || slot.generation != identity.generation ||
        identity.domain != device_lifetime_ || identity.arena != 0) {
      return nullptr;
    }
    return &slot;
  }

  void record_existing(std::uint32_t kind, ellm_handle subject,
                       std::uint64_t subject_serial,
                       const Identity &identity) noexcept {
    const Slot *slot = find(identity);
    if (slot == nullptr) {
      return;
    }
    append(kind, subject, subject_serial, identity, slot->class_id,
           slot->capacity_bytes);
  }

  void append(std::uint32_t kind, ellm_handle subject,
              std::uint64_t subject_serial, const Identity &identity,
              std::uint32_t class_id, std::uint64_t capacity_bytes) noexcept {
    if (last_serial_ == std::numeric_limits<std::uint64_t>::max()) {
      return;
    }
    if (count_ == kMaxChanges) {
      // The bounded log is full: discard the oldest unacknowledged record and
      // remember its serial so a later query inside the lost range fails
      // closed instead of silently skipping facts.
      dropped_until_ = log_[head_].serial;
      head_ = (head_ + 1) % kMaxChanges;
      --count_;
    }
    ellm_memory_change change{};
    change.serial = ++last_serial_;
    change.device_lifetime = device_lifetime_;
    change.subject = subject;
    change.subject_serial = subject_serial;
    change.domain = identity.domain;
    change.arena = identity.arena;
    change.index = identity.index;
    change.generation = identity.generation;
    change.capacity_bytes = capacity_bytes;
    change.kind = kind;
    change.class_id = class_id;
    change.reserved = 0;
    log_[(head_ + count_) % kMaxChanges] = change;
    ++count_;
  }

  std::uint64_t device_lifetime_ = 0;
  std::uint64_t live_bytes_ = 0;
  std::uint64_t peak_bytes_ = 0;
  std::uint64_t live_allocations_ = 0;
  std::uint64_t last_serial_ = 0;
  std::uint64_t dropped_until_ = 0;
  std::uint64_t head_ = 0;
  std::uint64_t count_ = 0;
  std::array<Slot, kMaxAllocations> slots_{};
  std::array<ellm_memory_change, kMaxChanges> log_{};
};

static_assert(sizeof(MemoryTracker) <= memory_tracker_storage_bytes(),
              "MemoryTracker exceeds the host baseline report allowance");

} // namespace edgellm::backend

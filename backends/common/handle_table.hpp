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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <vector>

#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/types.hpp>

// Backend-side live-record table. This header is deliberately not reachable
// from the portable core: the core adapter validates only kind and owner and
// leaves liveness, generation and parent checks to the allocating backend.
// One table belongs to one backend instance with a single submission owner, so
// the table itself is not synchronized. Owner IDs are process-wide because two
// backends must never issue the same owner bits to the same client.

namespace edgellm::backend {

// Process-wide allocator of the 8-bit owner field. A live owner is unique, and
// a released owner is reused only with a higher generation base so handles
// issued before the release can never alias a new record.
class OwnerIdAllocator {
public:
  struct Lease {
    std::uint32_t owner = 0;
    std::uint32_t generation_base = 0;
  };

  static OwnerIdAllocator &process();

  OwnerIdAllocator(const OwnerIdAllocator &) = delete;
  OwnerIdAllocator &operator=(const OwnerIdAllocator &) = delete;

  // Returns the lowest free owner not permanently retired, with a generation
  // base above that owner's recorded high water. Fails closed with
  // resource_exhausted when no safe owner remains.
  [[nodiscard]] Result<Lease> acquire();

  // Releases a live owner and records the highest generation it issued. The
  // next lease starts at `generation_high_water + 1`; an owner whose next base
  // would not fit the 20-bit generation field is retired forever.
  void release(std::uint32_t owner,
               std::uint32_t generation_high_water) noexcept;

private:
  OwnerIdAllocator() noexcept = default;

  struct Slot {
    std::uint32_t high_water = 0;
    bool live = false;
    bool retired = false;
  };

  static constexpr std::size_t kOwnerCount = std::size_t{1}
                                             << ELLM_HANDLE_OWNER_BITS;
  static constexpr std::uint32_t kGenerationLimit =
      std::uint32_t{1} << ELLM_HANDLE_GENERATION_BITS;

  std::array<Slot, kOwnerCount> slots_{};
  std::mutex mutex_;
};

inline OwnerIdAllocator &OwnerIdAllocator::process() {
  static OwnerIdAllocator allocator;
  return allocator;
}

inline Result<OwnerIdAllocator::Lease> OwnerIdAllocator::acquire() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (std::size_t index = 1; index < slots_.size(); ++index) {
    Slot &slot = slots_[index];
    if (slot.live || slot.retired) {
      continue;
    }
    const std::uint64_t next = static_cast<std::uint64_t>(slot.high_water) + 1u;
    if (next >= kGenerationLimit) {
      slot.retired = true;
      continue;
    }
    slot.live = true;
    return ok(Lease{static_cast<std::uint32_t>(index),
                    static_cast<std::uint32_t>(next)});
  }
  return fail<Lease>(Error(StatusCode::resource_exhausted, "no free owner id"));
}

inline void
OwnerIdAllocator::release(std::uint32_t owner,
                          std::uint32_t generation_high_water) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  if (owner == 0 || owner >= slots_.size()) {
    return;
  }
  Slot &slot = slots_[owner];
  slot.live = false;
  if (generation_high_water > slot.high_water) {
    slot.high_water = generation_high_water;
  }
  if (static_cast<std::uint64_t>(slot.high_water) + 1u >= kGenerationLimit) {
    slot.retired = true;
  }
}

// One backend instance's live records. Slots are bounded by `max_slots`; a
// slot whose next generation would not fit the 20-bit field is retired rather
// than wrapped, so a stale handle can never name a reused record. `release`
// refuses while a live record names the handle as either direct parent.
class HandleTable {
public:
  HandleTable(std::uint32_t owner, std::uint32_t generation_base,
              std::size_t max_slots);

  HandleTable(const HandleTable &) = delete;
  HandleTable &operator=(const HandleTable &) = delete;

  [[nodiscard]] Result<ellm_handle>
  allocate(HandleKind kind, ellm_handle parent = ELLM_HANDLE_INVALID,
           ellm_handle parent2 = ELLM_HANDLE_INVALID);

  [[nodiscard]] Result<void> validate(ellm_handle handle,
                                      HandleKind expected) const noexcept;
  [[nodiscard]] Result<void> validate(ellm_handle handle, HandleKind expected,
                                      ellm_handle parent) const noexcept;

  [[nodiscard]] Result<void> release(ellm_handle handle) noexcept;

  // Destroys live records of the named kinds during explicit context
  // destruction, ignoring parent pins so unreachable children (for example an
  // event whose output handle was lost, and its result) can be reclaimed.
  std::size_t release_kinds(std::initializer_list<HandleKind> kinds) noexcept {
    std::size_t cleared = 0;
    for (Slot &slot : slots_) {
      if (!slot.live) {
        continue;
      }
      bool match = false;
      for (const HandleKind kind : kinds) {
        if (slot.kind == static_cast<std::uint32_t>(kind)) {
          match = true;
          break;
        }
      }
      if (!match) {
        continue;
      }
      slot.live = false;
      slot.kind = ELLM_HANDLE_NONE;
      slot.parent = ELLM_HANDLE_INVALID;
      slot.parent2 = ELLM_HANDLE_INVALID;
      ++slot.generation;
      if (slot.generation >= kGenerationLimit) {
        slot.retired = true;
      }
      ++cleared;
    }
    return cleared;
  }

  [[nodiscard]] std::size_t live_count() const noexcept;
  [[nodiscard]] std::uint32_t generation_high_water() const noexcept;

private:
  struct Slot {
    ellm_handle parent = ELLM_HANDLE_INVALID;
    ellm_handle parent2 = ELLM_HANDLE_INVALID;
    std::uint32_t kind = ELLM_HANDLE_NONE;
    std::uint32_t generation = 0;
    bool live = false;
    bool retired = false;
  };

  [[nodiscard]] Result<void> validate_impl(ellm_handle handle,
                                           std::uint32_t expected,
                                           ellm_handle parent,
                                           bool check_parent) const noexcept;

  static constexpr std::uint32_t kGenerationLimit =
      std::uint32_t{1} << ELLM_HANDLE_GENERATION_BITS;
  static constexpr std::size_t kOwnerCount = std::size_t{1}
                                             << ELLM_HANDLE_OWNER_BITS;

  std::uint32_t owner_ = 0;
  std::vector<Slot> slots_;
};

inline HandleTable::HandleTable(std::uint32_t owner,
                                std::uint32_t generation_base,
                                std::size_t max_slots)
    : owner_(owner), slots_(max_slots) {
  const bool invalid_owner = owner == 0 || owner >= kOwnerCount;
  const bool invalid_base = generation_base >= kGenerationLimit;
  for (Slot &slot : slots_) {
    slot.generation = invalid_base ? 0 : generation_base;
    slot.retired = invalid_owner || invalid_base;
  }
}

inline Result<ellm_handle> HandleTable::allocate(HandleKind kind,
                                                 ellm_handle parent,
                                                 ellm_handle parent2) {
  const std::uint32_t raw_kind = static_cast<std::uint32_t>(kind);
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    Slot &slot = slots_[index];
    if (slot.live || slot.retired) {
      continue;
    }
    const ellm_handle handle = ellm_handle_make(
        raw_kind, owner_, slot.generation, static_cast<std::uint32_t>(index));
    if (handle == ELLM_HANDLE_INVALID) {
      if (raw_kind == ELLM_HANDLE_NONE ||
          raw_kind >= (std::uint32_t{1} << ELLM_HANDLE_KIND_BITS)) {
        return fail<ellm_handle>(
            Error(StatusCode::invalid_argument, "invalid handle kind"));
      }
      // The owner or generation field is unusable: retire rather than wrap.
      slot.retired = true;
      continue;
    }
    slot.kind = raw_kind;
    slot.live = true;
    slot.parent = parent;
    slot.parent2 = parent2;
    return ok(handle);
  }
  return fail<ellm_handle>(
      Error(StatusCode::resource_exhausted, "no free handle slot"));
}

inline Result<void> HandleTable::validate(ellm_handle handle,
                                          HandleKind expected) const noexcept {
  return validate_impl(handle, static_cast<std::uint32_t>(expected),
                       ELLM_HANDLE_INVALID, false);
}

inline Result<void> HandleTable::validate(ellm_handle handle,
                                          HandleKind expected,
                                          ellm_handle parent) const noexcept {
  return validate_impl(handle, static_cast<std::uint32_t>(expected), parent,
                       true);
}

inline Result<void>
HandleTable::validate_impl(ellm_handle handle, std::uint32_t expected,
                           ellm_handle parent,
                           bool check_parent) const noexcept {
  if (handle == ELLM_HANDLE_INVALID) {
    return fail<void>(Error(StatusCode::invalid_argument, "zero handle"));
  }
  if (ellm_handle_kind(handle) != expected) {
    return fail<void>(Error(StatusCode::invalid_argument, "kind mismatch"));
  }
  if (ellm_handle_owner(handle) != owner_) {
    return fail<void>(Error(StatusCode::invalid_argument, "owner mismatch"));
  }
  const std::uint32_t index = ellm_handle_index(handle);
  if (index >= slots_.size()) {
    return fail<void>(Error(StatusCode::invalid_argument, "index range"));
  }
  const Slot &slot = slots_[index];
  if (!slot.live) {
    return fail<void>(Error(StatusCode::invalid_argument, "slot not live"));
  }
  if (slot.generation != ellm_handle_generation(handle)) {
    return fail<void>(Error(StatusCode::invalid_argument, "stale handle"));
  }
  if (slot.kind != expected) {
    return fail<void>(Error(StatusCode::invalid_argument, "kind mismatch"));
  }
  // A second parent matches only when it is a real handle; an absent parent2
  // must not satisfy a caller asking for `ELLM_HANDLE_INVALID`.
  const bool parent2_matches =
      slot.parent2 != ELLM_HANDLE_INVALID && slot.parent2 == parent;
  if (check_parent && slot.parent != parent && !parent2_matches) {
    return fail<void>(Error(StatusCode::invalid_argument, "parent mismatch"));
  }
  return ok();
}

inline Result<void> HandleTable::release(ellm_handle handle) noexcept {
  const std::uint32_t raw_kind = ellm_handle_kind(handle);
  if (raw_kind == ELLM_HANDLE_NONE) {
    return fail<void>(Error(StatusCode::invalid_argument, "zero handle"));
  }
  if (auto valid = validate_impl(handle, raw_kind, ELLM_HANDLE_INVALID, false);
      !valid) {
    return valid;
  }
  for (const Slot &slot : slots_) {
    if (slot.live && (slot.parent == handle || slot.parent2 == handle)) {
      return fail<void>(Error(StatusCode::resource_exhausted, "live children"));
    }
  }
  Slot &slot = slots_[ellm_handle_index(handle)];
  slot.live = false;
  slot.kind = ELLM_HANDLE_NONE;
  slot.parent = ELLM_HANDLE_INVALID;
  slot.parent2 = ELLM_HANDLE_INVALID;
  ++slot.generation;
  if (slot.generation >= kGenerationLimit) {
    slot.retired = true;
  }
  return ok();
}

inline std::size_t HandleTable::live_count() const noexcept {
  std::size_t count = 0;
  for (const Slot &slot : slots_) {
    if (slot.live) {
      ++count;
    }
  }
  return count;
}

inline std::uint32_t HandleTable::generation_high_water() const noexcept {
  std::uint32_t high = 0;
  for (const Slot &slot : slots_) {
    // A free slot's next generation is one past the highest it ever issued.
    const std::uint32_t consumed = slot.live || slot.generation == 0
                                       ? slot.generation
                                       : slot.generation - 1u;
    high = std::max(high, consumed);
  }
  return high;
}

} // namespace edgellm::backend

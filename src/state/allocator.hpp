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
#include <vector>

#include <edgellm/types.hpp>

namespace edgellm {

class Ledger;
class PreparedCharges;

// Owning subsystem of one charged allocation (W/K/X/H/A).
enum class AllocationClass : std::uint8_t {
  weights = 0,            // W: model weights
  kv = 1,                 // K: KV roots and pooled KV storage
  execution = 2,          // X: execution scratch, graph buffers, readback
  host = 3,               // H: host metadata and command queues
  allocator_retained = 4, // A: retained allocator capacity
};

// Physical identity of one backing allocation. Views, mapped slices and shared
// arenas report the same identity and share a single charge. `generation`
// advances when a backend reuses a slot so a stale reference or release proof
// can never name the successor.
struct AllocationId {
  std::uint64_t domain = 0;
  std::uint64_t arena = 0;
  std::uint64_t index = 0;
  std::uint64_t generation = 0;

  [[nodiscard]] bool operator==(const AllocationId &) const noexcept = default;
};

// One backend allocation fact as reported across the memory-report boundary.
struct AllocationFact {
  AllocationId id{};
  AllocationClass cls = AllocationClass::host;
  std::uint64_t capacity_bytes = 0;
};

// Diagnostic inspection of one tracked charge. Refs, in-flight leases,
// capacity, pool slots and retirement are recorded independently.
struct AllocationState {
  AllocationId id{};
  AllocationClass cls = AllocationClass::host;
  std::uint64_t capacity_bytes = 0;
  std::uint64_t refs = 0;
  std::uint64_t leases = 0;
  std::uint64_t slots = 0;
  bool prepared = false;
  bool retiring = false;
};

// Evidence accompanying a release claim. A reclaim is accepted only when at
// least one completion proof (a real fence or explicit no-work proof) and at
// least one physical proof (matching physical release or verified context
// destruction) are present; a client terminal or an absent report proves
// nothing.
struct ReleaseClaims {
  bool fenced = false;
  bool proven_no_work = false;
  bool physical_release = false;
  bool context_destroyed = false;
};

// Validated proof that one backing allocation may be reclaimed. Construction
// is private so an invalid combination can never reach `Ledger::reclaim`.
class ReleaseProof {
public:
  [[nodiscard]] static Result<ReleaseProof> from(AllocationId id,
                                                 ReleaseClaims claims);

  [[nodiscard]] const AllocationId &id() const noexcept { return id_; }
  [[nodiscard]] bool fenced() const noexcept { return claims_.fenced; }
  [[nodiscard]] bool proven_no_work() const noexcept {
    return claims_.proven_no_work;
  }
  [[nodiscard]] bool physical_release() const noexcept {
    return claims_.physical_release;
  }
  [[nodiscard]] bool context_destroyed() const noexcept {
    return claims_.context_destroyed;
  }

private:
  ReleaseProof(AllocationId id, ReleaseClaims claims) noexcept
      : id_(id), claims_(claims) {}

  AllocationId id_{};
  ReleaseClaims claims_{};
};

// Move-only ownership of one or more live charges. Each entry records the
// allocation identity and how many references this set owns. Destroying a set
// retires the references it still owns, so dropping a set never silently frees
// storage; `Ledger::retire(std::move(set))` performs that release explicitly.
class ChargeSet {
public:
  struct Entry {
    AllocationId id{};
    std::uint64_t refs = 0;

    [[nodiscard]] bool operator==(const Entry &) const noexcept = default;
  };

  ChargeSet() noexcept = default;
  ChargeSet(ChargeSet &&other) noexcept;
  ChargeSet &operator=(ChargeSet &&other) noexcept;
  ChargeSet(const ChargeSet &) = delete;
  ChargeSet &operator=(const ChargeSet &) = delete;
  ~ChargeSet() noexcept;

  [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] std::span<const Entry> entries() const noexcept {
    return entries_;
  }

private:
  friend class Ledger;
  friend class PreparedCharges;

  Ledger *ledger_ = nullptr;
  std::vector<Entry> entries_;
};

// Compiled-graph cache bounds. Byte and entry limits are independent; both
// must be zero (disabled) or both positive (enabled). Entries with an
// in-flight lease are never chosen as eviction victims.
class GraphCache {
public:
  struct Limits {
    std::uint64_t max_bytes = 0;
    std::uint64_t max_entries = 0;
  };

  [[nodiscard]] static Result<GraphCache> create(Limits limits);

  GraphCache(GraphCache &&) noexcept = default;
  GraphCache &operator=(GraphCache &&) noexcept = default;
  GraphCache(const GraphCache &) = delete;
  GraphCache &operator=(const GraphCache &) = delete;
  ~GraphCache() = default;

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }
  [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] std::uint64_t entry_count() const noexcept {
    return live_entries_;
  }
  [[nodiscard]] std::uint64_t max_bytes() const noexcept {
    return limits_.max_bytes;
  }
  [[nodiscard]] std::uint64_t max_entries() const noexcept {
    return limits_.max_entries;
  }

  [[nodiscard]] Result<void> insert(const AllocationId &id,
                                    std::uint64_t bytes);
  [[nodiscard]] Result<void> lease(const AllocationId &id);
  [[nodiscard]] Result<void> unlease(const AllocationId &id);
  // Evicts the oldest entry that holds no lease and returns its identity.
  [[nodiscard]] Result<AllocationId> evict_oldest();

private:
  struct Entry {
    AllocationId id{};
    std::uint64_t bytes = 0;
    std::uint64_t order = 0;
    std::uint32_t leases = 0;
    bool live = false;
  };

  GraphCache(Limits limits, bool enabled) noexcept
      : limits_(limits), enabled_(enabled) {}

  [[nodiscard]] Entry *find(const AllocationId &id) noexcept;
  [[nodiscard]] const Entry *find(const AllocationId &id) const noexcept;

  Limits limits_{};
  bool enabled_ = false;
  std::uint64_t bytes_ = 0;
  std::uint64_t live_entries_ = 0;
  std::uint64_t next_order_ = 0;
  std::vector<Entry> entries_;
};

} // namespace edgellm

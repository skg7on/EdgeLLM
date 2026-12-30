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
#include <memory>
#include <vector>

#include <edgellm/types.hpp>

#include "state/memory_estimate.hpp"

namespace edgellm {

class Ledger;

// Coherent accounting view of one ledger. Diagnostic rejection counters are
// deliberately excluded so a failed admission never changes snapshot equality.
struct LedgerSnapshot {
  // Charged resident bytes, including the `retiring` subset.
  std::uint64_t resident = 0;
  // Sum of every outstanding grant balance: resident, peak and margin terms
  // that have not been materialized or settled yet.
  std::uint64_t pending = 0;
  // Resident bytes whose physical release is not yet proven; a subset of
  // `resident`, never a second charge.
  std::uint64_t retiring = 0;
  // resident + pending: the admission total checked against `byte_limit`.
  std::uint64_t total = 0;
  // High-water mark of `total` since the ledger was created.
  std::uint64_t peak = 0;
  // occupied_slots + held_slots: the admission slot total checked against
  // `slot_limit`.
  std::uint64_t slots = 0;
  std::uint64_t occupied_slots = 0;
  std::uint64_t held_slots = 0;
  std::uint64_t byte_limit = 0;
  std::uint64_t slot_limit = 0;
  std::uint64_t active_grants = 0;

  [[nodiscard]] bool
  operator==(const LedgerSnapshot &) const noexcept = default;
};

// Owner of one outstanding grant in a Ledger. A reservation holds the sole
// right to settle its grant: destroying a live reservation rolls the balance
// back once, moving transfers that obligation, and an already-settled or
// moved-from reservation is inert. The destructor only restores ledger
// counters and never calls a backend.
class Reservation {
public:
  Reservation() noexcept = default;
  Reservation(Reservation &&other) noexcept;
  Reservation &operator=(Reservation &&other) noexcept;
  Reservation(const Reservation &) = delete;
  Reservation &operator=(const Reservation &) = delete;
  ~Reservation() noexcept;

  // Replace only this grant's outstanding balance with `estimate`. The whole
  // ledger is re-checked atomically: bytes and slots either both change or
  // neither does. Overflow and limit exhaustion leave the snapshot unchanged.
  [[nodiscard]] Result<void> amend(MemoryEstimate estimate);

  // Return this grant's pending balance and held slots once. A second call,
  // or a call on a moved-from reservation, is a no-op. A stale generation
  // never frees a successor that reused the grant record.
  void rollback() noexcept;

  [[nodiscard]] bool active() const noexcept { return active_; }
  [[nodiscard]] const MemoryEstimate &estimate() const noexcept {
    return estimate_;
  }

private:
  friend class Ledger;

  Reservation(Ledger *ledger, std::uint32_t slot, std::uint64_t generation,
              MemoryEstimate estimate) noexcept;

  Ledger *ledger_ = nullptr;
  std::uint32_t slot_ = 0;
  std::uint64_t generation_ = 0;
  MemoryEstimate estimate_{};
  bool active_ = false;
};

// One logical owner's bounded reservation ledger. Every engine allocation
// carries a single charge: `try_reserve` admits bytes and logical slots
// atomically into a bounded table of generation-tagged grants, `amend`
// replaces a caller's outstanding balance, and grant settlement returns the
// pending balance once. The owner serializes calls; the ledger has no internal
// lock and must never be called while holding an ingress or table lock.
class Ledger {
public:
  // Validated limits, checked before any table is allocated. Byte and slot
  // limits may be zero (nothing but zero-cost work fits); table capacities
  // and the generation ceiling must be positive.
  struct Limits {
    std::uint64_t byte_limit = 0;
    std::uint64_t slot_limit = 0;
    std::uint64_t max_grants = 0;
    std::uint64_t max_records = 0;
    std::uint64_t generation_limit = std::numeric_limits<std::uint64_t>::max();
  };

  [[nodiscard]] static Result<std::unique_ptr<Ledger>> create(Limits limits);

  Ledger(const Ledger &) = delete;
  Ledger &operator=(const Ledger &) = delete;

  // Admit `estimate` as one grant. The sum
  // resident + pending + extra_resident + extra_peak_temp + confidence_margin
  // and the independent sum occupied + held + required_free_slots are checked
  // with overflow-safe arithmetic before either balance is published.
  [[nodiscard]] Result<Reservation> try_reserve(MemoryEstimate estimate);

  [[nodiscard]] LedgerSnapshot snapshot() const noexcept;

  // Diagnostic count of rejected admissions, amendments and exhausted grant
  // lookups. Excluded from snapshot equality.
  [[nodiscard]] std::uint64_t rejections() const noexcept {
    return rejections_;
  }

  // Fixture seeding for the pre-record tests: charge `resident_bytes` and
  // `occupied_slots` directly. Task 2 replaces callers with physical records
  // and this entry point is removed.
  [[nodiscard]] Result<void> seed_resident(std::uint64_t resident_bytes,
                                           std::uint64_t occupied_slots);

private:
  friend class Reservation;

  struct GrantSlot {
    std::uint64_t generation = 0;
    MemoryEstimate estimate{};
    bool live = false;
    bool retired = false;
  };

  // Publication and retirement records are preallocated from `max_records`
  // when reconciliation lands; the bounded table exists from creation so a
  // later publication can never fail for lack of capacity.
  struct RecordSlot {
    std::uint64_t generation = 0;
    std::uint32_t kind = 0;
    bool live = false;
  };

  explicit Ledger(Limits limits) noexcept : limits_(limits) {}

  [[nodiscard]] Result<void> amend_grant(std::uint32_t index,
                                         std::uint64_t generation,
                                         MemoryEstimate estimate);
  void settle_grant(std::uint32_t index, std::uint64_t generation) noexcept;
  [[nodiscard]] std::uint64_t total() const noexcept {
    return resident_ + pending_;
  }
  void observe_peak() noexcept;

  Limits limits_{};
  std::uint64_t resident_ = 0;
  std::uint64_t pending_ = 0;
  std::uint64_t retiring_ = 0;
  std::uint64_t occupied_slots_ = 0;
  std::uint64_t held_slots_ = 0;
  std::uint64_t peak_ = 0;
  std::uint64_t rejections_ = 0;
  std::uint64_t active_grants_ = 0;
  std::vector<GrantSlot> grants_;
  std::vector<RecordSlot> records_;
};

} // namespace edgellm

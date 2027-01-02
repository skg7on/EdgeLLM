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
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

#include <edgellm/types.hpp>

#include "state/allocator.hpp"
#include "state/memory_estimate.hpp"

namespace edgellm {

class Ledger;

// Coherent accounting view of one ledger. Diagnostic rejection counters are
// deliberately excluded so a failed admission never changes snapshot equality.
struct LedgerSnapshot {
  // Charged resident bytes, including the `retiring` subset.
  std::uint64_t resident = 0;
  // Sum of every outstanding grant balance: resident, peak and margin terms
  // not yet materialized or settled.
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
  // Resident (including retiring) bytes by allocation class, indexed by
  // AllocationClass (W, K, X, H, A).
  std::array<std::uint64_t, 5> class_resident_bytes{};
  // Outstanding live-grant estimate components: resident growth, scratch and
  // confidence margin held in `pending`.
  std::uint64_t pending_resident_bytes = 0;
  std::uint64_t pending_scratch_bytes = 0;
  std::uint64_t pending_margin_bytes = 0;

  [[nodiscard]] bool
  operator==(const LedgerSnapshot &) const noexcept = default;
};

// One charge record's planned transition inside an unpublished preparation.
struct PreparationEntry {
  AllocationId id{};
  std::size_t record = 0;
  std::uint64_t refs = 0;
  std::uint64_t capacity_bytes = 0;
  AllocationClass cls = AllocationClass::host;
  bool created = false;
  // Set when an existing live record changes to KV and claims a held pool slot
  // at publication.
  bool slot_transfer = false;
};

// Owner of one outstanding grant in a Ledger. A reservation holds the sole
// right to settle its grant: destroying a live reservation rolls the balance
// back once, moving transfers that obligation, and an already-settled or
// moved-from reservation is inert. `Ledger::prepare` consumes the reservation:
// the materialized bytes move to resident and the remaining balance is held by
// the returned PreparedCharges until publication or abort settles it. The
// destructor only restores ledger counters and never calls a backend.
class LedgerReservation {
public:
  LedgerReservation() noexcept = default;
  LedgerReservation(LedgerReservation &&other) noexcept;
  LedgerReservation &operator=(LedgerReservation &&other) noexcept;
  LedgerReservation(const LedgerReservation &) = delete;
  LedgerReservation &operator=(const LedgerReservation &) = delete;
  ~LedgerReservation() noexcept;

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

  LedgerReservation(Ledger *ledger, std::uint32_t slot,
                    std::uint64_t generation, MemoryEstimate estimate) noexcept;

  Ledger *ledger_ = nullptr;
  std::uint32_t slot_ = 0;
  std::uint64_t generation_ = 0;
  MemoryEstimate estimate_{};
  bool active_ = false;
};

// One validated, validated-but-not-yet-published charge reconciliation. The
// whole report has been checked and its records planned before `prepare`
// returns. `publish` performs only noexcept state assignments and moves the
// preallocated storage into a ChargeSet; destroying an unpublished
// PreparedCharges retires any surviving materialized allocations and settles
// the residual balance.
class PreparedCharges {
public:
  PreparedCharges() noexcept = default;
  PreparedCharges(PreparedCharges &&other) noexcept;
  PreparedCharges &operator=(PreparedCharges &&other) noexcept;
  PreparedCharges(const PreparedCharges &) = delete;
  PreparedCharges &operator=(const PreparedCharges &) = delete;
  ~PreparedCharges() noexcept;

  [[nodiscard]] ChargeSet publish() noexcept;
  [[nodiscard]] bool pending() const noexcept { return ledger_ != nullptr; }

private:
  friend class Ledger;

  PreparedCharges(Ledger *ledger, std::size_t publication,
                  std::vector<PreparationEntry> entries,
                  std::vector<ChargeSet::Entry> set_entries) noexcept;

  void abort() noexcept;

  Ledger *ledger_ = nullptr;
  std::size_t publication_ = 0;
  std::vector<PreparationEntry> entries_;
  std::vector<ChargeSet::Entry> set_entries_;
};

// One logical owner's bounded reservation ledger. Every engine allocation
// carries a single charge: `try_reserve` admits bytes and logical slots
// atomically into a bounded table of generation-tagged grants, `prepare`
// materializes actual backing allocations by identity, `publish` settles the
// unused balance, `retire` releases the logical reference held by a ChargeSet
// and `reclaim` removes the charge only on a validated physical release proof.
// The owner serializes every mutation; a leaf mutex keeps diagnostic snapshot,
// inspection and settlement calls coherent with the owner and is never held
// across a backend wait. Never call the ledger while holding an ingress or
// table lock.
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
  [[nodiscard]] Result<LedgerReservation> try_reserve(MemoryEstimate estimate);

  // Validate a whole allocation report against an active reservation and
  // materialize its new backing allocations. Materialized bytes move from
  // pending to resident exactly once; new KV allocations transfer one held
  // pool slot each to occupied. Existing live records named by the report are
  // pinned by its references from preparation until publication or abort, so
  // their records cannot be retired, reclaimed and reused in that interval.
  // Nothing is published and the reservation stays active when validation
  // fails. The reservation is consumed on success.
  [[nodiscard]] Result<PreparedCharges>
  prepare(LedgerReservation &reservation,
          std::span<const AllocationFact> facts);

  // Release the logical references a ChargeSet owns. A charge whose references
  // reach zero becomes retiring (still resident), releases any pool slot it
  // held and awaits a validated ReleaseProof.
  void retire(ChargeSet &&charges) noexcept;

  // Splits the entries whose identity appears in `matching` out of `charges`
  // into the empty `taken` set. Each set keeps independent reference
  // ownership over the same ledger so one can be retired and reclaimed while
  // the other stays live. Returns false without modifying either set when the
  // split storage cannot be allocated or the sets are incompatible.
  [[nodiscard]] bool
  split_charge(ChargeSet &charges, ChargeSet &taken,
               std::span<const AllocationId> matching) noexcept;

  // Remove one retiring charge after proving completion and physical release.
  // Requires zero references, zero in-flight leases and a validated proof; a
  // duplicate or stale proof never affects a successor allocation.
  [[nodiscard]] Result<void> reclaim(ReleaseProof proof);

  // Verified teardown only: release every retiring charge whose references and
  // leases have reached zero under the context-destruction proof. Returns the
  // number of reclaimed records; records still referenced or leased stay
  // charged.
  [[nodiscard]] std::uint64_t reclaim_retiring_on_teardown() noexcept;

  // In-flight command leases on a live or retiring charge. Reclaim refuses
  // while any lease is outstanding.
  [[nodiscard]] Result<void> add_lease(const AllocationId &id);
  [[nodiscard]] Result<void> drop_lease(const AllocationId &id);

  [[nodiscard]] LedgerSnapshot snapshot() const noexcept;

  // Diagnostic inspection of one tracked allocation identity.
  [[nodiscard]] std::optional<AllocationState>
  allocation(const AllocationId &id) const noexcept;

  // Diagnostic count of rejected admissions, amendments, preparations and
  // exhausted grant lookups. Excluded from snapshot equality.
  [[nodiscard]] std::uint64_t rejections() const noexcept {
    return rejections_;
  }

  // Test-only phase clamp: changes the enforced application limit after
  // startup so a boundary test can target one phase's full quote without
  // relaxing the earlier startup checks. Production never calls this.
  void set_byte_limit_for_test(std::uint64_t limit) noexcept {
    limits_.byte_limit = limit;
  }

private:
  friend class LedgerReservation;
  friend class PreparedCharges;
  friend class ChargeSet;

  struct GrantSlot {
    std::uint64_t generation = 0;
    MemoryEstimate estimate{};
    bool live = false;
    bool retired = false;
  };

  struct AllocationRecord {
    enum class State : std::uint8_t { free, prepared, live, retiring };

    AllocationId id{};
    AllocationClass cls = AllocationClass::host;
    std::uint64_t capacity_bytes = 0;
    std::uint64_t refs = 0;
    std::uint64_t leases = 0;
    std::uint64_t slots = 0;
    std::size_t retirement = 0;
    State state = State::free;
  };

  struct PublicationRecord {
    bool used = false;
    std::uint64_t residual_pending = 0;
    std::uint64_t residual_slots = 0;
  };

  struct RetirementRecord {
    bool used = false;
    std::size_t record = 0;
  };

  static constexpr std::size_t kNoRecord = static_cast<std::size_t>(-1);

  explicit Ledger(Limits limits) noexcept : limits_(limits) {}

  [[nodiscard]] Result<void> amend_grant(std::uint32_t index,
                                         std::uint64_t generation,
                                         MemoryEstimate estimate);
  void settle_grant(std::uint32_t index, std::uint64_t generation) noexcept;
  [[nodiscard]] std::uint64_t total() const noexcept {
    return resident_ + pending_;
  }
  void observe_peak() noexcept;

  [[nodiscard]] std::size_t find_record(const AllocationId &id) const noexcept;
  [[nodiscard]] bool slot_conflict(const AllocationId &id) const noexcept;
  void transition_to_retiring(std::size_t index) noexcept;
  void retire_entries(std::span<const ChargeSet::Entry> entries) noexcept;
  void complete_publication(std::size_t publication,
                            std::span<const PreparationEntry> entries) noexcept;
  void abort_publication(std::size_t publication,
                         std::span<const PreparationEntry> entries) noexcept;

  mutable std::mutex mutex_;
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
  std::vector<AllocationRecord> allocations_;
  std::vector<PublicationRecord> publications_;
  std::vector<RetirementRecord> retirements_;
};

} // namespace edgellm

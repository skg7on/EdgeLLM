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

#include "state/ledger.hpp"
#include "state/local_budget.hpp"

namespace edgellm::execution {

// The owner-held destination for one private write. Capacity is exactly one:
// while a step reservation holds it no second writer may be admitted. The slot
// is not movable, so a live reservation can never be left pointing at a moved
// object.
class WriterSlot {
public:
  WriterSlot() noexcept = default;
  WriterSlot(const WriterSlot &) = delete;
  WriterSlot &operator=(const WriterSlot &) = delete;
  WriterSlot(WriterSlot &&) = delete;
  WriterSlot &operator=(WriterSlot &&) = delete;
  ~WriterSlot() = default;

  [[nodiscard]] bool occupied() const noexcept { return occupied_; }

private:
  friend class StepReservation;

  bool occupied_ = false;
};

// Owner of one checked pre-transfer reservation. `acquire` proves the sum
// `charged_resident + reserved_peak + resident + temporary + margin` with
// checked arithmetic before charging it, then holds the one writer slot. A
// reservation destroyed before handoff rolls the resident and peak charge back
// exactly once; moving transfers that obligation without releasing it.
//
// The ledger-backed overload owns one Task 1 grant: the caller reconciles
// backend allocation facts through `ledger.prepare(grant(), ...)` before
// `commit()`. An unconsumed grant is rolled back on commit/rollback so no
// pending balance leaks, and the writer slot is always released.
//
// The destructor never calls a backend: it only restores ledger/budget
// counters and frees the writer slot.
class StepReservation {
public:
  [[nodiscard]] static Result<StepReservation>
  acquire(LocalBudget &budget, MemoryEstimate estimate, WriterSlot &writer);

  [[nodiscard]] static Result<StepReservation>
  acquire(Ledger &ledger, MemoryEstimate estimate, WriterSlot &writer);

  StepReservation(StepReservation &&other) noexcept;
  StepReservation &operator=(StepReservation &&other) noexcept;
  StepReservation(const StepReservation &) = delete;
  StepReservation &operator=(const StepReservation &) = delete;
  ~StepReservation() noexcept;

  // Restore the resident and peak charge and release the writer slot. Safe to
  // call once; a second call is a no-op.
  void rollback() noexcept;

  // Hand the resident charge off to the caller instead of rolling it back.
  // The writer slot is freed and the held transient peak released; the
  // returned estimate names the resident bytes still charged in the budget,
  // which the caller must release once the physical prefix is reclaimed. A
  // ledger-backed reservation whose grant was already published, or any
  // reservation that already rolled back or committed, returns nullopt.
  std::optional<MemoryEstimate> commit() noexcept;

  [[nodiscard]] bool active() const noexcept { return active_; }
  [[nodiscard]] bool ledger_backed() const noexcept {
    return ledger_ != nullptr;
  }
  [[nodiscard]] const MemoryEstimate &estimate() const noexcept {
    return estimate_;
  }
  // The owned ledger grant, available for `ledger.prepare(grant(), facts)`.
  [[nodiscard]] LedgerReservation &grant() noexcept { return grant_; }
  [[nodiscard]] const LedgerReservation &grant() const noexcept {
    return grant_;
  }

private:
  StepReservation(LocalBudget *budget, WriterSlot *writer,
                  MemoryEstimate estimate) noexcept;
  StepReservation(Ledger *ledger, LedgerReservation grant, WriterSlot *writer,
                  MemoryEstimate estimate) noexcept;

  LocalBudget *budget_ = nullptr;
  Ledger *ledger_ = nullptr;
  LedgerReservation grant_{};
  WriterSlot *writer_ = nullptr;
  MemoryEstimate estimate_{};
  bool active_ = false;
};

} // namespace edgellm::execution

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

#include "execution/reservation.hpp"

#include <utility>

#include "model/checked_arith.hpp"

namespace edgellm::execution {
namespace {

// Proves the full admission sum with checked addition before any counter is
// mutated. `LocalBudget::reserve` repeats the predicate, but the owner must
// reject a wrapping estimate before the budget ever sees it so an overflow can
// never be confused with an exact fit at the maximum limit.
[[nodiscard]] Result<void> precheck(const LocalBudget &budget,
                                    const MemoryEstimate &estimate) {
  auto total = detail::checked_add(budget.charged_resident_bytes(),
                                   budget.reserved_peak_bytes(),
                                   "step reservation: outstanding");
  if (total) {
    total = detail::checked_add(total.value(), estimate.extra_resident_bytes,
                                "step reservation: resident");
  }
  if (total) {
    total = detail::checked_add(total.value(), estimate.extra_peak_temp_bytes,
                                "step reservation: temporary peak");
  }
  if (total) {
    total = detail::checked_add(total.value(), estimate.confidence_margin,
                                "step reservation: confidence margin");
  }
  if (!total) {
    return fail<void>(total.error());
  }
  if (total.value() > budget.application_limit()) {
    return fail<void>(Error(StatusCode::resource_exhausted,
                            "step reservation: exceeds application limit"));
  }
  return ok();
}

} // namespace

Result<StepReservation> StepReservation::acquire(Ledger &ledger,
                                                 MemoryEstimate estimate,
                                                 WriterSlot &writer) {
  if (writer.occupied_) {
    return fail<StepReservation>(
        Error(StatusCode::resource_exhausted, "writer slot is occupied"));
  }
  auto grant = ledger.try_reserve(estimate);
  if (!grant) {
    return fail<StepReservation>(grant.error());
  }
  writer.occupied_ = true;
  return ok(
      StepReservation(&ledger, std::move(grant).value(), &writer, estimate));
}

StepReservation::StepReservation(Ledger *ledger, LedgerReservation grant,
                                 WriterSlot *writer,
                                 MemoryEstimate estimate) noexcept
    : ledger_(ledger), grant_(std::move(grant)), writer_(writer),
      estimate_(estimate), active_(true) {}

Result<StepReservation> StepReservation::acquire(LocalBudget &budget,
                                                 MemoryEstimate estimate,
                                                 WriterSlot &writer) {
  if (writer.occupied_) {
    return fail<StepReservation>(
        Error(StatusCode::resource_exhausted, "writer slot is occupied"));
  }
  if (auto checked = precheck(budget, estimate); !checked) {
    return fail<StepReservation>(checked.error());
  }
  if (auto reserved = budget.reserve(estimate); !reserved) {
    return fail<StepReservation>(reserved.error());
  }
  writer.occupied_ = true;
  return ok(StepReservation(&budget, &writer, estimate));
}

StepReservation::StepReservation(LocalBudget *budget, WriterSlot *writer,
                                 MemoryEstimate estimate) noexcept
    : budget_(budget), writer_(writer), estimate_(estimate), active_(true) {}

StepReservation::StepReservation(StepReservation &&other) noexcept
    : budget_(std::exchange(other.budget_, nullptr)),
      ledger_(std::exchange(other.ledger_, nullptr)),
      grant_(std::move(other.grant_)),
      writer_(std::exchange(other.writer_, nullptr)),
      estimate_(other.estimate_), active_(std::exchange(other.active_, false)) {
}

StepReservation &StepReservation::operator=(StepReservation &&other) noexcept {
  if (this != &other) {
    // A reservation replaced by move assignment is still pre-transfer, so its
    // charge must be returned before the new one is adopted.
    rollback();
    budget_ = std::exchange(other.budget_, nullptr);
    ledger_ = std::exchange(other.ledger_, nullptr);
    grant_ = std::move(other.grant_);
    writer_ = std::exchange(other.writer_, nullptr);
    estimate_ = other.estimate_;
    active_ = std::exchange(other.active_, false);
  }
  return *this;
}

StepReservation::~StepReservation() noexcept { rollback(); }

std::optional<MemoryEstimate> StepReservation::commit() noexcept {
  if (!active_) {
    return std::nullopt;
  }
  active_ = false;
  const MemoryEstimate retained = estimate_;
  const bool ledger_owned = ledger_ != nullptr;
  // The resident delta stays charged for the published prefix; only the held
  // peak and the exclusive writer slot are returned here.
  if (budget_ != nullptr) {
    budget_->commit(estimate_);
  }
  if (ledger_ != nullptr) {
    // A published grant was already consumed by `Ledger::prepare`; an
    // unconsumed one is settled so no pending balance is left behind. The
    // published ChargeSet, not this reservation, owns the resident charge.
    grant_.rollback();
    ledger_ = nullptr;
  }
  if (writer_ != nullptr) {
    writer_->occupied_ = false;
  }
  budget_ = nullptr;
  writer_ = nullptr;
  return ledger_owned ? std::nullopt : std::optional<MemoryEstimate>{retained};
}

void StepReservation::rollback() noexcept {
  if (!active_) {
    return;
  }
  active_ = false;
  // The budget and writer slot are owner-held and outlive this reservation;
  // this path performs only logical accounting and never calls a backend.
  if (budget_ != nullptr) {
    budget_->rollback(estimate_);
  }
  if (ledger_ != nullptr) {
    grant_.rollback();
    ledger_ = nullptr;
  }
  if (writer_ != nullptr) {
    writer_->occupied_ = false;
  }
  budget_ = nullptr;
  writer_ = nullptr;
}

} // namespace edgellm::execution

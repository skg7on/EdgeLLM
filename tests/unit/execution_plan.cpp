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

// T-M2-03.plan: an immutable execution plan owns its packed batch, so the
// caller may overwrite or destroy its query as soon as `from` returns, and a
// moved plan still exposes a descriptor built from its own storage. The
// private-write reservation prechecks every sum with checked arithmetic,
// charges exactly the estimate it was given, holds one capacity-one writer
// slot, and rolls back resident and peak exactly once when it is destroyed
// before transfer.

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "execution/descriptors.hpp"
#include "execution/plan.hpp"
#include "execution/reservation.hpp"
#include "model/limits.hpp"
#include "model/spec.hpp"
#include "runtime/engine_internal.hpp"
#include "state/ledger.hpp"
#include "state/local_budget.hpp"
#include "state/sequence_cursor.hpp"
#include "test_support.hpp"

namespace {

using edgellm::BackendDomain;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::CheckedBatch;
using edgellm::Cursor;
using edgellm::EngineLimits;
using edgellm::LocalBudget;
using edgellm::MemoryEstimate;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::RequestKey;
using edgellm::SequenceHandle;
using edgellm::StatusCode;
using edgellm::TokenId;
using edgellm::execution::EmitPolicy;
using edgellm::execution::ExecutionPlan;
using edgellm::execution::StepIntent;
using edgellm::execution::StepReservation;
using edgellm::execution::WriterSlot;

constexpr std::uint32_t kMockVocabSize = 260;
constexpr std::uint32_t kMockContext = 64;

[[nodiscard]] std::shared_ptr<BackendDomain>
domain_of(const BackendSession &session) {
  auto created =
      BackendDomain::create(session.domain().api(), session.domain().owner());
  if (!created) {
    std::terminate();
  }
  return std::move(created).value();
}

[[nodiscard]] edgellm::Result<BackendSession> open_mock_session() {
  BackendRegistry registry;
  if (auto registered = edgellm::register_builtins(registry); !registered) {
    return edgellm::fail<BackendSession>(registered.error());
  }
  auto source = ModelSource::from_paths("model.json", "fixture.bin");
  if (!source) {
    return edgellm::fail<BackendSession>(source.error());
  }
  ProfileRequest request{};
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.batch = 1;
  request.query = 2;
  request.context = kMockContext;
  request.required_features = ELLM_FEATURE_DENSE;
  const std::array<ProfileRequest, 1> choices{request};
  return registry.open("mock", source.value(),
                       std::span<const ProfileRequest>(choices));
}

// Creates one live sequence in the session's backend domain and adopts it so
// the handle is released exactly once.
[[nodiscard]] edgellm::Result<SequenceHandle>
create_sequence(BackendSession &session) {
  ellm_profile_row profile = session.profile().actual;
  ellm_handle raw = ELLM_HANDLE_INVALID;
  ellm_create_sequence_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_create_sequence_desc));
  desc.model = session.model();
  desc.profile = &profile;
  desc.sequence_out = &raw;
  const ellm_status status = session.domain().api().create_sequence(&desc);
  if (status != ELLM_STATUS_OK) {
    return edgellm::fail<SequenceHandle>(
        edgellm::Error(edgellm::to_status_code(status), "create_sequence"));
  }
  return SequenceHandle::adopt(domain_of(session), raw);
}

[[nodiscard]] Cursor cursor_at(std::uint32_t committed_kv) {
  Cursor cursor{};
  cursor.prompt_len = committed_kv;
  cursor.history_len = committed_kv;
  cursor.committed_kv = committed_kv;
  cursor.emitted = 0;
  return cursor;
}

[[nodiscard]] StepIntent intent_for(std::uint32_t prior_kv,
                                    std::uint32_t query_count,
                                    EmitPolicy emit = EmitPolicy::next_token) {
  StepIntent intent{};
  intent.key = RequestKey{2, 9};
  intent.epoch = 11;
  intent.prior_kv = prior_kv;
  intent.query_count = query_count;
  intent.emit = emit;
  return intent;
}

void test_owned_query_at_nonzero_offset() {
  auto opened = open_mock_session();
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  auto sequence = create_sequence(session);
  CHECK(sequence.has_value());
  if (!sequence) {
    return;
  }

  std::array<TokenId, 2> query{104, 105};
  const StepIntent intent = intent_for(3, 2);
  auto made =
      ExecutionPlan::from(session, intent, cursor_at(3), sequence.value().get(),
                          std::span<const TokenId>(query));
  CHECK(made.has_value());
  if (!made) {
    return;
  }

  // Moving the plan must not leave a descriptor pointing at the old object.
  ExecutionPlan moved = std::move(made.value());

  // The caller's array is no longer part of the plan after `from` returns.
  query[0] = -1;
  query[1] = -1;

  const ellm_batch_desc view = moved.view();
  CHECK(view.tokens[0] == 104 && view.positions[0] == 3);
  CHECK(view.items[0].prior_kv == 3 && view.items[0].query_count == 2);
  CHECK(view.page_count == 0 && view.slot_count == 0);

  CHECK(view.token_count == 2 && view.position_count == 2);
  CHECK(view.tokens[1] == 105 && view.positions[1] == 4);
  CHECK(view.item_count == 1);
  CHECK(view.items[0].request.slot == 2 &&
        view.items[0].request.generation == 9);
  CHECK(view.items[0].epoch == 11);
  CHECK(view.items[0].emit_policy == ELLM_EMIT_NEXT_TOKEN);
  CHECK(view.items[0].sequence_state == sequence.value().get());
  CHECK(view.items[0].token_range.offset == 0 &&
        view.items[0].token_range.length == 2);
  CHECK(view.items[0].position_range.offset == 0 &&
        view.items[0].position_range.length == 2);
  CHECK(view.items[0].page_range.length == 0 &&
        view.items[0].write_slot_range.length == 0);
  CHECK(view.model == session.model());
  CHECK(view.layout_id == ELLM_LAYOUT_DENSE);
  CHECK(view.mode == ELLM_STATE_MODE_DENSE);

  // `CheckedBatch::view` builds the same descriptor from the check storage.
  const CheckedBatch &batch = moved.batch();
  const ellm_batch_desc direct = batch.view();
  CHECK(direct.tokens[0] == 104 && direct.positions[0] == 3);
  CHECK(direct.item_count == 1 && direct.page_count == 0);
}

void test_plan_rejects_bad_input() {
  auto opened = open_mock_session();
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession &session = opened.value();
  auto sequence = create_sequence(session);
  CHECK(sequence.has_value());
  if (!sequence) {
    return;
  }
  const ellm_handle source = sequence.value().get();

  std::array<TokenId, 1> one{104};
  std::span<const TokenId> empty;

  const auto empty_query = ExecutionPlan::from(session, intent_for(3, 0),
                                               cursor_at(3), source, empty);
  CHECK(!empty_query.has_value());
  if (!empty_query.has_value()) {
    CHECK(empty_query.error().code() == StatusCode::invalid_argument);
  }

  const auto count_mismatch =
      ExecutionPlan::from(session, intent_for(3, 2), cursor_at(3), source,
                          std::span<const TokenId>(one));
  CHECK(!count_mismatch.has_value());
  if (!count_mismatch.has_value()) {
    CHECK(count_mismatch.error().code() == StatusCode::invalid_argument);
  }

  const auto cursor_mismatch =
      ExecutionPlan::from(session, intent_for(3, 1), cursor_at(2), source,
                          std::span<const TokenId>(one));
  CHECK(!cursor_mismatch.has_value());
  if (!cursor_mismatch.has_value()) {
    CHECK(cursor_mismatch.error().code() == StatusCode::invalid_argument);
  }

  std::array<TokenId, 1> negative{-1};
  const auto negative_token =
      ExecutionPlan::from(session, intent_for(3, 1), cursor_at(3), source,
                          std::span<const TokenId>(negative));
  CHECK(!negative_token.has_value());
  if (!negative_token.has_value()) {
    CHECK(negative_token.error().code() == StatusCode::invalid_argument);
  }

  std::array<TokenId, 1> too_large{static_cast<TokenId>(kMockVocabSize)};
  const auto out_of_vocab =
      ExecutionPlan::from(session, intent_for(3, 1), cursor_at(3), source,
                          std::span<const TokenId>(too_large));
  CHECK(!out_of_vocab.has_value());
  if (!out_of_vocab.has_value()) {
    CHECK(out_of_vocab.error().code() == StatusCode::invalid_argument);
  }

  const auto greedy =
      ExecutionPlan::from(session, intent_for(3, 1, EmitPolicy::greedy_verify),
                          cursor_at(3), source, std::span<const TokenId>(one));
  CHECK(!greedy.has_value());
  if (!greedy.has_value()) {
    CHECK(greedy.error().code() == StatusCode::unsupported_capability);
  }

  std::array<TokenId, 2> two{104, 105};
  const auto past_context = ExecutionPlan::from(
      session, intent_for(kMockContext - 1, 2), cursor_at(kMockContext - 1),
      source, std::span<const TokenId>(two));
  CHECK(!past_context.has_value());
  if (!past_context.has_value()) {
    CHECK(past_context.error().code() == StatusCode::unsupported_capability);
  }
}

void test_rollback_once() {
  bool exact_fit = false;
  bool one_more_byte = false;
  bool overflow = false;
  bool second_writer = false;

  LocalBudget budget(100);
  CHECK(budget.reserve(MemoryEstimate{60, 0, 0, 0}).has_value());

  const MemoryEstimate fit{20, 16, 0, 4};
  WriterSlot writer;
  {
    auto acquired = StepReservation::acquire(budget, fit, writer);
    exact_fit = acquired.has_value();
    if (acquired) {
      // Charge the new resident bytes and hold the peak plus margin.
      CHECK(budget.charged_resident_bytes() == 80);
      CHECK(budget.reserved_peak_bytes() == 16 + 4);

      // One capacity-one writer slot: a second owner is refused before it can
      // charge anything, even when its separate budget has ample room.
      LocalBudget ample(1000);
      second_writer = StepReservation::acquire(ample, fit, writer).has_value();
      CHECK(ample.charged_resident_bytes() == 0);
      CHECK(ample.reserved_peak_bytes() == 0);
      CHECK(budget.charged_resident_bytes() == 80);
      CHECK(budget.reserved_peak_bytes() == 16 + 4);

      // The transfer target is move-only and its source must not roll back;
      // the capacity-one writer slot stays occupied until the final owner
      // rolls the grant back once.
      StepReservation moved = std::move(acquired.value());
      CHECK(moved.active());
      CHECK(writer.occupied());
    }
    // Both the moved-from Result and the moved reservation die here.
  }
  CHECK(!writer.occupied());
  CHECK(budget.charged_resident_bytes() == 60);
  CHECK(budget.reserved_peak_bytes() == 0);

  // Each variable records whether the acquisition was accepted; all three
  // must be refused. One byte more than the limit is one such refusal.
  one_more_byte =
      StepReservation::acquire(budget, MemoryEstimate{21, 16, 0, 4}, writer)
          .has_value();
  CHECK(budget.charged_resident_bytes() == 60);
  CHECK(budget.reserved_peak_bytes() == 0);

  // A sum that wraps uint64 is rejected even at the maximum limit instead of
  // saturating into `limit <= limit` acceptance.
  LocalBudget maximum(std::numeric_limits<std::uint64_t>::max());
  WriterSlot wrap_writer;
  overflow =
      StepReservation::acquire(
          maximum,
          MemoryEstimate{std::numeric_limits<std::uint64_t>::max(), 1, 0, 0},
          wrap_writer)
          .has_value();
  CHECK(maximum.charged_resident_bytes() == 0);
  CHECK(maximum.reserved_peak_bytes() == 0);

  CHECK(exact_fit && !one_more_byte && !overflow && !second_writer);
  CHECK(budget.charged_resident_bytes() == 60 &&
        budget.reserved_peak_bytes() == 0);
}

void test_ledger_step_reservation() {
  using edgellm::AllocationClass;
  using edgellm::AllocationFact;
  using edgellm::AllocationId;
  using edgellm::ChargeSet;
  using edgellm::Ledger;
  using edgellm::LedgerSnapshot;
  Ledger::Limits limits;
  limits.byte_limit = 100;
  limits.slot_limit = 2;
  limits.max_grants = 8;
  limits.max_records = 8;
  auto created = Ledger::create(limits);
  CHECK(created.has_value());
  if (!created) {
    return;
  }
  Ledger &ledger = *created.value();
  auto baseline_reservation = ledger.try_reserve(MemoryEstimate{60, 0, 0, 0});
  CHECK(baseline_reservation.has_value());
  const AllocationFact baseline_fact{AllocationId{1, 0, 0, 1},
                                     AllocationClass::host, 60};
  auto baseline_prepared =
      ledger.prepare(baseline_reservation.value(),
                     std::span<const AllocationFact>(&baseline_fact, 1));
  CHECK(baseline_prepared.has_value());
  if (!baseline_prepared) {
    return;
  }
  ChargeSet baseline = baseline_prepared.value().publish();
  CHECK(ledger.snapshot().resident == 60);

  WriterSlot writer;
  const MemoryEstimate fit{20, 16, 1, 4};
  auto over =
      StepReservation::acquire(ledger, MemoryEstimate{21, 16, 1, 4}, writer);
  CHECK(!over.has_value());
  if (!over) {
    CHECK(over.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(!writer.occupied());
  CHECK(ledger.snapshot().resident == 60 && ledger.snapshot().pending == 0);

  auto acquired = StepReservation::acquire(ledger, fit, writer);
  CHECK(acquired.has_value());
  if (!acquired) {
    return;
  }
  CHECK(writer.occupied());
  CHECK(acquired.value().ledger_backed());
  CHECK(acquired.value().grant().active());
  LedgerSnapshot snapshot = ledger.snapshot();
  CHECK(snapshot.resident == 60 && snapshot.pending == 40 &&
        snapshot.total == 100 && snapshot.slots == 1);

  // The capacity-one writer slot refuses a second owner even when the other
  // ledger has ample room, and takes nothing from it.
  auto ample = Ledger::create(Ledger::Limits{1000, 4, 8, 8});
  CHECK(ample.has_value());
  if (ample) {
    auto second = StepReservation::acquire(*ample.value(), fit, writer);
    CHECK(!second.has_value());
    CHECK((*ample.value()).snapshot().total == 0);
  }

  StepReservation moved = std::move(acquired.value());
  CHECK(moved.active() && !acquired.value().active());
  CHECK(writer.occupied());

  // Reconcile a materialized 20-byte KV root through the owned grant. The
  // published ChargeSet owns the charge; commit only releases the writer.
  const AllocationFact kv_fact{AllocationId{1, 1, 2, 1}, AllocationClass::kv,
                               20};
  auto prepared = ledger.prepare(moved.grant(),
                                 std::span<const AllocationFact>(&kv_fact, 1));
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  ChargeSet published = prepared.value().publish();
  snapshot = ledger.snapshot();
  CHECK(snapshot.resident == 80 && snapshot.pending == 0 &&
        snapshot.total == 80 && snapshot.slots == 1);
  CHECK(!moved.grant().active());
  auto committed = moved.commit();
  CHECK(!committed.has_value());
  CHECK(!writer.occupied());

  // An unconsumed ledger grant rolls back exactly once on destruction.
  {
    auto again =
        StepReservation::acquire(ledger, MemoryEstimate{10, 0, 0, 0}, writer);
    CHECK(again.has_value());
    CHECK(ledger.snapshot().total == 90);
  }
  snapshot = ledger.snapshot();
  CHECK(snapshot.resident == 80 && snapshot.pending == 0 &&
        snapshot.total == 80 && snapshot.slots == 1);
  CHECK(!writer.occupied());
  (void)published;
  (void)baseline;
}

} // namespace

int main() {
  test_owned_query_at_nonzero_offset();
  test_plan_rejects_bad_input();
  test_rollback_once();
  test_ledger_step_reservation();
  return edgellm::test::failures == 0 ? 0 : 1;
}

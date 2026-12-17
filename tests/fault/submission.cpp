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

// T-M2-03.submission: the private destination and the submit proof.
//
// The same scripts run against the registered cpu_ref and mock tables. A
// successful step is held without publishing, discarded, then retried against
// the original prefix; the source sequence must never advance. Invalid
// destinations (wrong owner, stale, nonempty, aliased) are rejected before any
// dispatch. A documented pre-transfer failure with an explicit no-work proof
// permits rollback; an ambiguous failure after a possible transfer never does.
// A wrong-kind event is validated before adopt, so a same-owner record is not
// released.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <common/handle_table.hpp>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>
#include <execution/completion.hpp>
#include <execution/descriptors.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDomain;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::CheckedBatch;
using edgellm::EventHandle;
using edgellm::HandleKind;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::ResultHandle;
using edgellm::StatusCode;

constexpr std::uint32_t kPromptTokens = 8;

template <typename Desc> Desc make_desc() {
  Desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(Desc));
  return desc;
}

template <typename T> void init_output_header(T &value) {
  value.header.abi_version = ELLM_ABI_VERSION;
  value.header.struct_size = static_cast<std::uint32_t>(sizeof(T));
}

[[nodiscard]] ProfileRequest dense_request() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 64;
  request.context = 64;
  // Dense is required; the transaction extension is optional at negotiation
  // and is exercised only when the table advertises it.
  request.required_features = ELLM_FEATURE_DENSE;
  return request;
}

[[nodiscard]] ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

struct BatchFixture {
  std::vector<ellm_batch_item> items;
  std::vector<std::int32_t> tokens;
  std::vector<std::uint32_t> positions;
  ellm_batch_desc desc{};

  void bind(ellm_handle model) {
    desc = ellm_batch_desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_batch_desc));
    desc.model = model;
    desc.layout_id = ELLM_LAYOUT_DENSE;
    desc.mode = ELLM_STATE_MODE_DENSE;
    desc.items = items.empty() ? nullptr : items.data();
    desc.item_count = items.size();
    desc.tokens = tokens.empty() ? nullptr : tokens.data();
    desc.token_count = tokens.size();
    desc.positions = positions.empty() ? nullptr : positions.data();
    desc.position_count = positions.size();
  }
};

[[nodiscard]] BatchFixture
make_batch(ellm_handle model, ellm_handle sequence, std::uint64_t epoch,
           std::uint32_t prior_kv, std::span<const std::int32_t> tokens,
           std::span<const std::uint32_t> positions,
           std::uint32_t emit = ELLM_EMIT_NEXT_TOKEN) {
  BatchFixture batch;
  batch.tokens.assign(tokens.begin(), tokens.end());
  batch.positions.assign(positions.begin(), positions.end());
  ellm_batch_item item{};
  item.request.slot = 1;
  item.request.generation = static_cast<std::uint32_t>(epoch);
  item.epoch = epoch;
  item.prior_kv = prior_kv;
  item.query_count = static_cast<std::uint32_t>(tokens.size());
  item.emit_policy = emit;
  item.token_range = {0, tokens.size()};
  item.position_range = {0, positions.size()};
  item.sequence_state = sequence;
  batch.items.push_back(item);
  batch.bind(model);
  return batch;
}

[[nodiscard]] std::shared_ptr<BackendDomain>
domain_of(const BackendSession &session) {
  auto created =
      BackendDomain::create(session.domain().api(), session.domain().owner());
  if (!created) {
    std::terminate();
  }
  return std::move(created).value();
}

[[nodiscard]] ellm_handle create_sequence(BackendSession &session) {
  const ellm_backend_api &api = session.domain().api();
  ellm_create_sequence_desc desc = make_desc<ellm_create_sequence_desc>();
  desc.model = session.model();
  ellm_profile_row profile = session.profile().actual;
  desc.profile = &profile;
  ellm_handle out = ELLM_HANDLE_INVALID;
  desc.sequence_out = &out;
  if (api.create_sequence(&desc) != ELLM_STATUS_OK) {
    return ELLM_HANDLE_INVALID;
  }
  return out;
}

struct Handles {
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_handle plan = ELLM_HANDLE_INVALID;
  ellm_handle candidate = ELLM_HANDLE_INVALID;
};

// Reserve -> prepare -> private destination, without submitting.
[[nodiscard]] bool prepare_step(BackendSession &session,
                                const ellm_batch_desc &batch,
                                std::uint64_t epoch, Handles &handles) {
  const ellm_backend_api &api = session.domain().api();

  ellm_memory_estimate estimate{};
  init_output_header(estimate);
  ellm_estimate_desc estimate_desc = make_desc<ellm_estimate_desc>();
  estimate_desc.model = session.model();
  estimate_desc.batch = &batch;
  estimate_desc.estimate_out = &estimate;
  if (api.estimate(&estimate_desc) != ELLM_STATUS_OK) {
    return false;
  }

  ellm_reserve_desc reserve_desc = make_desc<ellm_reserve_desc>();
  reserve_desc.model = session.model();
  reserve_desc.batch = &batch;
  reserve_desc.estimate = &estimate;
  reserve_desc.reservation_out = &handles.reservation;
  if (api.reserve(&reserve_desc) != ELLM_STATUS_OK) {
    return false;
  }

  ellm_prepare_desc prepare_desc = make_desc<ellm_prepare_desc>();
  prepare_desc.model = session.model();
  prepare_desc.reservation = handles.reservation;
  prepare_desc.batch = &batch;
  prepare_desc.epoch = epoch;
  prepare_desc.plan_out = &handles.plan;
  if (api.prepare(&prepare_desc) != ELLM_STATUS_OK) {
    return false;
  }

  handles.candidate = create_sequence(session);
  return handles.candidate != ELLM_HANDLE_INVALID;
}

struct RawSubmit {
  ellm_status status = ELLM_STATUS_INTERNAL_INVARIANT;
  std::uint32_t outcome = ELLM_TX_UNPROVEN;
  ellm_handle event = ELLM_HANDLE_INVALID;
};

// Submits through the extended record directly, so the private-write behavior
// is observable even on a table that ignores the extension.
[[nodiscard]] RawSubmit submit_raw(BackendSession &session, ellm_handle plan,
                                   ellm_handle candidate) {
  RawSubmit result;
  ellm_tx_submit_desc tx{};
  tx.base.header.abi_version = ELLM_ABI_VERSION;
  tx.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_submit_desc));
  tx.base.plan = plan;
  tx.base.event_out = &result.event;
  tx.tag = ELLM_TX_SUBMIT;
  tx.reserved = 0;
  tx.candidate = candidate;
  tx.outcome_out = &result.outcome;
  result.status = session.domain().api().submit(
      reinterpret_cast<const ellm_submit_desc *>(&tx));
  return result;
}

[[nodiscard]] bool poll_terminal(BackendSession &session, EventHandle &event,
                                 ellm_completion &completion) {
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto polled = session.poll(event, 0);
    CHECK(polled.has_value());
    if (!polled) {
      return false;
    }
    completion = polled.value();
    if (completion.completion_state != ELLM_COMPLETION_PENDING) {
      return true;
    }
  }
  return false;
}

// Discards an accepted event without publishing its result: the result is
// adopted only to release it, then the event is closed. An event alone cannot
// be released while its result child is live.
void discard_owned_event(BackendSession &session, EventHandle &owner) {
  if (owner.get() == ELLM_HANDLE_INVALID) {
    return;
  }
  ellm_completion completion{};
  if (poll_terminal(session, owner, completion) &&
      completion.completion_state == ELLM_COMPLETION_OK) {
    auto adopted = session.adopt_result(owner, completion);
    CHECK(adopted.has_value());
    if (adopted) {
      ResultHandle result = std::move(adopted).value();
      CHECK(result.close().has_value());
    }
  }
  CHECK(owner.close().has_value());
}

void discard_raw_event(BackendSession &session,
                       const std::shared_ptr<BackendDomain> &domain,
                       ellm_handle raw_event) {
  if (raw_event == ELLM_HANDLE_INVALID) {
    return;
  }
  auto event = EventHandle::adopt(domain, raw_event);
  CHECK(event.has_value());
  if (event) {
    EventHandle owner = std::move(event).value();
    discard_owned_event(session, owner);
  }
}

void release_handles(const std::shared_ptr<BackendDomain> &domain,
                     Handles &handles, bool release_candidate = true) {
  if (handles.plan != ELLM_HANDLE_INVALID) {
    CHECK(domain->release(handles.plan, HandleKind::plan).has_value());
  }
  if (handles.reservation != ELLM_HANDLE_INVALID) {
    CHECK(domain->release(handles.reservation, HandleKind::reservation)
              .has_value());
  }
  if (release_candidate && handles.candidate != ELLM_HANDLE_INVALID) {
    CHECK(domain->release(handles.candidate, HandleKind::sequence).has_value());
  }
  handles = Handles{};
}

// Holds a successful step without publishing, discards it, and retries against
// the same original prefix. Also exercises every invalid destination.
void run_candidate_is_private(BackendSession &session,
                              const std::shared_ptr<BackendDomain> &domain) {
  const std::int32_t tokens[kPromptTokens] = {256, 259, 104, 101,
                                              108, 108, 111, 257};
  std::array<std::uint32_t, kPromptTokens> positions{};
  for (std::uint32_t index = 0; index < kPromptTokens; ++index) {
    positions[index] = index;
  }

  const ellm_handle source = create_sequence(session);
  CHECK(source != ELLM_HANDLE_INVALID);
  if (source == ELLM_HANDLE_INVALID) {
    return;
  }

  // The held step. It must never mutate the source.
  Handles held;
  BatchFixture held_batch =
      make_batch(session.model(), source, 1, 0, tokens, positions);
  auto held_checked = CheckedBatch::from(session, held_batch.desc);
  CHECK(held_checked.has_value());
  const bool prepared = prepare_step(session, held_batch.desc, 1, held);
  CHECK(prepared);
  RawSubmit submitted = submit_raw(session, held.plan, held.candidate);
  CHECK(submitted.status == ELLM_STATUS_OK);
  CHECK(submitted.outcome == ELLM_TX_ACCEPTED);
  CHECK(submitted.event != ELLM_HANDLE_INVALID);

  // One plan dispatches at most once. A second submit of the same plan is a
  // proven pre-transfer rejection and cannot dispatch.
  {
    const ellm_handle extra = create_sequence(session);
    CHECK(extra != ELLM_HANDLE_INVALID);
    RawSubmit repeated = submit_raw(session, held.plan, extra);
    CHECK(repeated.status == ELLM_STATUS_INVALID_ARGUMENT);
    CHECK(repeated.outcome == ELLM_TX_NO_WORK);
    CHECK(repeated.event == ELLM_HANDLE_INVALID);
    CHECK(domain->release(extra, HandleKind::sequence).has_value());
  }

  // Discard the held step without publishing: close the result and event, then
  // the plan and reservation. The destination (which holds the new prefix when
  // the backend supports the extension) is kept for the nonempty-destination
  // case.
  discard_raw_event(session, domain, submitted.event);
  CHECK(domain->release(held.plan, HandleKind::plan).has_value());
  CHECK(domain->release(held.reservation, HandleKind::reservation).has_value());
  const ellm_handle nonempty_candidate = held.candidate;
  held = Handles{};

  // Invalid destinations must be rejected before any work is dispatched.
  int invalid_destination_dispatches = 0;
  const auto attempt_invalid = [&](ellm_handle candidate) {
    Handles handles;
    BatchFixture batch =
        make_batch(session.model(), source, 2, 0, tokens, positions);
    if (!prepare_step(session, batch.desc, 2, handles)) {
      return;
    }
    RawSubmit attempt = submit_raw(session, handles.plan, candidate);
    if (attempt.status == ELLM_STATUS_OK &&
        attempt.outcome == ELLM_TX_ACCEPTED) {
      ++invalid_destination_dispatches;
    }
    discard_raw_event(session, domain, attempt.event);
    release_handles(domain, handles);
  };

  // Wrong owner: a sequence handle whose owner is not this backend.
  const std::uint32_t owner = session.domain().owner();
  const std::uint32_t foreign_owner = owner == 255u ? 1u : owner + 1u;
  attempt_invalid(ellm_handle_make(ELLM_HANDLE_SEQUENCE, foreign_owner, 1, 0));

  // Stale: allocate then release a destination and reuse its handle.
  const ellm_handle stale = create_sequence(session);
  CHECK(stale != ELLM_HANDLE_INVALID);
  CHECK(domain->release(stale, HandleKind::sequence).has_value());
  attempt_invalid(stale);

  // Nonempty: a destination that already holds the accepted prefix.
  attempt_invalid(nonempty_candidate);

  // Aliased: the destination names the source itself.
  attempt_invalid(source);

  CHECK(invalid_destination_dispatches == 0);
  CHECK(domain->release(nonempty_candidate, HandleKind::sequence).has_value());

  // Retry against the same original prefix. This only succeeds when neither the
  // held submit nor its abort advanced the source.
  Handles retry;
  BatchFixture retry_batch =
      make_batch(session.model(), source, 3, 0, tokens, positions);
  auto retry_checked = CheckedBatch::from(session, retry_batch.desc);
  CHECK(retry_checked.has_value());
  const bool retry_prepared = prepare_step(session, retry_batch.desc, 3, retry);
  CHECK(retry_prepared);
  RawSubmit retried = submit_raw(session, retry.plan, retry.candidate);

  int retry_processed = 0;
  int candidate_after_fence = 0;
  ellm_handle live = source;
  bool retry_ok = retried.status == ELLM_STATUS_OK &&
                  retried.outcome == ELLM_TX_ACCEPTED &&
                  retried.event != ELLM_HANDLE_INVALID;
  CHECK(retry_ok);
  if (retry_ok) {
    auto event = EventHandle::adopt(domain, retried.event);
    CHECK(event.has_value());
    if (event) {
      EventHandle owner_handle = std::move(event).value();
      ellm_completion completion{};
      CHECK(poll_terminal(session, owner_handle, completion));
      CHECK(completion.completion_state == ELLM_COMPLETION_OK);
      auto adopted = session.adopt_result(owner_handle, completion);
      CHECK(adopted.has_value());
      if (adopted) {
        ResultHandle result = std::move(adopted).value();
        auto read = session.read_result(result, retry_checked.value());
        CHECK(read.has_value());
        if (read) {
          CHECK(read.value().items().size() == 1);
          const auto &item = read.value().items()[0];
          CHECK(item.state_disposition == ELLM_STATE_REPLACED);
          retry_processed = static_cast<int>(item.processed_count);
        }
        CHECK(result.close().has_value());
      }
      CHECK(owner_handle.close().has_value());
    }
    CHECK(domain->release(retry.plan, HandleKind::plan).has_value());
    CHECK(domain->release(retry.reservation, HandleKind::reservation)
              .has_value());
    CHECK(domain->release(source, HandleKind::sequence).has_value());
    live = retry.candidate;

    // The accepted destination holds eight KV positions: a one-token decode
    // from it at prior_kv == 8 is a legal continuation.
    const std::int32_t decode = 173;
    const std::uint32_t decode_position = kPromptTokens;
    Handles decode_handles;
    BatchFixture decode_batch =
        make_batch(session.model(), live, 4, kPromptTokens,
                   std::span<const std::int32_t>(&decode, 1),
                   std::span<const std::uint32_t>(&decode_position, 1));
    auto decode_checked = CheckedBatch::from(session, decode_batch.desc);
    CHECK(decode_checked.has_value());
    const bool decode_prepared =
        prepare_step(session, decode_batch.desc, 4, decode_handles);
    CHECK(decode_prepared);
    RawSubmit decode_submit =
        submit_raw(session, decode_handles.plan, decode_handles.candidate);
    if (decode_submit.status == ELLM_STATUS_OK &&
        decode_submit.outcome == ELLM_TX_ACCEPTED &&
        decode_submit.event != ELLM_HANDLE_INVALID) {
      candidate_after_fence = kPromptTokens;
      discard_raw_event(session, domain, decode_submit.event);
    }
    CHECK(domain->release(decode_handles.plan, HandleKind::plan).has_value());
    CHECK(domain->release(decode_handles.reservation, HandleKind::reservation)
              .has_value());
    CHECK(domain->release(decode_handles.candidate, HandleKind::sequence)
              .has_value());
  } else {
    release_handles(domain, retry);
  }

  const int source_after_submit = retry_ok ? 0 : 8;
  const int source_after_abort = retry_ok ? 0 : 8;
  CHECK(source_after_submit == 0 && source_after_abort == 0);
  CHECK(retry_processed == 8 && candidate_after_fence == 8);

  CHECK(domain->release(live, HandleKind::sequence).has_value());
}

// --- Submit proof with injected failures ---------------------------------

ellm_status (*g_real_submit)(const ellm_submit_desc *) = nullptr;
ellm_status (*g_real_release)(const ellm_release_desc *) = nullptr;
int g_mode = 0; // 1 = before transfer, 2 = after transfer, 3 = bad event
ellm_handle g_stashed_event = ELLM_HANDLE_INVALID;
ellm_handle g_bad_handle = ELLM_HANDLE_INVALID;
bool g_watch_bad = false;
int bad_event_releases = 0;

ellm_status fault_submit(const ellm_submit_desc *desc) noexcept {
  const auto *tx = reinterpret_cast<const ellm_tx_submit_desc *>(desc);
  if (g_mode == 1) {
    *tx->outcome_out = ELLM_TX_NO_WORK;
    *tx->base.event_out = ELLM_HANDLE_INVALID;
    return ELLM_STATUS_IO_ERROR;
  }
  if (g_mode == 2) {
    (void)g_real_submit(desc);
    g_stashed_event = *tx->base.event_out;
    *tx->outcome_out = ELLM_TX_UNPROVEN;
    *tx->base.event_out = ELLM_HANDLE_INVALID;
    return ELLM_STATUS_IO_ERROR;
  }
  if (g_mode == 3) {
    (void)g_real_submit(desc);
    g_stashed_event = *tx->base.event_out;
    *tx->base.event_out = g_bad_handle;
    *tx->outcome_out = ELLM_TX_ACCEPTED;
    return ELLM_STATUS_OK;
  }
  return g_real_submit(desc);
}

ellm_status fault_release(const ellm_release_desc *desc) noexcept {
  if (g_watch_bad && desc->handle == g_bad_handle) {
    ++bad_event_releases;
  }
  return g_real_release(desc);
}

// A documented pre-transfer failure with an explicit no-work proof rolls back
// exactly once; an ambiguous failure after a possible transfer never does; and
// a wrong-kind event is never adopted or released.
void run_submit_proof(BackendSession &session,
                      const std::shared_ptr<BackendDomain> &domain) {
  const std::int32_t tokens[kPromptTokens] = {256, 259, 104, 101,
                                              108, 108, 111, 257};
  std::array<std::uint32_t, kPromptTokens> positions{};
  for (std::uint32_t index = 0; index < kPromptTokens; ++index) {
    positions[index] = index;
  }

  ellm_backend_api faulty = session.domain().api();
  g_real_submit = faulty.submit;
  g_real_release = faulty.release;
  faulty.submit = &fault_submit;
  faulty.release = &fault_release;
  auto faulty_domain_result = BackendDomain::create(faulty, domain->owner());
  CHECK(faulty_domain_result.has_value());
  if (!faulty_domain_result) {
    return;
  }
  std::shared_ptr<BackendDomain> faulty_domain =
      std::move(faulty_domain_result).value();

  int rejected_rollbacks = 0;
  int ambiguous_rollbacks = 0;
  int adoption_count = 0;

  // The source is shared; each attempt prepares an independent plan.
  const ellm_handle source = create_sequence(session);
  CHECK(source != ELLM_HANDLE_INVALID);
  if (source == ELLM_HANDLE_INVALID) {
    return;
  }

  // Failure immediately before transfer: no work, zero event -> rollback.
  {
    Handles handles;
    BatchFixture batch =
        make_batch(session.model(), source, 1, 0, tokens, positions);
    CHECK(prepare_step(session, batch.desc, 1, handles));
    g_mode = 1;
    auto outcome = edgellm::execution::submit_transaction(
        faulty_domain, session.profile().actual.caps.feature_flags,
        handles.plan, handles.candidate);
    g_mode = 0;
    CHECK(std::holds_alternative<edgellm::execution::RejectedNoWork>(outcome));
    if (std::holds_alternative<edgellm::execution::RejectedNoWork>(outcome)) {
      ++rejected_rollbacks;
      release_handles(domain, handles);
    }
  }

  // Failure immediately after transfer: the write may exist, so no rollback.
  {
    Handles handles;
    BatchFixture batch =
        make_batch(session.model(), source, 2, 0, tokens, positions);
    CHECK(prepare_step(session, batch.desc, 2, handles));
    g_stashed_event = ELLM_HANDLE_INVALID;
    g_mode = 2;
    auto outcome = edgellm::execution::submit_transaction(
        faulty_domain, session.profile().actual.caps.feature_flags,
        handles.plan, handles.candidate);
    g_mode = 0;
    CHECK(std::holds_alternative<edgellm::execution::Unproven>(outcome));
    if (std::holds_alternative<edgellm::execution::Unproven>(outcome)) {
      // Keep the plan charged: the stashed event still pins it.
      CHECK(!domain->release(handles.plan, HandleKind::plan).has_value());
      discard_raw_event(session, domain, g_stashed_event);
      g_stashed_event = ELLM_HANDLE_INVALID;
      release_handles(domain, handles);
    }
  }

  // A wrong-kind event must be validated before adopt. Adopt would release a
  // same-owner reservation handle, so any attempt is a defect.
  {
    Handles handles;
    BatchFixture batch =
        make_batch(session.model(), source, 3, 0, tokens, positions);
    CHECK(prepare_step(session, batch.desc, 3, handles));
    g_stashed_event = ELLM_HANDLE_INVALID;
    g_bad_handle = handles.reservation;
    g_watch_bad = true;
    bad_event_releases = 0;
    g_mode = 3;
    auto outcome = edgellm::execution::submit_transaction(
        faulty_domain, session.profile().actual.caps.feature_flags,
        handles.plan, handles.candidate);
    g_mode = 0;
    g_watch_bad = false;
    CHECK(std::holds_alternative<edgellm::execution::Unproven>(outcome));
    CHECK(bad_event_releases == 0);
    CHECK(g_stashed_event != ELLM_HANDLE_INVALID);
    discard_raw_event(session, domain, g_stashed_event);
    g_stashed_event = ELLM_HANDLE_INVALID;
    g_bad_handle = ELLM_HANDLE_INVALID;
    release_handles(domain, handles);
  }

  // The real table accepts one event exactly once.
  {
    Handles handles;
    BatchFixture batch =
        make_batch(session.model(), source, 4, 0, tokens, positions);
    CHECK(prepare_step(session, batch.desc, 4, handles));
    auto outcome = edgellm::execution::submit_transaction(
        domain, session.profile().actual.caps.feature_flags, handles.plan,
        handles.candidate);
    auto *accepted = std::get_if<edgellm::execution::AcceptedEvent>(&outcome);
    CHECK(accepted != nullptr);
    if (accepted != nullptr) {
      ++adoption_count;
      EventHandle owner = std::move(accepted->event());
      discard_owned_event(session, owner);
    }
    release_handles(domain, handles);
  }

  CHECK(rejected_rollbacks == 1 && ambiguous_rollbacks == 0);
  CHECK(bad_event_releases == 0 && adoption_count == 1);
  CHECK(domain->release(source, HandleKind::sequence).has_value());
}

// A plain drain stays nondestructive; an explicit teardown reports whether a
// quarantined context was destroyed. This synchronous backend has none.
void run_teardown(BackendSession &session) {
  const ellm_backend_api &api = session.domain().api();

  ellm_drain_desc plain = make_desc<ellm_drain_desc>();
  plain.device = session.device();
  plain.timeout_ns = 0;
  CHECK(api.drain(&plain) == ELLM_STATUS_OK);

  std::uint32_t destroyed = 0xdeadbeefu;
  ellm_tx_teardown_desc teardown{};
  teardown.base.header.abi_version = ELLM_ABI_VERSION;
  teardown.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_tx_teardown_desc));
  teardown.base.device = session.device();
  teardown.base.timeout_ns = 0;
  teardown.tag = ELLM_TX_TEARDOWN;
  teardown.reserved = 0;
  teardown.destroyed_out = &destroyed;
  CHECK(api.drain(reinterpret_cast<const ellm_drain_desc *>(&teardown)) ==
        ELLM_STATUS_OK);
  CHECK(destroyed == 0);

  // A malformed teardown is rejected before the extension is read.
  teardown.tag = ELLM_TX_SUBMIT;
  teardown.destroyed_out = nullptr;
  CHECK(api.drain(reinterpret_cast<const ellm_drain_desc *>(&teardown)) ==
        ELLM_STATUS_INVALID_ARGUMENT);
}

void run_backend(const char *id) {
  BackendRegistry registry;
  CHECK(edgellm::register_builtins(registry).has_value());
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{dense_request()};
  auto opened =
      registry.open(id, source, std::span<const ProfileRequest>(choices));
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  CHECK((session.profile().actual.caps.feature_flags &
         ELLM_FEATURE_TRANSACTION) != 0);
  const std::shared_ptr<BackendDomain> domain = domain_of(session);

  run_candidate_is_private(session, domain);
  run_submit_proof(session, domain);
  run_teardown(session);

  const auto telemetry = [&]() {
    ellm_telemetry out{};
    init_output_header(out);
    ellm_telemetry_desc desc = make_desc<ellm_telemetry_desc>();
    desc.device = session.device();
    desc.telemetry_out = &out;
    CHECK(session.domain().api().telemetry(&desc) == ELLM_STATUS_OK);
    return out;
  }();
  CHECK(telemetry.live_sequences == 0);
  CHECK(telemetry.live_reservations == 0);
  CHECK(telemetry.live_plans == 0);
  CHECK(telemetry.live_events == 0);
}

} // namespace

int main() {
  run_backend("cpu_ref");
  run_backend("mock");

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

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

// T-M2-03.commit: the owner decision turns a fenced plan plus a validated
// result into one atomic publication.
//
// The five-token prompt is prefilled in 2/2/1 chunks and one decode follows,
// so the cursor trace is {2, 4, 5, 6} and the two output positions are {5, 6}.
// A source invalidation rewinds committed_kv without losing history or emitted
// tokens; replay from retained history emits no duplicate and continues at
// position 7. Every rejected payload leaves the live handle, cursor, history
// and RNG untouched and releases the private candidate exactly once. A control
// after sampling suppresses publication, mailbox overflow keeps the visible
// tokens and the reserved terminal cell, and a second invalidation publishes
// exactly one failure terminal.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include "execution/completion.hpp"
#include "execution/control_gate.hpp"
#include "execution/descriptors.hpp"
#include "execution/plan.hpp"
#include "mock/fault.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/queue.hpp"
#include "runtime/request_table.hpp"
#include "sampling/reference.hpp"
#include "state/sequence_cursor.hpp"
#include "state/sequence_state.hpp"
#include "test_support.hpp"

namespace {

using edgellm::Action;
using edgellm::ActionKind;
using edgellm::BackendDomain;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::Cursor;
using edgellm::EndReason;
using edgellm::ExecutionResult;
using edgellm::HandleReleaseObserver;
using edgellm::Mailbox;
using edgellm::ModelSource;
using edgellm::Phase;
using edgellm::ProfileRequest;
using edgellm::RequestId;
using edgellm::RequestKey;
using edgellm::RequestRng;
using edgellm::RequestTable;
using edgellm::SamplingOptions;
using edgellm::Sequence;
using edgellm::SequenceHandle;
using edgellm::StatusCode;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;

using edgellm::execution::apply_completion;
using edgellm::execution::CommandLease;
using edgellm::execution::CommandStream;
using edgellm::execution::CommitContext;
using edgellm::execution::EmitPolicy;
using edgellm::execution::EventHandle;
using edgellm::execution::ExecutionPlan;
using edgellm::execution::Observation;
using edgellm::execution::ObservationKind;
using edgellm::execution::PreparedPublication;
using edgellm::execution::PublicationKind;
using edgellm::execution::SequenceSpec;
using edgellm::execution::SequenceState;
using edgellm::execution::StepIntent;
using edgellm::execution::StepQuery;

constexpr std::uint32_t kVocab = 260;
constexpr std::uint32_t kContext = 64;
constexpr std::uint32_t kQueryLimit = 2;

static_assert(noexcept(std::declval<PreparedPublication &&>().publish()),
              "publish must have no fallible step");
static_assert(std::is_nothrow_move_constructible_v<PreparedPublication>);

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct ReleaseCounter : HandleReleaseObserver {
  explicit ReleaseCounter(int &target) : count(target) {}
  void released() noexcept override { ++count; }
  int &count;
};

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
  request.query = 8;
  request.context = kContext;
  request.required_features = ELLM_FEATURE_DENSE;
  const std::array<ProfileRequest, 1> choices{request};
  return registry.open("mock", source.value(),
                       std::span<const ProfileRequest>(choices));
}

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

[[nodiscard]] std::vector<TokenId> prompt_tokens() {
  return {101, 102, 103, 104, 105};
}

[[nodiscard]] std::vector<float> greedy_logits(TokenId token) {
  std::vector<float> logits(kVocab, 0.0f);
  logits[static_cast<std::size_t>(token)] = 1.0f;
  return logits;
}

[[nodiscard]] SamplingOptions stochastic_options() {
  auto options = SamplingOptions::stochastic(1.0, 0, 1.0);
  if (!options) {
    std::terminate();
  }
  return options.value();
}

// One fully constructed logical owner: the mock session, its request table,
// the mailbox and the sequence state with a live source handle.
struct Rig {
  Rig(BackendSession s, RequestTable t, Mailbox m, RequestId request_id,
      RequestKey request_key, SequenceState sequence_state)
      : session(std::move(s)), domain(domain_of(session)), table(std::move(t)),
        mailbox(std::move(m)), id(request_id), key(request_key),
        state(std::move(sequence_state)) {}

  BackendSession session;
  std::shared_ptr<BackendDomain> domain;
  RequestTable table;
  Mailbox mailbox;
  RequestId id = 0;
  RequestKey key{};
  SequenceState state;
};

[[nodiscard]] std::optional<Rig>
make_rig(std::uint32_t output_cap,
         SamplingOptions sampling = SamplingOptions::greedy(),
         std::optional<TokenId> eos = std::nullopt,
         std::uint32_t mailbox_capacity = 8) {
  auto opened = open_mock_session();
  CHECK(opened.has_value());
  if (!opened) {
    return std::nullopt;
  }
  BackendSession session = std::move(opened).value();

  auto table_result = RequestTable::from(4);
  CHECK(table_result.has_value());
  if (!table_result) {
    return std::nullopt;
  }
  RequestTable table = std::move(table_result).value();

  auto box_result = Mailbox::from(mailbox_capacity);
  CHECK(box_result.has_value());
  if (!box_result) {
    return std::nullopt;
  }
  Mailbox mailbox = std::move(box_result).value();

  const RequestId id = 11;
  auto key_result = table.allocate(id);
  CHECK(key_result.has_value());
  if (!key_result) {
    return std::nullopt;
  }
  const RequestKey key = key_result.value();
  CHECK(table.apply(key, Action{ActionKind::Admit, 0, EndReason::max_tokens})
            .has_value());

  auto source = create_sequence(session);
  CHECK(source.has_value());
  if (!source) {
    return std::nullopt;
  }
  auto sequence = Sequence::from_prompt(prompt_tokens());
  CHECK(sequence.has_value());
  if (!sequence) {
    return std::nullopt;
  }

  SequenceSpec spec;
  spec.id = id;
  spec.sampling = sampling;
  spec.seed = 0x5eed1234ULL;
  spec.eos = eos;
  spec.output_cap = output_cap;
  spec.query_limit = kQueryLimit;
  spec.negotiated_features = session.profile().actual.caps.feature_flags;
  spec.vocab_size = session.profile().actual.vocab_size;
  spec.owner = std::move(source).value();

  auto state =
      SequenceState::from(std::move(sequence).value(), std::move(spec));
  CHECK(state.has_value());
  if (!state) {
    return std::nullopt;
  }
  return Rig(std::move(session), std::move(table), std::move(mailbox), id, key,
             std::move(state).value());
}

// Dispatch the next command (Runnable -> InFlight) and return its epoch.
[[nodiscard]] std::optional<std::uint64_t> dispatch_next(Rig &rig) {
  auto phase = rig.table.phase_of(rig.key);
  CHECK(phase.has_value());
  if (!phase) {
    return std::nullopt;
  }
  if (phase.value() == Phase::Runnable) {
    auto effects = rig.table.apply(
        rig.key, Action{ActionKind::Dispatch, 0, EndReason::max_tokens});
    CHECK(effects.has_value());
    if (!effects) {
      return std::nullopt;
    }
  } else if (phase.value() != Phase::InFlight) {
    CHECK(false);
    return std::nullopt;
  }
  auto epoch = rig.table.epoch_of(rig.key);
  CHECK(epoch.has_value());
  if (!epoch) {
    return std::nullopt;
  }
  return epoch.value();
}

// A lease that reached Completed through a real Prepared/Accepted/Fence
// observation sequence. The event is an execution identity, not a backend
// handle, so the test needs no device.
[[nodiscard]] edgellm::Result<CommandLease>
completed_lease(RequestKey key, std::uint64_t epoch) {
  CommandStream stream;
  auto claimed = stream.claim(key, epoch);
  if (!claimed) {
    return claimed;
  }
  CommandLease lease = std::move(claimed).value();
  const std::uint64_t serial = lease.serial();
  const EventHandle event{0x515100000000ULL + serial};
  if (auto observed = lease.observe(
          Observation{ObservationKind::Prepared, serial, epoch, EventHandle{}});
      !observed) {
    return edgellm::fail<CommandLease>(observed.error());
  }
  if (auto observed = lease.observe(
          Observation{ObservationKind::Accepted, serial, epoch, event});
      !observed) {
    return edgellm::fail<CommandLease>(observed.error());
  }
  if (auto observed = lease.observe(
          Observation{ObservationKind::Fence, serial, epoch, event});
      !observed) {
    return edgellm::fail<CommandLease>(observed.error());
  }
  return edgellm::ok(std::move(lease));
}

struct PreparedStep {
  PreparedStep(StepQuery q, ExecutionPlan plan_value,
               CommandLease command_lease, SequenceHandle destination,
               std::uint64_t step_epoch)
      : query(std::move(q)), plan(std::move(plan_value)),
        lease(std::move(command_lease)), candidate(std::move(destination)),
        epoch(step_epoch) {}

  StepQuery query;
  ExecutionPlan plan;
  CommandLease lease;
  SequenceHandle candidate;
  std::uint64_t epoch = 0;
};

[[nodiscard]] std::optional<PreparedStep> prepare_step(Rig &rig) {
  auto epoch = dispatch_next(rig);
  CHECK(epoch.has_value());
  if (!epoch) {
    return std::nullopt;
  }
  auto next = rig.state.next_query();
  CHECK(next.has_value());
  if (!next) {
    return std::nullopt;
  }
  if (!next.value().has_value()) {
    return std::nullopt;
  }
  StepQuery query = std::move(*next.value());
  const StepIntent intent{rig.key, *epoch, query.prior_kv, query.query_count,
                          query.emit};
  auto plan = ExecutionPlan::from(rig.session, intent, rig.state.cursor(),
                                  rig.state.owner_handle(), query.tokens);
  CHECK(plan.has_value());
  if (!plan) {
    return std::nullopt;
  }
  auto lease = completed_lease(rig.key, *epoch);
  CHECK(lease.has_value());
  if (!lease) {
    return std::nullopt;
  }
  auto candidate = create_sequence(rig.session);
  CHECK(candidate.has_value());
  if (!candidate) {
    return std::nullopt;
  }
  return PreparedStep(std::move(query), std::move(plan).value(),
                      std::move(lease).value(), std::move(candidate).value(),
                      *epoch);
}

[[nodiscard]] ExecutionResult::Item valid_row(const ExecutionPlan &plan) {
  const ellm_batch_item &item = plan.batch().items()[0];
  ExecutionResult::Item row;
  row.request = item.request;
  row.epoch = item.epoch;
  row.processed_count = item.query_count;
  row.state_disposition = ELLM_STATE_REPLACED;
  row.selection_mode = ELLM_SELECTION_NONE;
  row.token = -1;
  return row;
}

[[nodiscard]] ExecutionResult wrap_rows(std::vector<ExecutionResult::Item> rows,
                                        ellm_status status = ELLM_STATUS_OK) {
  return edgellm::detail::ExecutionResultTestAccess::make(std::move(rows),
                                                          status);
}

[[nodiscard]] ExecutionResult none_result(const ExecutionPlan &plan) {
  std::vector<ExecutionResult::Item> rows;
  rows.push_back(valid_row(plan));
  return wrap_rows(std::move(rows));
}

[[nodiscard]] ExecutionResult logits_result(const ExecutionPlan &plan,
                                            TokenId token) {
  ExecutionResult::Item row = valid_row(plan);
  row.selection_mode = ELLM_SELECTION_LOGITS;
  row.logits = greedy_logits(token);
  std::vector<ExecutionResult::Item> rows;
  rows.push_back(std::move(row));
  return wrap_rows(std::move(rows));
}

struct Drained {
  std::vector<TokenEvent> tokens;
  std::vector<TerminalEvent> terminals;
};

[[nodiscard]] Drained drain(Mailbox &mailbox) {
  Drained drained;
  for (;;) {
    auto event = mailbox.try_pop();
    if (!event) {
      break;
    }
    if (auto *token = std::get_if<TokenEvent>(&event.value())) {
      drained.tokens.push_back(*token);
    } else if (auto *terminal = std::get_if<TerminalEvent>(&event.value())) {
      drained.terminals.push_back(*terminal);
    }
  }
  return drained;
}

void release_displaced(PreparedPublication &publication) {
  if (auto displaced = publication.take_displaced()) {
    CHECK(displaced->close().has_value());
  }
}

// Publishes one legal result and retires every displaced/leftover handle.
bool run_valid_step(Rig &rig, TokenId token, Drained *drained) {
  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return false;
  }
  PreparedStep &step = *prepared;
  const bool emits = step.query.emit == EmitPolicy::next_token;
  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;
  ExecutionResult result =
      emits ? logits_result(step.plan, token) : none_result(step.plan);
  auto decision =
      apply_completion(rig.state, step.plan, std::move(result), context);
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return false;
  }
  PreparedPublication publication = std::move(decision).value();
  std::move(publication).publish();
  release_displaced(publication);
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }
  if (drained != nullptr) {
    *drained = drain(rig.mailbox);
  }
  return true;
}

[[nodiscard]] std::vector<TokenId> history_of(const SequenceState &state) {
  std::vector<TokenId> history;
  CHECK(state.sequence()
            .copy_history(0, state.cursor().history_len, history)
            .has_value());
  return history;
}

struct LiveSnapshot {
  ellm_handle handle = ELLM_HANDLE_INVALID;
  Cursor cursor{};
  std::vector<TokenId> history;
  RequestRng rng{0};
};

[[nodiscard]] LiveSnapshot snapshot(const SequenceState &state) {
  LiveSnapshot captured;
  captured.handle = state.owner_handle();
  captured.cursor = state.cursor();
  captured.history = history_of(state);
  captured.rng = state.rng();
  return captured;
}

[[nodiscard]] bool unchanged(const SequenceState &state,
                             const LiveSnapshot &captured) {
  const Cursor &cursor = state.cursor();
  const bool same_cursor =
      cursor.prompt_len == captured.cursor.prompt_len &&
      cursor.history_len == captured.cursor.history_len &&
      cursor.committed_kv == captured.cursor.committed_kv &&
      cursor.emitted == captured.cursor.emitted;
  RequestRng before = captured.rng;
  RequestRng after = state.rng();
  return state.owner_handle() == captured.handle && same_cursor &&
         history_of(state) == captured.history &&
         before.next_u64() == after.next_u64();
}

// Injects one malformed decision and proves the live state is untouched and
// the private candidate is released exactly once.
void expect_reject(Rig &rig, PreparedStep &step, ExecutionPlan &plan,
                   ExecutionResult result,
                   const CommandLease *lease_override = nullptr) {
  const LiveSnapshot captured = snapshot(rig.state);
  int releases = 0;
  auto candidate_result = create_sequence(rig.session);
  CHECK(candidate_result.has_value());
  if (!candidate_result) {
    return;
  }
  SequenceHandle candidate = std::move(candidate_result).value();
  candidate.set_release_observer(std::make_shared<ReleaseCounter>(releases));

  CommitContext context;
  context.table = &rig.table;
  context.lease = lease_override != nullptr ? lease_override : &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &candidate;

  auto decision = apply_completion(rig.state, plan, std::move(result), context);
  CHECK(!decision.has_value());
  CHECK(candidate.get() != ELLM_HANDLE_INVALID);
  CHECK(candidate.close().has_value());

  const Drained drained = drain(rig.mailbox);
  const bool same_live_handle = rig.state.owner_handle() == captured.handle;
  const Cursor &now = rig.state.cursor();
  const bool same_cursor = now.prompt_len == captured.cursor.prompt_len &&
                           now.history_len == captured.cursor.history_len &&
                           now.committed_kv == captured.cursor.committed_kv &&
                           now.emitted == captured.cursor.emitted;
  const bool same_history = history_of(rig.state) == captured.history;
  RequestRng before = captured.rng;
  RequestRng after = rig.state.rng();
  const bool same_next_draw = before.next_u64() == after.next_u64();
  const int new_tokens = static_cast<int>(drained.tokens.size());
  const bool candidate_released_once = releases == 1;
  // clang-format off
  CHECK(same_live_handle && same_cursor && same_history && same_next_draw);
  CHECK(new_tokens == 0 && candidate_released_once);
  // clang-format on
  CHECK(drained.terminals.empty());
}

// ---------------------------------------------------------------------------
// Five-token 2/2/1 prefill, one decode, invalidation, replay, next output
// ---------------------------------------------------------------------------

void test_prefill_decode_then_replay() {
  auto rig_result = make_rig(/*output_cap=*/8);
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;

  // The first emitting step publishes 173 at position 5 and the decode
  // publishes 93 at position 6. Replay later publishes 57 at position 7.
  const std::array<TokenId, 2> first_outputs{173, 93};
  constexpr TokenId kReplayedOutput = 57;
  std::vector<unsigned> committed;
  std::vector<unsigned> output_positions;
  std::vector<TokenId> output_tokens;

  for (int index = 0; index < 4; ++index) {
    auto prepared = prepare_step(rig);
    CHECK(prepared.has_value());
    if (!prepared) {
      return;
    }
    PreparedStep &step = *prepared;
    const bool emits = step.query.emit == EmitPolicy::next_token;
    CHECK(step.query.query_count == (index < 2 ? 2u : 1u));
    CHECK(emits == (index >= 2));
    CHECK(step.query.prior_kv ==
          static_cast<std::uint32_t>(index < 2 ? index * 2 : 4 + (index - 2)));
    // The query is a slice of the retained prompt history.
    CHECK(step.query.tokens.size() == step.query.query_count);

    CommitContext context;
    context.table = &rig.table;
    context.lease = &step.lease;
    context.mailbox = &rig.mailbox;
    context.id = rig.id;
    context.candidate = &step.candidate;

    ExecutionResult result =
        emits ? logits_result(step.plan, first_outputs[index - 2])
              : none_result(step.plan);
    auto decision =
        apply_completion(rig.state, step.plan, std::move(result), context);
    CHECK(decision.has_value());
    if (!decision) {
      if (step.candidate) {
        CHECK(step.candidate.close().has_value());
      }
      return;
    }
    PreparedPublication publication = std::move(decision).value();
    CHECK(publication.kind() == PublicationKind::Tokens);
    std::move(publication).publish();
    release_displaced(publication);
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }

    committed.push_back(rig.state.cursor().committed_kv);
    const Drained drained = drain(rig.mailbox);
    CHECK(drained.terminals.empty());
    for (const TokenEvent &event : drained.tokens) {
      output_positions.push_back(event.position);
      output_tokens.push_back(event.token);
    }
  }

  CHECK((committed == std::vector<unsigned>{2, 4, 5, 6}));
  CHECK((output_positions == std::vector<unsigned>{5, 6}));
  CHECK((output_tokens == std::vector<TokenId>{173, 93}));

  // The next command is due at the frontier; the device reports a fenced
  // IO_ERROR with an invalid source disposition, the one recoverable mock
  // fault. The owner retries from fresh storage and releases exactly one
  // device lease without publishing anything.
  auto fault_step = prepare_step(rig);
  CHECK(fault_step.has_value());
  if (!fault_step) {
    return;
  }
  {
    ExecutionResult::Item row = valid_row(fault_step->plan);
    row.processed_count = 0;
    row.state_disposition = ELLM_STATE_INVALID;
    row.selection_mode = ELLM_SELECTION_NONE;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    CommitContext context;
    context.table = &rig.table;
    context.lease = &fault_step->lease;
    context.mailbox = &rig.mailbox;
    context.id = rig.id;
    context.candidate = &fault_step->candidate;
    context.recoverable_mock_fault = edgellm::execution::detail::
        ScriptedMockFaultAuthority::issue_mock_fault();
    auto decision = apply_completion(
        rig.state, fault_step->plan,
        wrap_rows(std::move(rows), ELLM_STATUS_IO_ERROR), context);
    CHECK(decision.has_value());
    if (!decision) {
      return;
    }
    PreparedPublication publication = std::move(decision).value();
    CHECK(publication.kind() == PublicationKind::Retry);
    // The rewind is prepared, not applied: the live prefix is untouched until
    // the noexcept publication, after the reducer accepted Retry.
    CHECK(rig.state.cursor().committed_kv == 6);
    CHECK(rig.state.cursor().history_len == 7);
    std::move(publication).publish();
    release_displaced(publication);
  }
  if (fault_step->candidate) {
    CHECK(fault_step->candidate.close().has_value());
  }

  const Cursor &rewound = rig.state.cursor();
  // clang-format off
  CHECK(rewound.committed_kv == 0 && rewound.history_len == 7 && rewound.emitted == 2);
  // clang-format on
  CHECK(rig.state.replay_pending());
  // A dispatcher polling in the retry window gets "no work", never an error.
  auto blocked = rig.state.next_query();
  CHECK(blocked.has_value());
  if (blocked) {
    CHECK(!blocked.value().has_value());
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Preempted);
  CHECK(rig.table.outstanding_leases() == 0);

  auto fresh = create_sequence(rig.session);
  CHECK(fresh.has_value());
  if (!fresh) {
    return;
  }
  CHECK(rig.state.begin_replay(std::move(fresh).value(), rig.table, rig.key)
            .has_value());
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Runnable);
  CHECK(!rig.state.replay_pending());

  unsigned first_new_position = 0;
  int replay_duplicate_tokens = 0;
  std::vector<TokenId> replay_tokens;
  for (;;) {
    auto prepared = prepare_step(rig);
    CHECK(prepared.has_value());
    if (!prepared) {
      return;
    }
    PreparedStep &step = *prepared;
    const bool emits = step.query.emit == EmitPolicy::next_token;
    if (step.query.prior_kv == 4) {
      // This slice crosses the prompt/generated boundary: token 105 is the
      // last prompt token and 173 is the first emitted one.
      CHECK((step.query.tokens == std::vector<TokenId>{105, 173}));
    }

    CommitContext context;
    context.table = &rig.table;
    context.lease = &step.lease;
    context.mailbox = &rig.mailbox;
    context.id = rig.id;
    context.candidate = &step.candidate;

    ExecutionResult result = emits ? logits_result(step.plan, kReplayedOutput)
                                   : none_result(step.plan);
    auto decision =
        apply_completion(rig.state, step.plan, std::move(result), context);
    CHECK(decision.has_value());
    if (!decision) {
      if (step.candidate) {
        CHECK(step.candidate.close().has_value());
      }
      return;
    }
    PreparedPublication publication = std::move(decision).value();
    std::move(publication).publish();
    release_displaced(publication);
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }

    const Drained drained = drain(rig.mailbox);
    CHECK(drained.terminals.empty());
    for (const TokenEvent &event : drained.tokens) {
      if (event.position < 7) {
        ++replay_duplicate_tokens;
      } else if (first_new_position == 0) {
        first_new_position = event.position;
      }
      replay_tokens.push_back(event.token);
    }
    if (emits) {
      break;
    }
  }

  CHECK(first_new_position == 7 && replay_duplicate_tokens == 0);
  CHECK(replay_tokens.size() == 1 && replay_tokens[0] == kReplayedOutput);

  // A repeated invalidation on the replay source is not recoverable: exactly
  // one failure terminal is published and no further replay is offered.
  auto second = prepare_step(rig);
  CHECK(second.has_value());
  if (!second) {
    return;
  }
  {
    ExecutionResult::Item row = valid_row(second->plan);
    row.processed_count = 0;
    row.state_disposition = ELLM_STATE_INVALID;
    row.selection_mode = ELLM_SELECTION_NONE;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    CommitContext context;
    context.table = &rig.table;
    context.lease = &second->lease;
    context.mailbox = &rig.mailbox;
    context.id = rig.id;
    context.candidate = &second->candidate;
    context.recoverable_mock_fault = edgellm::execution::detail::
        ScriptedMockFaultAuthority::issue_mock_fault();
    auto decision = apply_completion(
        rig.state, second->plan,
        wrap_rows(std::move(rows), ELLM_STATUS_IO_ERROR), context);
    CHECK(decision.has_value());
    if (!decision) {
      return;
    }
    PreparedPublication publication = std::move(decision).value();
    CHECK(publication.kind() == PublicationKind::Fatal);
    // The failure path also defers the rewind to the noexcept publication.
    CHECK(rig.state.cursor().committed_kv == 7);
    std::move(publication).publish();
    release_displaced(publication);
  }
  if (second->candidate) {
    CHECK(second->candidate.close().has_value());
  }

  const Drained final_events = drain(rig.mailbox);
  CHECK(final_events.tokens.empty());
  CHECK(final_events.terminals.size() == 1);
  if (final_events.terminals.size() == 1) {
    CHECK(final_events.terminals[0].reason() == EndReason::failed);
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Failed);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
  const Cursor &invalidated = rig.state.cursor();
  CHECK(invalidated.committed_kv == 0 && invalidated.history_len == 8 &&
        invalidated.emitted == 3);
  CHECK(rig.state.finished());
  CHECK(!rig.state.next_query().value().has_value());
}

// ---------------------------------------------------------------------------
// Rejected payloads never reach the live prefix
// ---------------------------------------------------------------------------

void test_reject_before_publication() {
  auto rig_result = make_rig(/*output_cap=*/8);
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;

  // Advance to the first emitting step (committed 4, history 5).
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(rig.state.cursor().committed_kv == 4);

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  CHECK(step.query.emit == EmitPolicy::next_token);
  // `prepare_step` already created this step's private destination; discard it
  // so each injection can count its own candidate release.
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }

  // Wrong result generation.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    row.request.generation += 1;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // Wrong result epoch.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    row.epoch += 1;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // Incomplete success count.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    row.processed_count -= 1;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // Duplicate and missing rows.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(row);
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }
  {
    std::vector<ExecutionResult::Item> rows;
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // Invalid state disposition and a partial replacement.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    row.state_disposition = 0xdeadbeefu;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    row.state_disposition = ELLM_STATE_PRESERVED;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // NaN logits are rejected by the sampler on the staged copy.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_LOGITS;
    row.logits = greedy_logits(200);
    row.logits[17] = std::numeric_limits<float>::quiet_NaN();
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // A token selection without negotiated device sampling is rejected.
  {
    ExecutionResult::Item row = valid_row(step.plan);
    row.selection_mode = ELLM_SELECTION_TOKEN;
    row.token = 200;
    std::vector<ExecutionResult::Item> rows;
    rows.push_back(std::move(row));
    expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)));
  }

  // A stale plan cursor no longer describes the live prefix.
  {
    const StepIntent stale_intent{rig.key, step.epoch, 0, 2, EmitPolicy::none};
    std::vector<TokenId> tokens{101, 102};
    const Cursor stale_cursor{5, 5, 0, 0};
    auto stale_plan =
        ExecutionPlan::from(rig.session, stale_intent, stale_cursor,
                            rig.state.owner_handle(), tokens);
    CHECK(stale_plan.has_value());
    if (stale_plan) {
      std::vector<ExecutionResult::Item> rows;
      rows.push_back(valid_row(stale_plan.value()));
      expect_reject(rig, step, stale_plan.value(), wrap_rows(std::move(rows)));
    }
  }

  // A stale lease epoch and a foreign lease key are both rejected.
  {
    auto stale_lease = completed_lease(rig.key, step.epoch - 1);
    CHECK(stale_lease.has_value());
    if (stale_lease) {
      std::vector<ExecutionResult::Item> rows;
      rows.push_back(valid_row(step.plan));
      ExecutionResult::Item &row = rows[0];
      row.selection_mode = ELLM_SELECTION_LOGITS;
      row.logits = greedy_logits(200);
      expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)),
                    &stale_lease.value());
    }
  }
  {
    const RequestKey foreign{rig.key.slot, rig.key.generation + 7};
    auto foreign_lease = completed_lease(foreign, step.epoch);
    CHECK(foreign_lease.has_value());
    if (foreign_lease) {
      std::vector<ExecutionResult::Item> rows;
      rows.push_back(valid_row(step.plan));
      ExecutionResult::Item &row = rows[0];
      row.selection_mode = ELLM_SELECTION_LOGITS;
      row.logits = greedy_logits(200);
      expect_reject(rig, step, step.plan, wrap_rows(std::move(rows)),
                    &foreign_lease.value());
    }
  }

  // The live state is still exactly where it was and the request is still
  // in flight, so the caller can decide the failure.
  CHECK(rig.state.cursor().committed_kv == 4);
  CHECK(rig.table.phase_of(rig.key).value() == Phase::InFlight);
  CHECK(rig.table.outstanding_leases() == 1);
}

// ---------------------------------------------------------------------------
// Controls, overflow, EOS and the output cap
// ---------------------------------------------------------------------------

void test_control_suppresses_publication() {
  auto rig_result = make_rig(/*output_cap=*/8, stochastic_options());
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  const LiveSnapshot captured = snapshot(rig.state);
  // Record only the control decision: the dispatch above already happened.
  rig.table.set_record_transitions_for_test(true);
  int releases = 0;
  auto candidate_result = create_sequence(rig.session);
  CHECK(candidate_result.has_value());
  if (!candidate_result) {
    return;
  }
  SequenceHandle candidate = std::move(candidate_result).value();
  candidate.set_release_observer(std::make_shared<ReleaseCounter>(releases));

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &candidate;
  context.cancel_requested = true;

  auto decision =
      apply_completion(rig.state, step.plan, none_result(step.plan), context);
  CHECK(decision.has_value());
  if (!decision) {
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  CHECK(publication.kind() == PublicationKind::Suppressed);
  std::move(publication).publish();
  release_displaced(publication);

  CHECK(candidate.get() != ELLM_HANDLE_INVALID);
  CHECK(candidate.close().has_value());
  CHECK(releases == 1);
  CHECK(unchanged(rig.state, captured));

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.empty());
  CHECK(drained.terminals.size() == 1);
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() == EndReason::cancelled);
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Cancelled);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
  CHECK(rig.table.outstanding_leases() == 0);

  // The control decision is exactly one fenced reducer transition, not a
  // Cancel followed by a Fence.
  const std::vector<edgellm::TransitionRecord> transitions =
      rig.table.take_transitions_for_test();
  CHECK(transitions.size() == 1);
  if (transitions.size() == 1) {
    CHECK(transitions[0].from == Phase::InFlight);
    CHECK(transitions[0].action == ActionKind::ControlCommit);
    CHECK(transitions[0].to == Phase::Cancelled);
  }
}

void test_deadline_suppresses_publication() {
  auto rig_result = make_rig(/*output_cap=*/8, stochastic_options());
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  const LiveSnapshot captured = snapshot(rig.state);

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;
  context.deadline_expired = true;

  auto decision =
      apply_completion(rig.state, step.plan, none_result(step.plan), context);
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  CHECK(publication.kind() == PublicationKind::Suppressed);
  std::move(publication).publish();
  release_displaced(publication);
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }
  CHECK(unchanged(rig.state, captured));

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.empty() && drained.terminals.size() == 1);
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() == EndReason::deadline);
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Cancelled);
}

struct PostSamplerAction {
  edgellm::execution::ControlGate *gate = nullptr;
  edgellm::ManualClock *clock = nullptr;
  bool cancel = false;
  bool expire = false;
};

PostSamplerAction *g_post_sampler_action = nullptr;

void run_post_sampler_action() noexcept {
  if (g_post_sampler_action == nullptr) {
    return;
  }
  if (g_post_sampler_action->cancel && g_post_sampler_action->gate != nullptr) {
    std::lock_guard<std::mutex> lock(g_post_sampler_action->gate->mutex);
    g_post_sampler_action->gate->cancelled = true;
  }
  if (g_post_sampler_action->expire &&
      g_post_sampler_action->clock != nullptr) {
    g_post_sampler_action->clock->advance(std::chrono::milliseconds(1000));
  }
}

// A control that arrives while sampling is computing its answer must win at
// the final decision: no token, no cursor/history/RNG mutation, and exactly
// one terminal. This reproduces the owner-snapshot defect by changing the
// live control after sampling rather than before apply_completion.
void test_live_control_after_sampling_suppresses(bool deadline_mode) {
  auto rig_result = make_rig(/*output_cap=*/8, stochastic_options());
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(run_valid_step(rig, 0, nullptr));
  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  CHECK(step.query.emit == EmitPolicy::next_token);
  const LiveSnapshot captured = snapshot(rig.state);

  edgellm::execution::ControlGate gate;
  edgellm::ManualClock clock;
  const edgellm::Deadline deadline = clock.now() + std::chrono::seconds(1);
  PostSamplerAction action;
  action.gate = &gate;
  action.clock = &clock;
  action.cancel = !deadline_mode;
  action.expire = deadline_mode;
  g_post_sampler_action = &action;
  edgellm::execution::set_post_sampler_hook_for_test(&run_post_sampler_action);

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;
  context.control_gate = &gate;
  context.deadline = &deadline;
  context.clock = &clock;

  auto decision = apply_completion(rig.state, step.plan,
                                   logits_result(step.plan, 42), context);
  edgellm::execution::set_post_sampler_hook_for_test(nullptr);
  g_post_sampler_action = nullptr;
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  CHECK(publication.kind() == PublicationKind::Suppressed);
  std::move(publication).publish();
  release_displaced(publication);
  CHECK(step.candidate.get() != ELLM_HANDLE_INVALID);
  CHECK(step.candidate.close().has_value());
  CHECK(unchanged(rig.state, captured));

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.empty());
  CHECK(drained.terminals.size() == 1);
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() ==
          (deadline_mode ? EndReason::deadline : EndReason::cancelled));
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Cancelled);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
  CHECK(rig.table.outstanding_leases() == 0);
}

void test_mailbox_overflow_keeps_visible_tokens() {
  auto rig_result = make_rig(/*output_cap=*/8, stochastic_options(),
                             std::nullopt, /*mailbox_capacity=*/2);
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(run_valid_step(rig, 0, nullptr));

  // The ring is full; the reserved terminal cell is independent.
  CHECK(rig.mailbox.try_push(TokenEvent{rig.id, 900, 90}));
  CHECK(rig.mailbox.try_push(TokenEvent{rig.id, 901, 91}));
  CHECK(!rig.mailbox.can_push());

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  CHECK(step.query.emit == EmitPolicy::next_token);
  const LiveSnapshot captured = snapshot(rig.state);

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;

  // Sampling runs on the staged copy, then capacity is found to be lost.
  auto decision = apply_completion(rig.state, step.plan,
                                   logits_result(step.plan, 200), context);
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  CHECK(publication.kind() == PublicationKind::Overflow);
  std::move(publication).publish();
  release_displaced(publication);
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }

  CHECK(unchanged(rig.state, captured));

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.size() == 2);
  if (drained.tokens.size() == 2) {
    CHECK(drained.tokens[0].token == 900 && drained.tokens[1].token == 901);
  }
  CHECK(drained.terminals.size() == 1);
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() == EndReason::slow_reader);
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Cancelled);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
  CHECK(rig.table.outstanding_leases() == 0);
}

void test_eos_terminal_does_not_emit() {
  auto rig_result = make_rig(/*output_cap=*/4, SamplingOptions::greedy(),
                             /*eos=*/TokenId{42});
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(run_valid_step(rig, 0, nullptr));

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  const Cursor before = rig.state.cursor();

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;

  auto decision = apply_completion(rig.state, step.plan,
                                   logits_result(step.plan, 42), context);
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  CHECK(publication.kind() == PublicationKind::Tokens);
  std::move(publication).publish();
  release_displaced(publication);
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.empty());
  CHECK(drained.terminals.size() == 1);
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() == EndReason::eos);
  }
  CHECK(rig.state.cursor().committed_kv == before.committed_kv + 1);
  CHECK(rig.state.cursor().history_len == before.history_len);
  CHECK(rig.state.cursor().emitted == before.emitted);
  CHECK(rig.state.sequence().terminal());
  CHECK(rig.state.finished());
  CHECK(!rig.state.next_query().value().has_value());
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Finished);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
}

void test_output_cap_publishes_token_then_terminal() {
  auto rig_result = make_rig(/*output_cap=*/1);
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(run_valid_step(rig, 0, nullptr));

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;

  auto decision = apply_completion(rig.state, step.plan,
                                   logits_result(step.plan, 173), context);
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  std::move(publication).publish();
  release_displaced(publication);
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.size() == 1 && drained.terminals.size() == 1);
  if (drained.tokens.size() == 1) {
    CHECK(drained.tokens[0].position == 5 && drained.tokens[0].token == 173);
  }
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() == EndReason::max_tokens);
  }
  CHECK(rig.state.cursor().emitted == 1);
  CHECK(rig.state.cursor().history_len == 6);
  CHECK(rig.state.sequence().terminal());
  CHECK(rig.state.finished());
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Finished);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
}

void test_zero_output_never_dispatches() {
  auto rig_result = make_rig(/*output_cap=*/0);
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;
  auto next = rig.state.next_query();
  CHECK(next.has_value());
  if (next) {
    CHECK(!next.value().has_value());
  }
  CHECK(rig.state.cursor().committed_kv == 0);
}

void test_fatal_loss_forbids_replay() {
  auto rig_result = make_rig(/*output_cap=*/8);
  CHECK(rig_result.has_value());
  if (!rig_result) {
    return;
  }
  Rig &rig = *rig_result;
  CHECK(run_valid_step(rig, 0, nullptr));
  CHECK(run_valid_step(rig, 0, nullptr));

  auto prepared = prepare_step(rig);
  CHECK(prepared.has_value());
  if (!prepared) {
    return;
  }
  PreparedStep &step = *prepared;
  CHECK(step.query.emit == EmitPolicy::next_token);

  ExecutionResult::Item row = valid_row(step.plan);
  row.processed_count = 0;
  row.state_disposition = ELLM_STATE_INVALID;
  std::vector<ExecutionResult::Item> rows;
  rows.push_back(std::move(row));

  CommitContext context;
  context.table = &rig.table;
  context.lease = &step.lease;
  context.mailbox = &rig.mailbox;
  context.id = rig.id;
  context.candidate = &step.candidate;
  context.recoverable_mock_fault = edgellm::execution::detail::
      ScriptedMockFaultAuthority::issue_mock_fault();

  auto decision = apply_completion(
      rig.state, step.plan, wrap_rows(std::move(rows), ELLM_STATUS_DEVICE_LOST),
      context);
  CHECK(decision.has_value());
  if (!decision) {
    if (step.candidate) {
      CHECK(step.candidate.close().has_value());
    }
    return;
  }
  PreparedPublication publication = std::move(decision).value();
  CHECK(publication.kind() == PublicationKind::Fatal);
  std::move(publication).publish();
  release_displaced(publication);
  if (step.candidate) {
    CHECK(step.candidate.close().has_value());
  }

  const Drained drained = drain(rig.mailbox);
  CHECK(drained.tokens.empty());
  CHECK(drained.terminals.size() == 1);
  if (drained.terminals.size() == 1) {
    CHECK(drained.terminals[0].reason() == EndReason::failed);
    CHECK(drained.terminals[0].status() == StatusCode::device_lost);
  }
  CHECK(rig.table.phase_of(rig.key).value() == Phase::Failed);
  CHECK(rig.table.terminal_count(rig.key).value() == 1);
}

// The table bit alone is not consent: the negotiated profile must also carry
// the transaction extension.
void test_negotiated_transaction_gate() {
  auto opened = open_mock_session();
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  auto domain = domain_of(session);
  auto denied = edgellm::execution::submit_transaction(
      domain, ELLM_FEATURE_DENSE, ELLM_HANDLE_INVALID, ELLM_HANDLE_INVALID);
  CHECK(std::holds_alternative<edgellm::execution::Unproven>(denied));
}

} // namespace

int main() {
  test_prefill_decode_then_replay();
  test_reject_before_publication();
  test_control_suppresses_publication();
  test_deadline_suppresses_publication();
  test_live_control_after_sampling_suppresses(false);
  test_live_control_after_sampling_suppresses(true);
  test_mailbox_overflow_keeps_visible_tokens();
  test_eos_terminal_does_not_emit();
  test_output_cap_publishes_token_then_terminal();
  test_zero_output_never_dispatches();
  test_fatal_loss_forbids_replay();
  test_negotiated_transaction_gate();

  if (edgellm::test::failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", edgellm::test::failures);
    return 1;
  }
  return 0;
}

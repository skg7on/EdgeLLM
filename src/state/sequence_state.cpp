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

#include "state/sequence_state.hpp"

#include <algorithm>
#include <string>
#include <utility>

#include <atomic>

#include "runtime/event_loop.hpp"

namespace edgellm::execution {
namespace {

std::atomic<PostSamplerHook> g_post_sampler_hook{nullptr};

} // namespace
namespace {

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

[[nodiscard]] Error invariant(std::string context) {
  return Error(StatusCode::internal_invariant, std::move(context));
}

[[nodiscard]] Error unsupported(std::string context) {
  return Error(StatusCode::unsupported_capability, std::move(context));
}

[[nodiscard]] bool known_disposition(std::uint32_t disposition) noexcept {
  return disposition == ELLM_STATE_PRESERVED ||
         disposition == ELLM_STATE_REPLACED ||
         disposition == ELLM_STATE_INVALID;
}

[[nodiscard]] TerminalEvent terminal_for(RequestId id,
                                         EndReason reason) noexcept {
  switch (reason) {
  case EndReason::eos:
    return TerminalEvent::eos(id);
  case EndReason::stop:
    return TerminalEvent::stop(id);
  case EndReason::cancelled:
    return TerminalEvent::cancelled(id);
  case EndReason::deadline:
    return TerminalEvent::deadline(id);
  case EndReason::slow_reader:
    return TerminalEvent::slow_reader(id);
  case EndReason::shutdown:
    return TerminalEvent::shutdown(id);
  case EndReason::failed:
    return TerminalEvent::failed(id, StatusCode::internal_invariant);
  case EndReason::max_tokens:
    return TerminalEvent::max_tokens(id);
  }
  return TerminalEvent::failed(id, StatusCode::internal_invariant);
}

[[nodiscard]] TerminalEvent failed_for(RequestId id,
                                       ellm_status status) noexcept {
  const StatusCode code = to_status_code(status);
  return TerminalEvent::failed(
      id, code == StatusCode::ok ? StatusCode::internal_invariant : code);
}

[[nodiscard]] TerminalEvent control_for(RequestId id,
                                        ActionKind kind) noexcept {
  switch (kind) {
  case ActionKind::Deadline:
    return TerminalEvent::deadline(id);
  case ActionKind::Shutdown:
    return TerminalEvent::shutdown(id);
  default:
    return TerminalEvent::cancelled(id);
  }
}

} // namespace

SequenceState::SequenceState(Sequence sequence, SequenceSpec spec) noexcept
    : sequence_(std::move(sequence)), id_(spec.id),
      owner_(std::move(spec.owner)), sampling_(spec.sampling), rng_(spec.seed),
      eos_(spec.eos), eos_policy_(spec.eos_policy),
      output_cap_(spec.output_cap), query_limit_(spec.query_limit),
      negotiated_features_(spec.negotiated_features),
      vocab_size_(spec.vocab_size) {}

Result<SequenceState> SequenceState::from(Sequence sequence,
                                          SequenceSpec spec) {
  if (spec.id == 0) {
    return fail<SequenceState>(invalid("sequence state: zero id"));
  }
  if (spec.query_limit == 0) {
    return fail<SequenceState>(invalid("sequence state: zero query limit"));
  }
  if (spec.vocab_size == 0) {
    return fail<SequenceState>(invalid("sequence state: zero vocabulary"));
  }
  if (!spec.owner && !spec.scripted) {
    return fail<SequenceState>(invalid("sequence state: no owner"));
  }
  if (spec.eos && (*spec.eos < 0 ||
                   static_cast<std::uint32_t>(*spec.eos) >= spec.vocab_size)) {
    return fail<SequenceState>(invalid("sequence state: eos out of range"));
  }
  const Cursor &cursor = sequence.cursor();
  if (cursor.committed_kv != 0 || cursor.emitted != 0 ||
      cursor.history_len != cursor.prompt_len) {
    return fail<SequenceState>(invalid("sequence state: not a fresh sequence"));
  }
  if (auto reserved = sequence.reserve_generated(spec.output_cap); !reserved) {
    return fail<SequenceState>(reserved.error());
  }
  return ok(SequenceState(std::move(sequence), std::move(spec)));
}

ellm_handle SequenceState::owner_handle() const noexcept {
  return owner_ ? owner_->get() : ELLM_HANDLE_INVALID;
}

Result<std::optional<StepQuery>> SequenceState::next_query() const {
  if (finished_ || sequence_.terminal() || output_cap_ == 0) {
    return ok(std::optional<StepQuery>{});
  }
  if (replay_pending_) {
    // The worker must rebuild the invalidated source first. A polling owner
    // sees "no work" here, never an error.
    return ok(std::optional<StepQuery>{});
  }
  if (!owner_) {
    return fail<std::optional<StepQuery>>(
        invariant("sequence state: no live source"));
  }
  const Cursor &cursor = sequence_.cursor();
  if (cursor.committed_kv >= cursor.history_len ||
      cursor.emitted >= output_cap_) {
    return ok(std::optional<StepQuery>{});
  }
  const std::uint32_t remaining = cursor.history_len - cursor.committed_kv;
  const std::uint32_t count = std::min(remaining, query_limit_);
  StepQuery query;
  query.prior_kv = cursor.committed_kv;
  query.query_count = count;
  query.emit = cursor.committed_kv + count == cursor.history_len
                   ? EmitPolicy::next_token
                   : EmitPolicy::none;
  if (auto copied =
          sequence_.copy_history(cursor.committed_kv, count, query.tokens);
      !copied) {
    return fail<std::optional<StepQuery>>(copied.error());
  }
  return ok(std::optional<StepQuery>{std::move(query)});
}

void PreparedPublication::publish() && noexcept {
  if (owner_ == nullptr) {
    return;
  }
  // History appends before the cursor commit so the retained slice always
  // matches the emitted count; both operate on preallocated storage.
  if (history_token_) {
    owner_->sequence_.append_generated(*history_token_);
  }
  // A prepared invalidation never coexists with a cursor commit; it rewinds
  // only after the reducer accepted the retry/fatal transition.
  if (invalidation_) {
    std::move(*invalidation_).publish();
  }
  if (cursor_commit_) {
    std::move(*cursor_commit_).publish();
  }
  if (terminal_commit_) {
    std::move(*terminal_commit_).publish();
  }
  if (install_rng_) {
    owner_->rng_ = rng_;
  }
  if (retire_owner_) {
    displaced_ = std::move(owner_->owner_);
    owner_->owner_.reset();
  }
  if (candidate_) {
    if (owner_->owner_) {
      displaced_ = std::move(owner_->owner_);
    }
    owner_->owner_ = std::move(candidate_);
  }
  if (replay_used_) {
    owner_->replay_used_ = true;
  }
  if (replay_pending_) {
    owner_->replay_pending_ = true;
  }
  if (mark_finished_) {
    owner_->finished_ = true;
  }
  if (mailbox_ != nullptr) {
    if (token_event_) {
      (void)mailbox_->try_push(*token_event_);
    }
    // The token is visible before the terminal, and the terminal cell is
    // independent of the token ring, so overflow never loses it.
    if (terminal_event_) {
      (void)mailbox_->finish(*terminal_event_);
    }
  }
  if (control_lock_.owns_lock()) {
    control_lock_.unlock();
  }
}

void set_post_sampler_hook_for_test(PostSamplerHook hook) noexcept {
  g_post_sampler_hook.store(hook, std::memory_order_release);
}

Result<PreparedPublication>
SequenceState::apply_completion(ExecutionPlan &plan, ExecutionResult result,
                                CommitContext &context) {
  if (context.table == nullptr || context.lease == nullptr ||
      context.mailbox == nullptr) {
    return fail<PreparedPublication>(
        invalid("commit: incomplete owner commit context"));
  }
  const StepIntent &intent = plan.intent();
  // Provenance travels with every event this decision creates, so a consumer
  // that pops it names the step that produced it even if a later step publishes
  // on the same request.
  const EventProvenance provenance{intent.epoch, intent.prior_kv,
                                   intent.prior_kv + intent.query_count};
  const CommandLease &lease = *context.lease;

  // 1. The trusted command identity: the fenced lease, the live table entry and
  //    the plan must all name the same key, epoch and request.
  if (lease.phase() != Phase::Completed || lease.resolved() ||
      lease.serial() == 0 || !lease.event() || lease.key() != intent.key ||
      lease.epoch() != intent.epoch) {
    return fail<PreparedPublication>(
        invariant("commit: lease does not prove this command"));
  }
  auto table_phase = context.table->phase_of(intent.key);
  if (!table_phase) {
    return fail<PreparedPublication>(table_phase.error());
  }
  auto table_epoch = context.table->epoch_of(intent.key);
  if (!table_epoch) {
    return fail<PreparedPublication>(table_epoch.error());
  }
  auto table_id = context.table->id_of(intent.key);
  if (!table_id) {
    return fail<PreparedPublication>(table_id.error());
  }
  if (table_epoch.value() != intent.epoch || context.id != id_ ||
      table_id.value() != id_) {
    return fail<PreparedPublication>(
        invariant("commit: request identity changed"));
  }

  // 2. The frozen batch must still describe this owner and this exact prefix.
  const auto batch_items = plan.batch().items();
  if (batch_items.size() != 1) {
    return fail<PreparedPublication>(
        invariant("commit: dense transaction must have one item"));
  }
  const ellm_batch_item &batch_item = batch_items[0];
  if (batch_item.sequence_state != owner_handle()) {
    return fail<PreparedPublication>(
        invariant("commit: plan source is not the live owner"));
  }
  if (batch_item.request.slot != intent.key.slot ||
      batch_item.request.generation != intent.key.generation ||
      batch_item.epoch != intent.epoch ||
      batch_item.prior_kv != intent.prior_kv ||
      batch_item.query_count != intent.query_count ||
      batch_item.emit_policy != to_abi_emit(intent.emit)) {
    return fail<PreparedPublication>(
        invariant("commit: plan item does not match the intent"));
  }
  const Cursor &live = sequence_.cursor();
  const Cursor &planned = plan.cursor();
  if (planned.prompt_len != live.prompt_len ||
      planned.history_len != live.history_len ||
      planned.committed_kv != live.committed_kv ||
      planned.emitted != live.emitted) {
    return fail<PreparedPublication>(
        invariant("commit: plan cursor no longer matches the live prefix"));
  }
  if (intent.prior_kv != live.committed_kv || intent.query_count == 0 ||
      intent.query_count > live.history_len - live.committed_kv) {
    return fail<PreparedPublication>(
        invariant("commit: query does not describe known history"));
  }
  if (!context.scripted &&
      (context.candidate == nullptr || !*context.candidate)) {
    return fail<PreparedPublication>(invalid("commit: no private destination"));
  }

  // 3. Controls, phase and capacity are rechecked at the publication decision.
  //    The caller holds the owner lock; no backend call happens here.
  const auto prepare_suppressed = [&](Effects effects,
                                      std::optional<TerminalEvent> terminal) {
    PreparedPublication publication;
    publication.owner_ = this;
    publication.mailbox_ = context.mailbox;
    publication.kind_ = PublicationKind::Suppressed;
    publication.effects_ = effects;
    if (terminal) {
      // The suppression decision belongs to this step: it ran to a fence and a
      // control won before publication. It still names the producing step.
      terminal->set_provenance(provenance);
    }
    publication.terminal_event_ = std::move(terminal);
    publication.mark_finished_ = true;
    return publication;
  };

  if (table_phase.value() == edgellm::Phase::Draining) {
    // A control already won and published its terminal. Resolve the command
    // without producing a second outcome.
    auto fenced =
        context.table->apply(intent.key, Action{ActionKind::Fence, intent.epoch,
                                                EndReason::max_tokens});
    if (!fenced) {
      return fail<PreparedPublication>(fenced.error());
    }
    return ok(prepare_suppressed(fenced.value(), std::nullopt));
  }
  if (is_terminal(table_phase.value())) {
    // Already resolved by a control or a prior command; suppress and resolve.
    auto fenced =
        context.table->apply(intent.key, Action{ActionKind::Fence, intent.epoch,
                                                EndReason::max_tokens});
    if (!fenced) {
      return fail<PreparedPublication>(fenced.error());
    }
    return ok(prepare_suppressed(fenced.value(), std::nullopt));
  }
  if (table_phase.value() != edgellm::Phase::InFlight) {
    return fail<PreparedPublication>(
        invariant("commit: request is not in flight"));
  }

  ActionKind control = ActionKind::Cancel;
  EndReason control_reason = EndReason::max_tokens;
  bool control_won = false;
  if (context.shutdown) {
    control = ActionKind::Shutdown;
    control_reason = EndReason::shutdown;
    control_won = true;
  } else if (context.cancel_requested) {
    control = ActionKind::Cancel;
    control_reason = EndReason::cancelled;
    control_won = true;
  } else if (context.deadline_expired) {
    control = ActionKind::Deadline;
    control_reason = EndReason::deadline;
    control_won = true;
  }
  if (control_won) {
    // One fenced transition publishes the terminal and releases the lease; the
    // owner emits the matching terminal after this final fallible step.
    auto controlled =
        context.table->apply(intent.key, Action{ActionKind::ControlCommit,
                                                intent.epoch, control_reason});
    if (!controlled) {
      return fail<PreparedPublication>(controlled.error());
    }
    return ok(
        prepare_suppressed(controlled.value(), control_for(id_, control)));
  }

  // 4. The fenced result must be one complete row for the frozen batch.
  const auto rows = result.items();
  if (rows.size() != batch_items.size()) {
    return fail<PreparedPublication>(
        invariant("commit: result row count is not the batch size"));
  }
  const ExecutionResult::Item &row = rows[0];
  if (row.request.slot != batch_item.request.slot ||
      row.request.generation != batch_item.request.generation ||
      row.epoch != batch_item.epoch) {
    return fail<PreparedPublication>(
        invariant("commit: result row does not match the batch item"));
  }
  if (!known_disposition(row.state_disposition)) {
    return fail<PreparedPublication>(
        invariant("commit: unknown state disposition"));
  }
  const bool succeeded = result.operation_status() == ELLM_STATUS_OK;
  if (row.processed_count > batch_item.query_count) {
    return fail<PreparedPublication>(
        invariant("commit: processed count exceeds the query"));
  }
  if (succeeded) {
    if (row.processed_count != batch_item.query_count) {
      return fail<PreparedPublication>(
          invariant("commit: incomplete history on success"));
    }
    if (row.state_disposition != ELLM_STATE_REPLACED) {
      return fail<PreparedPublication>(
          invariant("commit: source was not completely replaced"));
    }
  }

  // 5. A failed operation either leaves the source private and intact or
  //    proves it invalid/partially written.
  if (!succeeded) {
    const bool partial = row.state_disposition == ELLM_STATE_REPLACED &&
                         row.processed_count != batch_item.query_count;
    const bool invalid_source =
        row.state_disposition == ELLM_STATE_INVALID || partial;
    if (!invalid_source) {
      // Proven private-only failure: the original prefix is untouched.
      return fail<PreparedPublication>(
          Error(to_status_code(result.operation_status()),
                "commit: private step failure"));
    }
    return prepare_invalidation(intent, context, row.state_disposition,
                                result.operation_status());
  }

  // 6. A successful result must publish exactly the emission the plan asked
  //    for, and a device token is accepted only under negotiated sampling.
  const bool emits = intent.emit == EmitPolicy::next_token;
  if (!emits) {
    if (row.selection_mode != ELLM_SELECTION_NONE) {
      return fail<PreparedPublication>(
          invariant("commit: selection on a no-emission step"));
    }
  } else {
    if (row.selection_mode == ELLM_SELECTION_NONE) {
      return fail<PreparedPublication>(
          invariant("commit: missing output on an emitting step"));
    }
    if (row.selection_mode == ELLM_SELECTION_TOKEN) {
      if ((negotiated_features_ & ELLM_FEATURE_DEVICE_SAMPLING) == 0) {
        return fail<PreparedPublication>(
            unsupported("commit: token selection without negotiated sampling"));
      }
      if (row.token < 0 ||
          static_cast<std::uint32_t>(row.token) >= vocab_size_) {
        return fail<PreparedPublication>(
            invariant("commit: selected token is outside the vocabulary"));
      }
    } else if (row.selection_mode == ELLM_SELECTION_LOGITS) {
      if (row.logits.size() != vocab_size_) {
        return fail<PreparedPublication>(
            invariant("commit: logits width is not the model vocabulary"));
      }
    } else {
      return fail<PreparedPublication>(
          invariant("commit: unknown selection mode"));
    }
  }

  // 7. Sample on a copy so an aborted publication leaves the published RNG
  //    untouched. EOS produces a terminal without emitting its own ID.
  TokenId token = -1;
  RequestRng staged = rng_;
  bool eos_hit = false;
  if (emits) {
    if (row.selection_mode == ELLM_SELECTION_LOGITS) {
      auto sampled = sample(row.logits, sampling_, staged);
      if (!sampled) {
        return fail<PreparedPublication>(sampled.error());
      }
      token = sampled.value();
    } else {
      token = row.token;
    }
    eos_hit = eos_ && token == *eos_;
  }
  // The tiny recipe keeps the M1 policy: an EOS sample is terminal and never
  // emitted. Verified Qwen bindings retain the sampled ID.
  const bool retain_eos =
      eos_hit && eos_policy_ == EosPolicy::emit_id_then_terminate;
  const bool emitted = emits && (!eos_hit || retain_eos);

  // 8. The output cap publishes the last ordinary token and then a separate
  //    terminal; a `CompletedStep` never combines terminal with emission.
  bool terminal = eos_hit;
  EndReason reason = EndReason::eos;
  if (emitted) {
    const std::uint64_t next_emitted =
        static_cast<std::uint64_t>(live.emitted) + 1;
    if (eos_hit) {
      terminal = true;
      reason = EndReason::eos;
    } else if (next_emitted >= output_cap_) {
      terminal = true;
      reason = EndReason::max_tokens;
    }
  }

  if (context.forced_terminal) {
    terminal = true;
    reason = *context.forced_terminal;
  }

  // A stream stop handoff defers a terminal that accompanies an emitted
  // token until the reader acknowledges the token with its stop decision.
  // The token commits and publishes normally; the request stays non-terminal.
  const bool deferred = context.defer_token_terminal && emitted && terminal;
  const bool live_terminal = terminal && !deferred;

  std::optional<Sequence::PreparedCommit> cursor_commit;
  const bool commit_terminal = live_terminal && !emitted;
  auto prepared = sequence_.prepare_commit(
      CompletedStep{intent.query_count, emitted, commit_terminal});
  if (!prepared) {
    return fail<PreparedPublication>(prepared.error());
  }
  cursor_commit = std::move(prepared).value();

  std::optional<Sequence::PreparedTerminal> terminal_commit;
  if (emitted && live_terminal) {
    auto prepared_terminal = sequence_.prepare_terminal();
    if (!prepared_terminal) {
      return fail<PreparedPublication>(prepared_terminal.error());
    }
    terminal_commit = std::move(prepared_terminal).value();
  }
  if (emitted && live.emitted >= sequence_.generated_capacity()) {
    return fail<PreparedPublication>(
        invariant("commit: generated storage was not reserved"));
  }

  if (const PostSamplerHook hook =
          g_post_sampler_hook.load(std::memory_order_acquire);
      hook != nullptr) {
    hook();
  }

  // 8b. Final live control decision. Sampling ran on a copy and nothing live
  //     has changed yet; recheck the live controls under the shared control
  //     gate lock and keep that lock through publication. A control recorded
  //     before this point suppresses the candidate, RNG and all output.
  std::unique_lock<std::mutex> live_control_lock;
  if (context.control_gate != nullptr) {
    live_control_lock =
        std::unique_lock<std::mutex>(context.control_gate->mutex);
  }
  const bool live_shutdown =
      context.shutdown ||
      (context.control_gate != nullptr && context.control_gate->shutdown) ||
      (context.shutdown_flag != nullptr &&
       context.shutdown_flag->load(std::memory_order_acquire));
  const bool live_cancel =
      context.cancel_requested ||
      (context.control_gate != nullptr && context.control_gate->cancelled);
  const bool live_deadline =
      context.deadline_expired ||
      (context.deadline != nullptr && context.clock != nullptr &&
       *context.deadline <= context.clock->now());
  ActionKind live_action = ActionKind::Cancel;
  EndReason live_reason = EndReason::max_tokens;
  bool live_control_won = false;
  if (live_shutdown) {
    live_action = ActionKind::Shutdown;
    live_reason = EndReason::shutdown;
    live_control_won = true;
  } else if (live_cancel) {
    live_action = ActionKind::Cancel;
    live_reason = EndReason::cancelled;
    live_control_won = true;
  } else if (live_deadline) {
    live_action = ActionKind::Deadline;
    live_reason = EndReason::deadline;
    live_control_won = true;
  }
  if (live_control_won) {
    auto controlled =
        context.table->apply(intent.key, Action{ActionKind::ControlCommit,
                                                intent.epoch, live_reason});
    if (!controlled) {
      return fail<PreparedPublication>(controlled.error());
    }
    PreparedPublication publication =
        prepare_suppressed(controlled.value(), control_for(id_, live_action));
    publication.control_lock_ = std::move(live_control_lock);
    return ok(std::move(publication));
  }

  // 9. Capacity is the last check before the one fallible reducer call. The
  //    reserved terminal cell always accepts the overflow outcome and the
  //    tokens already visible to the reader are preserved.
  if (emitted && !context.mailbox->can_push()) {
    auto overflow = context.table->apply(
        intent.key,
        Action{ActionKind::Overflow, intent.epoch, EndReason::slow_reader});
    if (!overflow) {
      return fail<PreparedPublication>(overflow.error());
    }
    PreparedPublication publication;
    publication.owner_ = this;
    publication.mailbox_ = context.mailbox;
    publication.kind_ = PublicationKind::Overflow;
    publication.effects_ = overflow.value();
    TerminalEvent terminal = TerminalEvent::slow_reader(id_);
    terminal.set_provenance(provenance);
    publication.terminal_event_ = terminal;
    publication.mark_finished_ = true;
    publication.control_lock_ = std::move(live_control_lock);
    return ok(std::move(publication));
  }

  // 10. The reducer transition is the last fallible step. After it accepts,
  //     only noexcept swaps, the prepared cursor, preallocated history/RNG and
  //     mailbox writes remain.
  const ActionKind action =
      live_terminal ? ActionKind::LastStep : ActionKind::Progress;
  auto effects =
      context.table->apply(intent.key, Action{action, intent.epoch, reason});
  if (!effects) {
    return fail<PreparedPublication>(effects.error());
  }

  PreparedPublication publication;
  publication.owner_ = this;
  publication.mailbox_ = context.mailbox;
  publication.kind_ = PublicationKind::Tokens;
  publication.effects_ = effects.value();
  publication.cursor_commit_ = std::move(cursor_commit);
  publication.terminal_commit_ = std::move(terminal_commit);
  publication.install_rng_ = emits;
  publication.rng_ = staged;
  if (context.candidate != nullptr) {
    publication.candidate_ = std::move(*context.candidate);
  }
  if (emitted) {
    publication.history_token_ = token;
    publication.token_event_ =
        TokenEvent{id_, token, live.history_len, provenance};
  }
  if (live_terminal) {
    TerminalEvent event = terminal_for(id_, reason);
    event.set_provenance(provenance);
    publication.terminal_event_ = event;
  } else if (deferred) {
    publication.deferred_reason_ = reason;
  }
  publication.mark_finished_ = live_terminal;
  publication.control_lock_ = std::move(live_control_lock);
  return ok(std::move(publication));
}

Result<PreparedPublication> SequenceState::prepare_invalidation(
    const StepIntent &intent, CommitContext &context, std::uint32_t disposition,
    ellm_status status) {
  const bool recoverable = context.recoverable_mock_fault.has_value() &&
                           status == ELLM_STATUS_IO_ERROR &&
                           disposition == ELLM_STATE_INVALID && !replay_used_ &&
                           !finished_ && !sequence_.terminal();

  // Capture the rewind without changing the live cursor. The reducer call
  // below is then the only remaining fallible operation; a rejected
  // transition cannot leave the prefix rewound.
  std::optional<Sequence::PreparedInvalidation> invalidation;
  if (!sequence_.terminal()) {
    auto prepared = sequence_.prepare_invalidate_kv(0);
    if (!prepared) {
      return fail<PreparedPublication>(prepared.error());
    }
    invalidation = std::move(prepared).value();
  }

  if (recoverable) {
    // Exactly one lease is released by the fenced Retry; the history, emitted
    // count and published RNG survive so replay never re-emits an ID.
    auto retried =
        context.table->apply(intent.key, Action{ActionKind::Retry, intent.epoch,
                                                EndReason::max_tokens});
    if (!retried) {
      return fail<PreparedPublication>(retried.error());
    }
    PreparedPublication publication;
    publication.owner_ = this;
    publication.mailbox_ = context.mailbox;
    publication.kind_ = PublicationKind::Retry;
    publication.effects_ = retried.value();
    publication.invalidation_ = std::move(invalidation);
    publication.retire_owner_ = true;
    publication.replay_used_ = true;
    publication.replay_pending_ = true;
    return ok(std::move(publication));
  }

  // A repeated, fatal or non-recoverable invalidation retires the source and
  // publishes exactly one failure terminal.
  auto failed = context.table->apply(
      intent.key, Action{ActionKind::Error, intent.epoch, EndReason::failed});
  if (!failed) {
    return fail<PreparedPublication>(failed.error());
  }
  PreparedPublication publication;
  publication.owner_ = this;
  publication.mailbox_ = context.mailbox;
  publication.kind_ = PublicationKind::Fatal;
  publication.effects_ = failed.value();
  publication.invalidation_ = std::move(invalidation);
  publication.retire_owner_ = true;
  TerminalEvent failure = failed_for(id_, status);
  failure.set_provenance(EventProvenance{intent.epoch, intent.prior_kv,
                                         intent.prior_kv + intent.query_count});
  publication.terminal_event_ = failure;
  publication.mark_finished_ = true;
  return ok(std::move(publication));
}

Result<void> SequenceState::begin_replay(SequenceHandle fresh,
                                         RequestTable &table, RequestKey key) {
  if (!replay_pending_) {
    return fail<void>(invalid("sequence state: no replay is pending"));
  }
  if (finished_ || sequence_.terminal()) {
    return fail<void>(
        invalid("sequence state: terminal request cannot replay"));
  }
  if (!fresh) {
    return fail<void>(invalid("sequence state: no fresh source"));
  }
  auto phase = table.phase_of(key);
  if (!phase) {
    return fail<void>(phase.error());
  }
  if (phase.value() == edgellm::Phase::Preempted) {
    auto replayed =
        table.apply(key, Action{ActionKind::Replay, 0, EndReason::max_tokens});
    if (!replayed) {
      return fail<void>(replayed.error());
    }
  } else if (phase.value() != edgellm::Phase::Queued) {
    return fail<void>(invalid("sequence state: replay phase is not ready"));
  }
  auto admitted =
      table.apply(key, Action{ActionKind::Admit, 0, EndReason::max_tokens});
  if (!admitted) {
    return fail<void>(admitted.error());
  }
  owner_ = std::move(fresh);
  replay_pending_ = false;
  return ok();
}

Result<SequenceHandle> SequenceState::preempt(RequestTable &table,
                                              RequestKey key) {
  if (finished_ || replay_pending_ || sequence_.terminal()) {
    return fail<SequenceHandle>(
        invalid("sequence state: request cannot be preempted"));
  }
  if (!owner_ || !*owner_) {
    return fail<SequenceHandle>(
        invalid("sequence state: no live source to preempt"));
  }
  if (sequence_.cursor().history_len == 0) {
    return fail<SequenceHandle>(
        invalid("sequence state: no retained history to preempt"));
  }
  auto phase = table.phase_of(key);
  if (!phase) {
    return fail<SequenceHandle>(phase.error());
  }
  if (phase.value() != edgellm::Phase::Runnable) {
    return fail<SequenceHandle>(invalid(
        "sequence state: preemption requires a fenced Runnable session"));
  }
  // Validate the KV rewind before the reducer transition; the rewind itself
  // preserves emitted/history_len so replay never repeats an output token.
  auto invalidated = sequence_.prepare_invalidate_kv(0);
  if (!invalidated) {
    return fail<SequenceHandle>(invalidated.error());
  }
  auto applied =
      table.apply(key, Action{ActionKind::Preempt, 0, EndReason::max_tokens});
  if (!applied) {
    return fail<SequenceHandle>(applied.error());
  }
  std::move(invalidated).value().publish();
  replay_pending_ = true;
  SequenceHandle detached = std::move(*owner_);
  owner_.reset();
  return ok(std::move(detached));
}

Result<PreparedPublication> apply_completion(SequenceState &owner,
                                             ExecutionPlan &plan,
                                             ExecutionResult result,
                                             CommitContext &context) {
  return owner.apply_completion(plan, std::move(result), context);
}

} // namespace edgellm::execution

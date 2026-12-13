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

#include <edgellm/engine.hpp>

#include <limits>
#include <thread>

#include "model/checked_arith.hpp"
#include "runtime/engine_internal.hpp"
#include "state/sequence_cursor.hpp"

namespace edgellm {

TerminalEvent::TerminalEvent(RequestId id, EndReason reason,
                             StatusCode status) noexcept
    : id_(id), reason_(reason), status_(status) {}

TerminalEvent TerminalEvent::max_tokens(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::max_tokens, StatusCode::ok);
}

TerminalEvent TerminalEvent::eos(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::eos, StatusCode::ok);
}

TerminalEvent TerminalEvent::stop(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::stop, StatusCode::ok);
}

TerminalEvent TerminalEvent::cancelled(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::cancelled, StatusCode::cancelled);
}

TerminalEvent TerminalEvent::deadline(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::deadline, StatusCode::deadline_exceeded);
}

TerminalEvent TerminalEvent::slow_reader(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::slow_reader, StatusCode::backpressure);
}

TerminalEvent TerminalEvent::shutdown(RequestId id) noexcept {
  return TerminalEvent(id, EndReason::shutdown, StatusCode::cancelled);
}

TerminalEvent TerminalEvent::failed(RequestId id, StatusCode status) noexcept {
  return TerminalEvent(id, EndReason::failed, status);
}

Result<RequestSpec> RequestSpec::from(std::vector<TokenId> prompt,
                                      std::uint32_t max_new_tokens,
                                      SamplingOptions sampling,
                                      std::uint64_t isolation_domain,
                                      Deadline deadline, std::uint64_t seed) {
  if (prompt.empty()) {
    return fail<RequestSpec>(
        Error(StatusCode::invalid_argument, "request: empty prompt"));
  }
  for (TokenId token : prompt) {
    if (token < 0) {
      return fail<RequestSpec>(
          Error(StatusCode::invalid_argument, "request: negative token id"));
    }
  }
  if (prompt.size() > std::numeric_limits<std::uint32_t>::max()) {
    return fail<RequestSpec>(
        Error(StatusCode::invalid_argument, "request: prompt length overflow"));
  }
  // The full retained history (prompt plus generated tokens) is stored in the
  // cursor as uint32_t counts; reject before it can wrap.
  const std::uint64_t history = static_cast<std::uint64_t>(prompt.size()) +
                                static_cast<std::uint64_t>(max_new_tokens);
  if (history > std::numeric_limits<std::uint32_t>::max()) {
    return fail<RequestSpec>(Error(StatusCode::invalid_argument,
                                   "request: history length overflow"));
  }

  RequestSpec spec;
  spec.prompt_ = std::move(prompt);
  spec.max_new_tokens_ = max_new_tokens;
  spec.sampling_ = std::move(sampling);
  spec.isolation_domain_ = isolation_domain;
  spec.deadline_ = deadline;
  spec.seed_ = seed;
  return ok(std::move(spec));
}

RequestHandle::RequestHandle(RequestHandle &&other) noexcept
    : id_(other.id_), control_(std::move(other.control_)) {
  other.id_ = 0;
}

RequestHandle &RequestHandle::operator=(RequestHandle &&other) noexcept {
  if (this != &other) {
    reset();
    id_ = other.id_;
    control_ = std::move(other.control_);
    other.id_ = 0;
  }
  return *this;
}

RequestHandle::~RequestHandle() { reset(); }

void RequestHandle::reset() noexcept {
  if (control_) {
    control_->cancel_requested.store(true, std::memory_order_release);
    // A live release can turn the slot recyclable or expose a pending
    // cancellation, so wake the owner after the table has recorded it. The
    // wake handle is weak: a handle that outlives the engine stays safe.
    if (control_->table->release_client(control_->key)) {
      if (auto wake = control_->wake.lock()) {
        wake->signal();
      }
    }
    control_.reset();
  }
  id_ = 0;
}

namespace {

// External request IDs are process-wide. A retired ID must never address a
// request in a later engine, so default construction shares one checked
// counter; tests that exercise wrap or exhaustion inject their own.
std::shared_ptr<std::atomic<std::uint64_t>> process_id_counter() {
  static const auto counter = std::make_shared<std::atomic<std::uint64_t>>(1);
  return counter;
}

} // namespace

IdSource::IdSource() : counter_(process_id_counter()) {}

IdSource::IdSource(std::shared_ptr<std::atomic<std::uint64_t>> counter)
    : counter_(std::move(counter)) {}

Result<RequestId> IdSource::next() {
  std::uint64_t expected = counter_->load(std::memory_order_relaxed);
  while (true) {
    if (expected == 0 ||
        expected >= std::numeric_limits<std::uint64_t>::max()) {
      return fail<RequestId>(
          Error(StatusCode::resource_exhausted, "request: id exhausted"));
    }
    if (counter_->compare_exchange_weak(expected, expected + 1,
                                        std::memory_order_relaxed)) {
      return ok(expected);
    }
  }
}

void IdSource::set_for_test(std::uint64_t value) noexcept {
  counter_->store(value, std::memory_order_relaxed);
}

Result<EngineLimits> EngineLimits::from(RawLimits raw) {
  if (raw.slots == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero slots"));
  }
  if (raw.ingress_count == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero ingress count"));
  }
  if (raw.ingress_bytes == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero ingress bytes"));
  }
  if (raw.mailbox_tokens == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero mailbox tokens"));
  }
  if (raw.max_prompt_tokens == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero max prompt tokens"));
  }
  if (raw.max_prompt_bytes == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero max prompt bytes"));
  }
  if (raw.context == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero context"));
  }
  if (raw.vocab_size == 0) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: zero vocab size"));
  }

  const auto slots = static_cast<std::uint64_t>(raw.slots);
  const auto prompt_pool = detail::checked_mul(
      slots, static_cast<std::uint64_t>(raw.max_prompt_tokens),
      "limits: prompt pool");
  if (!prompt_pool) {
    return fail<EngineLimits>(prompt_pool.error());
  }
  const auto generated_pool =
      detail::checked_mul(slots, static_cast<std::uint64_t>(raw.max_new_tokens),
                          "limits: generated pool");
  if (!generated_pool) {
    return fail<EngineLimits>(generated_pool.error());
  }
  const auto token_cells =
      detail::checked_mul(slots, static_cast<std::uint64_t>(raw.mailbox_tokens),
                          "limits: token cells");
  if (!token_cells) {
    return fail<EngineLimits>(token_cells.error());
  }

  const auto min_prompt_bytes =
      detail::checked_mul(static_cast<std::uint64_t>(raw.max_prompt_tokens),
                          sizeof(TokenId), "limits: min prompt bytes");
  if (!min_prompt_bytes) {
    return fail<EngineLimits>(min_prompt_bytes.error());
  }
  if (raw.max_prompt_bytes < min_prompt_bytes.value()) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument,
              "limits: max prompt bytes below token capacity"));
  }
  if (raw.max_prompt_tokens > raw.context) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: prompt exceeds context"));
  }
  if (raw.max_new_tokens > raw.context) {
    return fail<EngineLimits>(
        Error(StatusCode::invalid_argument, "limits: output exceeds context"));
  }

  EngineLimits limits;
  limits.slots_ = raw.slots;
  limits.ingress_count_ = raw.ingress_count;
  limits.ingress_bytes_ = raw.ingress_bytes;
  limits.mailbox_tokens_ = raw.mailbox_tokens;
  limits.max_prompt_tokens_ = raw.max_prompt_tokens;
  limits.max_prompt_bytes_ = raw.max_prompt_bytes;
  limits.max_new_tokens_ = raw.max_new_tokens;
  limits.context_ = raw.context;
  limits.vocab_size_ = raw.vocab_size;
  limits.seed_ = raw.seed;
  return ok(std::move(limits));
}

Ingress::Ingress(EngineLimits limits, std::shared_ptr<RequestTable> table,
                 std::shared_ptr<IdSource> id_source)
    : limits_(std::move(limits)), table_(std::move(table)),
      id_source_(std::move(id_source)) {}

Result<std::unique_ptr<Ingress>> Ingress::create(EngineLimits limits) {
  return create(std::move(limits), std::make_shared<IdSource>());
}

Result<std::unique_ptr<Ingress>>
Ingress::create(EngineLimits limits, std::shared_ptr<IdSource> id_source) {
  auto table = RequestTable::from(limits.slots());
  if (!table) {
    return fail<std::unique_ptr<Ingress>>(table.error());
  }
  return ok(std::unique_ptr<Ingress>(
      new Ingress(std::move(limits),
                  std::make_shared<RequestTable>(std::move(table.value())),
                  std::move(id_source))));
}

Result<RequestHandle> Ingress::accept(RequestSpec spec) {
  const std::vector<TokenId> &prompt = spec.prompt();
  if (prompt.size() > limits_.max_prompt_tokens()) {
    return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                     "ingress: prompt exceeds token cap"));
  }
  if (prompt.size() > limits_.context()) {
    return fail<RequestHandle>(
        Error(StatusCode::invalid_argument, "ingress: prompt exceeds context"));
  }
  for (TokenId token : prompt) {
    if (token < 0 ||
        static_cast<std::uint64_t>(token) >= limits_.vocab_size()) {
      return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                       "ingress: token out of vocabulary"));
    }
  }
  if (spec.max_new_tokens() > limits_.max_new_tokens()) {
    return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                     "ingress: output exceeds configured cap"));
  }
  if (spec.max_new_tokens() > 0 &&
      spec.max_new_tokens() - 1 > limits_.context() - prompt.size()) {
    return fail<RequestHandle>(Error(StatusCode::invalid_argument,
                                     "ingress: prompt plus output exceeds "
                                     "context"));
  }

  // Simulated storage allocation failure (injected before any shared mutation).
  if (fail_next_storage_) {
    fail_next_storage_ = false;
    return fail<RequestHandle>(Error(StatusCode::resource_exhausted,
                                     "ingress: storage allocation "
                                     "failed"));
  }

  // Normalize the caller's prompt into owned bounded storage and charge the
  // actual retained capacity.
  std::vector<TokenId> owned;
  owned.reserve(prompt.size());
  owned.insert(owned.end(), prompt.begin(), prompt.end());
  const std::uint64_t cost =
      static_cast<std::uint64_t>(owned.capacity()) * sizeof(TokenId);
  if (cost > limits_.max_prompt_bytes()) {
    return fail<RequestHandle>(Error(StatusCode::resource_exhausted,
                                     "ingress: prompt storage exceeds "
                                     "byte cap"));
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_) {
    return fail<RequestHandle>(Error(StatusCode::cancelled, "ingress: closed"));
  }
  if (queue_.size() >= limits_.ingress_count()) {
    return fail<RequestHandle>(
        Error(StatusCode::backpressure, "ingress: command count full"));
  }
  if (cost > limits_.ingress_bytes() ||
      queued_bytes_ > limits_.ingress_bytes() - cost) {
    return fail<RequestHandle>(
        Error(StatusCode::backpressure, "ingress: byte budget full"));
  }

  auto id = id_source_->next();
  if (!id) {
    return fail<RequestHandle>(id.error());
  }
  auto key = table_->allocate(id.value());
  if (!key) {
    return fail<RequestHandle>(key.error());
  }

  auto control = std::make_shared<RequestControl>();
  control->id = id.value();
  control->key = key.value();
  control->table = table_;
  control->mailbox = std::make_shared<MailboxControl>(limits_.mailbox_tokens());
  control->wake = wake_signal_;

  Accepted accepted;
  accepted.id = id.value();
  accepted.key = key.value();
  accepted.prompt = std::move(owned);
  accepted.max_new_tokens = spec.max_new_tokens();
  accepted.sampling = spec.sampling();
  accepted.isolation_domain = spec.isolation_domain();
  accepted.deadline = spec.deadline();
  accepted.seed = spec.seed();
  accepted.byte_cost = cost;
  accepted.control = control;
  queue_.push_back(std::move(accepted));
  queued_bytes_ += cost;

  RequestHandle handle;
  handle.id_ = id.value();
  handle.control_ = std::move(control);
  return ok(std::move(handle));
}

std::optional<Accepted> Ingress::take() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (queue_.empty()) {
    return std::nullopt;
  }
  Accepted accepted = std::move(queue_.front());
  queue_.pop_front();
  queued_bytes_ -= accepted.byte_cost;
  return accepted;
}

std::size_t Ingress::queued_count() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return queue_.size();
}

std::uint64_t Ingress::queued_bytes() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return queued_bytes_;
}

std::size_t Ingress::cancel_cells() const noexcept {
  return table_->live_slots();
}

std::size_t Ingress::outstanding_handles() const noexcept {
  return table_->outstanding_clients();
}

void Ingress::close() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  closed_ = true;
}

bool Ingress::closed() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_;
}

void Ingress::set_wake_signal(std::shared_ptr<WakeSignal> signal) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  wake_signal_ = std::move(signal);
}

namespace {

TerminalEvent terminal_for(RequestId id, EndReason reason, StatusCode status) {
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
    return TerminalEvent::failed(id, status);
  case EndReason::max_tokens:
  default:
    return TerminalEvent::max_tokens(id);
  }
}

} // namespace

namespace {

// Shared owner wait state. Held strongly by the engine and weakly by request
// handles and the step source, so either can wake an idle owner without
// extending its lifetime.
struct OwnerWake {
  std::mutex mutex;
  std::condition_variable cv;
  bool work_pending = false;
  bool shutdown = false;
  // Observational: the owner is parked in its wait. Polled by tests; never
  // used to carry a wake notification, so it cannot steal a `notify_one`.
  std::atomic<bool> idle{false};
};

// The concrete lifetime-safe wake handle given to the clock and step source.
class OwnerWakeSignal final : public WakeSignal {
public:
  explicit OwnerWakeSignal(std::shared_ptr<OwnerWake> wake)
      : wake_(std::move(wake)) {}

  void signal() noexcept override {
    if (auto wake = wake_.lock()) {
      {
        std::lock_guard<std::mutex> lock(wake->mutex);
        wake->work_pending = true;
      }
      wake->cv.notify_one();
    }
  }

private:
  std::weak_ptr<OwnerWake> wake_;
};

} // namespace

struct EngineImpl {
  explicit EngineImpl(EngineLimits l) : limits(std::move(l)) {}

  EngineLimits limits;
  std::shared_ptr<Clock> clock;
  std::unique_ptr<StepSource> source;
  std::unique_ptr<Ingress> ingress;
  std::shared_ptr<RequestTable> table;

  struct RequestState {
    std::optional<Sequence> sequence;
    std::uint32_t max_new_tokens = 0;
    Deadline deadline = Deadline::max();
  };
  std::vector<RequestState> states;
  // Owner-only. Retain the exact reservation until its matching fence.
  std::optional<StepTicket> active_step;
  std::vector<std::shared_ptr<RequestControl>> controls;
  std::mutex controls_mutex;

  std::shared_ptr<OwnerWake> wake;
  std::shared_ptr<WakeSignal> wake_signal;

  std::mutex done_mutex;
  std::condition_variable done_cv;
  bool owner_done = false;

  std::jthread owner_thread;
};

namespace {

// Owner-side control publication is guarded for readers other than the owner:
// `submit` publishes a replacement control from the client thread, while the
// owner reads and clears the vector. Every access goes through these helpers
// so a replacement can never be observed half-installed or erased by cleanup.
std::shared_ptr<RequestControl> control_at(EngineImpl &impl, std::size_t slot) {
  std::lock_guard<std::mutex> lock(impl.controls_mutex);
  return impl.controls[slot];
}

void set_control(EngineImpl &impl, std::size_t slot,
                 std::shared_ptr<RequestControl> control) {
  std::lock_guard<std::mutex> lock(impl.controls_mutex);
  impl.controls[slot] = std::move(control);
}

void publish_terminal(EngineImpl &impl, std::size_t slot, RequestId id,
                      EndReason reason, StatusCode status) {
  auto control = control_at(impl, slot);
  if (!control || !control->mailbox) {
    return;
  }
  auto &mailbox = control->mailbox;
  {
    std::lock_guard<std::mutex> lock(mailbox->mutex);
    if (mailbox->mailbox.finish(terminal_for(id, reason, status))) {
      mailbox->cv.notify_all();
    }
  }
}

// Claim under the shutdown lock, but call the source only after unlocking.
std::optional<StepTicket> claim_runnable(EngineImpl &impl, std::size_t slot) {
  auto control = control_at(impl, slot);
  if (!control) {
    return std::nullopt;
  }
  const RequestKey key = control->key;
  auto phase = impl.table->phase_of(key);
  if (!phase || phase.value() != Phase::Runnable) {
    return std::nullopt;
  }
  const RequestId id = control->id;
  EngineImpl::RequestState &state = impl.states[slot];

  if (control->cancel_requested.load(std::memory_order_acquire)) {
    (void)impl.table->apply(
        key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
    publish_terminal(impl, slot, id, EndReason::cancelled,
                     StatusCode::cancelled);
    return std::nullopt;
  }
  if (state.deadline <= impl.clock->now()) {
    (void)impl.table->apply(
        key, Action{ActionKind::Deadline, 0, EndReason::deadline});
    publish_terminal(impl, slot, id, EndReason::deadline,
                     StatusCode::deadline_exceeded);
    return std::nullopt;
  }

  const Cursor &cursor = state.sequence->cursor();
  std::uint32_t query_count = 0;
  if (cursor.committed_kv < cursor.prompt_len) {
    query_count = cursor.prompt_len - cursor.committed_kv;
  } else {
    query_count = 1;
  }

  auto dispatch = impl.table->apply(
      key, Action{ActionKind::Dispatch, 0, EndReason::max_tokens});
  if (!dispatch)
    return std::nullopt;
  return StepTicket{key, dispatch.value().epoch, cursor.committed_kv,
                    query_count, 0};
}

void apply_result(EngineImpl &impl, const StepResult &result) {
  // An old epoch can arrive while the same slot is in flight again.
  const RequestKey key = result.key;
  if (!impl.active_step || impl.active_step->key != key ||
      impl.active_step->epoch != result.epoch)
    return;
  const StepTicket ticket = *impl.active_step;
  std::lock_guard<std::mutex> lock(impl.wake->mutex);
  auto control = control_at(impl, key.slot);
  if (!control || control->key.generation != key.generation) {
    return;
  }
  auto phase = impl.table->phase_of(key);
  if (!phase) {
    return;
  }
  const RequestId id = control->id;
  EngineImpl::RequestState &state = impl.states[key.slot];

  auto resolve = [&](ActionKind kind, EndReason reason) {
    if (!impl.table->apply(key, Action{kind, ticket.epoch, reason}))
      return false;
    impl.active_step.reset();
    return true;
  };
  if (phase.value() == Phase::Draining) {
    resolve(ActionKind::Fence, EndReason::max_tokens);
    return;
  }
  if (phase.value() != Phase::InFlight)
    return;

  // Recheck controls at the publication decision. A matching completion
  // still resolves the lease when shutdown or cancellation won the race.
  auto control_wins = [&](ActionKind kind, EndReason reason,
                          StatusCode status) {
    if (impl.table->apply(key, Action{kind, 0, reason}) &&
        resolve(ActionKind::Fence, reason))
      publish_terminal(impl, key.slot, id, reason, status);
  };
  if (impl.wake->shutdown) {
    control_wins(ActionKind::Shutdown, EndReason::shutdown,
                 StatusCode::cancelled);
    return;
  }
  if (control->cancel_requested.load(std::memory_order_acquire)) {
    control_wins(ActionKind::Cancel, EndReason::cancelled,
                 StatusCode::cancelled);
    return;
  }
  if (state.deadline <= impl.clock->now()) {
    control_wins(ActionKind::Deadline, EndReason::deadline,
                 StatusCode::deadline_exceeded);
    return;
  }

  auto fail_step = [&](StatusCode status) {
    if (resolve(ActionKind::Error, EndReason::failed))
      publish_terminal(impl, key.slot, id, EndReason::failed, status);
  };
  if (result.error != StatusCode::ok) {
    fail_step(result.error);
    return;
  }

  auto &sequence = *state.sequence;
  if (result.processed_count != ticket.query_count ||
      sequence.cursor().committed_kv != ticket.prior_kv) {
    fail_step(StatusCode::internal_invariant);
    return;
  }
  auto prepared = sequence.prepare_commit(
      CompletedStep{result.processed_count, result.has_token,
                    result.finished && !result.has_token});
  if (!prepared) {
    fail_step(prepared.error().code());
    return;
  }

  // Reserve space before publishing. A full mailbox discards the candidate
  // and preserves both the cursor and the prefix already visible to readers.
  auto &mailbox = *control->mailbox;
  std::unique_lock<std::mutex> reader_lock(mailbox.mutex);
  if (result.has_token && !mailbox.mailbox.can_push()) {
    if (!resolve(ActionKind::Overflow, EndReason::slow_reader))
      return;
    mailbox.mailbox.finish(TerminalEvent::slow_reader(id));
  } else {
    if (!resolve(result.finished ? ActionKind::LastStep : ActionKind::Progress,
                 result.finish_reason))
      return;
    const auto position = sequence.cursor().history_len;
    std::move(prepared.value()).publish();
    if (result.has_token)
      mailbox.mailbox.try_push(TokenEvent{id, result.token, position});
    if (result.finished)
      mailbox.mailbox.finish(
          terminal_for(id, result.finish_reason, StatusCode::ok));
  }
  reader_lock.unlock();
  mailbox.cv.notify_all();
}

void drain_ingress(EngineImpl &impl) {
  while (auto accepted = impl.ingress->take()) {
    const std::size_t slot = accepted->key.slot;
    auto sequence = Sequence::from_prompt(std::move(accepted->prompt));
    EngineImpl::RequestState &state = impl.states[slot];
    if (sequence) {
      state.sequence = std::move(sequence.value());
    }
    state.max_new_tokens = accepted->max_new_tokens;
    state.deadline = accepted->deadline;
    set_control(impl, slot, accepted->control);

    if (accepted->max_new_tokens == 0) {
      (void)impl.table->apply(accepted->key, Action{ActionKind::ZeroOutput, 0,
                                                    EndReason::max_tokens});
      publish_terminal(impl, slot, accepted->id, EndReason::max_tokens,
                       StatusCode::ok);
    } else {
      (void)impl.table->apply(
          accepted->key, Action{ActionKind::Admit, 0, EndReason::max_tokens});
    }
  }
}

void process_controls(EngineImpl &impl, Deadline now) {
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase) {
      continue;
    }
    // Only phases with an owner decision pending answer a cancel or expiry.
    // A terminal request must not publish a second terminal, and a Draining
    // one already published its outcome and waits for the fence.
    switch (phase.value()) {
    case Phase::Runnable:
    case Phase::InFlight:
    case Phase::Preempted:
      break;
    default:
      continue;
    }
    const RequestId id = control->id;
    if (control->cancel_requested.load(std::memory_order_acquire)) {
      (void)impl.table->apply(
          control->key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
      publish_terminal(impl, slot, id, EndReason::cancelled,
                       StatusCode::cancelled);
    } else if (impl.states[slot].deadline <= now) {
      (void)impl.table->apply(
          control->key, Action{ActionKind::Deadline, 0, EndReason::deadline});
      publish_terminal(impl, slot, id, EndReason::deadline,
                       StatusCode::deadline_exceeded);
    }
  }
}

// Recycle terminal slots whose client and device references have drained, and
// clear their owner-side state so the slot can be reused by a later admission.
void recycle_terminals(EngineImpl &impl) {
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || !is_terminal(phase.value())) {
      continue;
    }

    // Hold the publication lock across both the recycle and the clear. The
    // table only frees the slot inside try_recycle, so a concurrent submit can
    // allocate the same slot but cannot publish its replacement until this
    // critical section ends. The identity check additionally refuses to erase
    // a successor installed by an earlier admission.
    std::lock_guard<std::mutex> lock(impl.controls_mutex);
    if (impl.controls[slot] != control) {
      continue;
    }
    auto recycled = impl.table->try_recycle(control->key);
    if (recycled && recycled.value()) {
      impl.controls[slot].reset();
      impl.states[slot] = EngineImpl::RequestState{};
    }
  }
}

void run_turn(EngineImpl &impl) {
  std::unique_lock<std::mutex> lock(impl.wake->mutex);
  if (impl.wake->shutdown)
    return;
  drain_ingress(impl);
  while (!impl.wake->shutdown) {
    // A synchronous step can advance time before this turn ends.
    process_controls(impl, impl.clock->now());
    std::optional<StepTicket> dispatch;
    if (!impl.active_step) {
      for (std::size_t slot = 0; slot < impl.states.size(); ++slot) {
        dispatch = claim_runnable(impl, slot);
        if (dispatch) {
          impl.active_step = dispatch;
          break;
        }
      }
    }

    lock.unlock();
    if (dispatch) {
      auto started = impl.source->start(*dispatch);
      if (!started) {
        StepResult rejection;
        rejection.key = dispatch->key;
        rejection.epoch = dispatch->epoch;
        rejection.error = started.error().code();
        apply_result(impl, rejection);
      }
    }
    auto result = impl.source->poll();
    if (result)
      apply_result(impl, *result);
    lock.lock();
    if (!dispatch && !result)
      break;
  }
  recycle_terminals(impl);
}

// The earliest deadline that still needs an owner decision. A resolved
// deadline must not be reported again: re-arming an already expired deadline
// would wake the owner in a tight loop until the slot is recycled.
std::optional<Deadline> next_deadline(EngineImpl &impl) {
  std::optional<Deadline> earliest;
  for (std::size_t slot = 0; slot < impl.states.size(); ++slot) {
    const EngineImpl::RequestState &state = impl.states[slot];
    if (!state.sequence || state.deadline == Deadline::max()) {
      continue;
    }
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase) {
      continue;
    }
    switch (phase.value()) {
    case Phase::Runnable:
    case Phase::InFlight:
    case Phase::Preempted:
      break;
    default:
      continue;
    }
    if (!earliest || state.deadline < *earliest) {
      earliest = state.deadline;
    }
  }
  return earliest;
}

void drain_all(EngineImpl &impl) {
  // Admission is closed. Include every accepted command even if its caller
  // has yet to publish the control. Return queue credits without dispatch.
  while (auto accepted = impl.ingress->take())
    set_control(impl, accepted->key.slot, accepted->control);
  // Transition every still-live request to its shutdown terminal and wake the
  // reader. An in-flight request becomes Draining and retains its lease until
  // a real fence arrives.
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto control = control_at(impl, slot);
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || phase.value() == Phase::Free || is_terminal(phase.value())) {
      continue;
    }
    (void)impl.table->apply(
        control->key, Action{ActionKind::Shutdown, 0, EndReason::shutdown});
    publish_terminal(impl, slot, control->id, EndReason::shutdown,
                     StatusCode::cancelled);
  }
}

// Publish shutdown terminals and then wait for every device lease to be
// released by a real fence. The owner stays alive here until drained; the
// caller's `shutdown(timeout)` enforces the deadline.
void drain_shutdown(EngineImpl &impl) {
  drain_all(impl);
  while (impl.table->outstanding_leases() > 0) {
    while (auto result = impl.source->poll()) {
      apply_result(impl, *result);
    }
    if (impl.table->outstanding_leases() == 0) {
      break;
    }
    impl.source->wait_ready(std::chrono::milliseconds(10));
  }
}

void owner_main(EngineImpl &impl) {
  OwnerWake &wake = *impl.wake;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(wake.mutex);
      if (wake.shutdown) {
        break;
      }
      if (wake.work_pending) {
        wake.work_pending = false;
      } else {
        const auto deadline = next_deadline(impl);
        std::optional<std::chrono::milliseconds> delay;
        if (deadline) {
          delay = impl.clock->real_delay_until(*deadline);
        }
        if (delay && *delay <= std::chrono::milliseconds::zero()) {
          // Already due: run a turn immediately rather than blocking on a
          // deadline the clock has reached.
        } else {
          wake.idle.store(true, std::memory_order_release);
          if (delay) {
            (void)wake.cv.wait_for(lock, *delay, [&wake] {
              return wake.work_pending || wake.shutdown;
            });
          } else {
            // Externally driven clock: time only moves when the driver
            // advances it, and that advance signals this wake.
            wake.cv.wait(
                lock, [&wake] { return wake.work_pending || wake.shutdown; });
          }
          wake.idle.store(false, std::memory_order_release);
          wake.work_pending = false;
        }
      }
    }
    run_turn(impl);
  }
  wake.idle.store(false, std::memory_order_release);
  drain_shutdown(impl);
  {
    std::lock_guard<std::mutex> lock(impl.done_mutex);
    impl.owner_done = true;
  }
  impl.done_cv.notify_all();
}

// Request a turn. The persistent flag is set under the owner's mutex before the
// notification, so a signal that arrives between the owner's last empty poll
// and its entry into the wait is preserved.
void wake_owner(EngineImpl &impl) {
  {
    std::lock_guard<std::mutex> lock(impl.wake->mutex);
    impl.wake->work_pending = true;
  }
  impl.wake->cv.notify_one();
}

// Close admission and stop new claims at a single owner decision boundary.
void request_shutdown(EngineImpl &impl) {
  {
    std::lock_guard<std::mutex> lock(impl.wake->mutex);
    impl.ingress->close();
    impl.wake->shutdown = true;
  }
  impl.wake->cv.notify_all();
}

} // namespace

Engine::Engine() = default;

Engine::~Engine() {
  if (!impl_) {
    return;
  }
  request_shutdown(*impl_);
  if (impl_->owner_thread.joinable()) {
    impl_->owner_thread.request_stop();
    impl_->owner_thread.join();
  }
}

Result<std::unique_ptr<Engine>>
EngineAccess::start(EngineLimits limits, std::shared_ptr<Clock> clock,
                    std::unique_ptr<StepSource> source) {
  auto ingress = Ingress::create(limits);
  if (!ingress) {
    return fail<std::unique_ptr<Engine>>(ingress.error());
  }
  std::unique_ptr<Engine> engine(new Engine());
  engine->impl_ = std::make_unique<EngineImpl>(limits);
  EngineImpl &impl = *engine->impl_;
  impl.clock = std::move(clock);
  impl.source = std::move(source);
  impl.ingress = std::move(ingress.value());
  impl.table = impl.ingress->table();
  impl.states.resize(limits.slots());
  impl.controls.resize(limits.slots());
  impl.wake = std::make_shared<OwnerWake>();
  impl.wake_signal = std::make_shared<OwnerWakeSignal>(impl.wake);
  // Bind the wake handle before the owner starts so no completion or clock
  // advance can be missed.
  impl.clock->set_wake_signal(impl.wake_signal);
  impl.source->set_wake_signal(impl.wake_signal);
  impl.ingress->set_wake_signal(impl.wake_signal);
  impl.owner_thread =
      std::jthread([&impl](std::stop_token) { owner_main(impl); });
  return ok(std::move(engine));
}

EngineAccess::Residency EngineAccess::residency(Engine &engine) {
  Residency residency;
  if (!engine.impl_) {
    return residency;
  }
  residency.live_slots = engine.impl_->ingress->cancel_cells();
  residency.outstanding_clients = engine.impl_->ingress->outstanding_handles();
  residency.outstanding_leases = engine.impl_->table->outstanding_leases();
  residency.queued_count = engine.impl_->ingress->queued_count();
  residency.queued_bytes = engine.impl_->ingress->queued_bytes();
  return residency;
}

void EngineAccess::set_record_transitions(Engine &engine, bool enabled) {
  if (engine.impl_) {
    engine.impl_->table->set_record_transitions_for_test(enabled);
  }
}

std::vector<TransitionRecord> EngineAccess::take_transitions(Engine &engine) {
  if (!engine.impl_) {
    return {};
  }
  return engine.impl_->table->take_transitions_for_test();
}

bool EngineAccess::wait_owner_idle(Engine &engine,
                                   std::chrono::milliseconds timeout) {
  if (!engine.impl_) {
    return false;
  }
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (engine.impl_->wake->idle.load(std::memory_order_acquire)) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

Result<RequestHandle> Engine::submit(RequestSpec request) {
  auto handle = impl_->ingress->accept(std::move(request));
  if (handle) {
    // Publish the control immediately so a concurrent cancel() can find it
    // before the owner has drained the ingress queue.
    if (auto control = handle.value().control_) {
      set_control(*impl_, control->key.slot, control);
    }
  }
  // Wake on rejection too: a failed admission can mean every slot is occupied
  // by terminal state an idle owner has not recycled yet. The turn is cheap.
  wake_owner(*impl_);
  return handle;
}

Result<Event> Engine::poll(RequestHandle &handle,
                           std::chrono::milliseconds timeout) {
  if (!handle) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: moved-from handle"));
  }
  if (!handle.control_ || !handle.control_->mailbox) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: no reader attached"));
  }
  if (timeout.count() < 0) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: negative timeout"));
  }
  auto &mailbox = handle.control_->mailbox;
  std::unique_lock<std::mutex> lock(mailbox->mutex);
  if (mailbox->mailbox.consumed()) {
    return fail<Event>(
        Error(StatusCode::invalid_argument, "engine: stream exhausted"));
  }
  const bool ready = mailbox->cv.wait_for(
      lock, timeout, [&mailbox] { return mailbox->mailbox.has_event(); });
  if (!ready) {
    return fail<Event>(Error(StatusCode::timeout, "engine: poll timeout"));
  }
  auto event = mailbox->mailbox.try_pop();
  if (event) {
    return event;
  }
  return fail<Event>(
      Error(StatusCode::invalid_argument, "engine: stream exhausted"));
}

void Engine::cancel(RequestId id) noexcept {
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(impl_->controls_mutex);
    for (auto &control : impl_->controls) {
      if (control && control->id == id) {
        control->cancel_requested.store(true, std::memory_order_release);
        found = true;
        break;
      }
    }
  }
  // Wake after releasing the control lock: the owner takes the wake mutex and
  // then the control lock, so the reverse order here would deadlock.
  if (found) {
    wake_owner(*impl_);
  }
}

Result<void> Engine::shutdown(std::chrono::milliseconds timeout) {
  request_shutdown(*impl_);
  // Serialize join across retries. Once owner_done is set the owner has
  // released done_mutex for the last time.
  std::unique_lock<std::mutex> lock(impl_->done_mutex);
  const bool finished = impl_->done_cv.wait_for(
      lock, timeout, [&impl = *impl_] { return impl.owner_done; });
  if (!finished)
    return fail<void>(Error(StatusCode::timeout, "engine: drain timed out"));
  impl_->owner_thread.request_stop();
  if (impl_->owner_thread.joinable()) {
    impl_->owner_thread.join();
  }
  return ok();
}

} // namespace edgellm

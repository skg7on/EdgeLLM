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
    control_->table->release_client(control_->key);
    control_.reset();
  }
  id_ = 0;
}

IdSource::IdSource()
    : counter_(std::make_shared<std::atomic<std::uint64_t>>(1)) {}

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

Result<Limits> Limits::from(RawLimits raw) {
  if (raw.slots == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero slots"));
  }
  if (raw.ingress_count == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero ingress count"));
  }
  if (raw.ingress_bytes == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero ingress bytes"));
  }
  if (raw.mailbox_tokens == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero mailbox tokens"));
  }
  if (raw.max_prompt_tokens == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero max prompt tokens"));
  }
  if (raw.max_prompt_bytes == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero max prompt bytes"));
  }
  if (raw.context == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero context"));
  }
  if (raw.vocab_size == 0) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: zero vocab size"));
  }

  const auto slots = static_cast<std::uint64_t>(raw.slots);
  const auto prompt_pool = detail::checked_mul(
      slots, static_cast<std::uint64_t>(raw.max_prompt_tokens),
      "limits: prompt pool");
  if (!prompt_pool) {
    return fail<Limits>(prompt_pool.error());
  }
  const auto generated_pool =
      detail::checked_mul(slots, static_cast<std::uint64_t>(raw.max_new_tokens),
                          "limits: generated pool");
  if (!generated_pool) {
    return fail<Limits>(generated_pool.error());
  }
  const auto token_cells =
      detail::checked_mul(slots, static_cast<std::uint64_t>(raw.mailbox_tokens),
                          "limits: token cells");
  if (!token_cells) {
    return fail<Limits>(token_cells.error());
  }

  const auto min_prompt_bytes =
      detail::checked_mul(static_cast<std::uint64_t>(raw.max_prompt_tokens),
                          sizeof(TokenId), "limits: min prompt bytes");
  if (!min_prompt_bytes) {
    return fail<Limits>(min_prompt_bytes.error());
  }
  if (raw.max_prompt_bytes < min_prompt_bytes.value()) {
    return fail<Limits>(Error(StatusCode::invalid_argument,
                              "limits: max prompt bytes below token capacity"));
  }
  if (raw.max_prompt_tokens > raw.context) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: prompt exceeds context"));
  }
  if (raw.max_new_tokens > raw.context) {
    return fail<Limits>(
        Error(StatusCode::invalid_argument, "limits: output exceeds context"));
  }

  Limits limits;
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

Ingress::Ingress(Limits limits, std::shared_ptr<RequestTable> table,
                 std::shared_ptr<IdSource> id_source)
    : limits_(std::move(limits)), table_(std::move(table)),
      id_source_(std::move(id_source)) {}

Result<std::unique_ptr<Ingress>> Ingress::create(Limits limits) {
  return create(std::move(limits), std::make_shared<IdSource>());
}

Result<std::unique_ptr<Ingress>>
Ingress::create(Limits limits, std::shared_ptr<IdSource> id_source) {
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

struct EngineImpl {
  explicit EngineImpl(Limits l) : limits(std::move(l)) {}

  Limits limits;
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
  std::vector<std::shared_ptr<RequestControl>> controls;
  std::mutex controls_mutex;

  std::mutex owner_mutex;
  std::condition_variable owner_cv;
  bool work_pending = false;
  bool shutdown = false;

  std::mutex done_mutex;
  std::condition_variable done_cv;
  bool owner_done = false;

  std::jthread owner_thread;
};

namespace {

void publish_terminal(EngineImpl &impl, std::size_t slot, RequestId id,
                      EndReason reason, StatusCode status) {
  auto control = impl.controls[slot];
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

bool try_push_token(EngineImpl &impl, std::size_t slot, RequestId id,
                    TokenId token) {
  auto control = impl.controls[slot];
  if (!control || !control->mailbox) {
    return false;
  }
  auto &mailbox = control->mailbox;
  std::lock_guard<std::mutex> lock(mailbox->mutex);
  const std::uint32_t position =
      impl.states[slot].sequence->cursor().history_len - 1;
  if (mailbox->mailbox.try_push(TokenEvent{id, token, position})) {
    mailbox->cv.notify_all();
    return true;
  }
  return false;
}

// Dispatch a runnable request to the step source, or apply a terminal control.
bool dispatch_if_runnable(EngineImpl &impl, std::size_t slot, Deadline now) {
  auto &control = impl.controls[slot];
  if (!control) {
    return false;
  }
  const RequestKey key = control->key;
  auto phase = impl.table->phase_of(key);
  if (!phase || phase.value() != Phase::Runnable) {
    return false;
  }
  const RequestId id = control->id;
  EngineImpl::RequestState &state = impl.states[slot];

  if (control->cancel_requested.load(std::memory_order_acquire)) {
    (void)impl.table->apply(
        key, Action{ActionKind::Cancel, 0, EndReason::cancelled});
    publish_terminal(impl, slot, id, EndReason::cancelled,
                     StatusCode::cancelled);
    return true;
  }
  if (state.deadline <= now) {
    (void)impl.table->apply(
        key, Action{ActionKind::Deadline, 0, EndReason::deadline});
    publish_terminal(impl, slot, id, EndReason::deadline,
                     StatusCode::deadline_exceeded);
    return true;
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
  if (!dispatch) {
    return false;
  }
  const std::uint64_t epoch = dispatch.value().epoch;
  const StepTicket ticket{key, epoch, cursor.committed_kv, query_count, 0};
  auto started = impl.source->start(ticket);
  if (!started) {
    (void)impl.table->apply(
        key, Action{ActionKind::Error, epoch, EndReason::failed});
    publish_terminal(impl, slot, id, EndReason::failed, started.error().code());
  }
  return true;
}

void apply_result(EngineImpl &impl, const StepResult &result) {
  const RequestKey key = result.key;
  if (key.slot >= impl.states.size()) {
    return;
  }
  auto &control = impl.controls[key.slot];
  if (!control || control->key.generation != key.generation) {
    return;
  }
  auto phase = impl.table->phase_of(key);
  if (!phase) {
    return;
  }
  const RequestId id = control->id;
  EngineImpl::RequestState &state = impl.states[key.slot];

  if (phase.value() == Phase::Draining) {
    (void)impl.table->apply(
        key, Action{ActionKind::Fence, result.epoch, EndReason::max_tokens});
    return;
  }
  if (phase.value() != Phase::InFlight) {
    return;
  }

  if (result.error != StatusCode::ok) {
    (void)impl.table->apply(
        key, Action{ActionKind::Error, result.epoch, EndReason::failed});
    publish_terminal(impl, key.slot, id, EndReason::failed, result.error);
    return;
  }

  const bool emitted = result.has_token;
  const bool terminal = result.finished;
  if (emitted) {
    (void)state.sequence->commit(
        CompletedStep{result.processed_count, true, false});
  } else if (terminal) {
    (void)state.sequence->commit(
        CompletedStep{result.processed_count, false, true});
  } else {
    (void)state.sequence->commit(
        CompletedStep{result.processed_count, false, false});
  }

  bool pushed = true;
  if (emitted) {
    pushed = try_push_token(impl, key.slot, id, result.token);
  }

  if (emitted && !pushed) {
    (void)impl.table->apply(key, Action{ActionKind::Overflow, result.epoch,
                                        EndReason::slow_reader});
    publish_terminal(impl, key.slot, id, EndReason::slow_reader,
                     StatusCode::backpressure);
  } else if (terminal) {
    (void)impl.table->apply(
        key, Action{ActionKind::LastStep, result.epoch, result.finish_reason});
    publish_terminal(impl, key.slot, id, result.finish_reason, StatusCode::ok);
  } else {
    (void)impl.table->apply(
        key, Action{ActionKind::Progress, result.epoch, EndReason::max_tokens});
  }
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
    {
      std::lock_guard<std::mutex> lock(impl.controls_mutex);
      impl.controls[slot] = accepted->control;
    }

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
    auto &control = impl.controls[slot];
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || phase.value() != Phase::InFlight) {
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
    auto &control = impl.controls[slot];
    if (!control) {
      continue;
    }
    auto phase = impl.table->phase_of(control->key);
    if (!phase || !is_terminal(phase.value())) {
      continue;
    }
    auto recycled = impl.table->try_recycle(control->key);
    if (recycled && recycled.value()) {
      std::lock_guard<std::mutex> lock(impl.controls_mutex);
      impl.controls[slot].reset();
      impl.states[slot] = EngineImpl::RequestState{};
    }
  }
}

void run_turn(EngineImpl &impl) {
  const Deadline now = impl.clock->now();
  drain_ingress(impl);
  bool progressed = true;
  while (progressed) {
    progressed = false;
    process_controls(impl, now);
    for (std::size_t slot = 0; slot < impl.states.size(); ++slot) {
      progressed |= dispatch_if_runnable(impl, slot, now);
    }
    while (auto result = impl.source->poll()) {
      apply_result(impl, *result);
      progressed = true;
    }
  }
  recycle_terminals(impl);
}

std::optional<Deadline> next_deadline(EngineImpl &impl) {
  std::optional<Deadline> earliest;
  for (const auto &state : impl.states) {
    if (!state.sequence) {
      continue;
    }
    if (state.deadline == Deadline::max()) {
      continue;
    }
    if (!earliest || state.deadline < *earliest) {
      earliest = state.deadline;
    }
  }
  return earliest;
}

void drain_all(EngineImpl &impl) {
  // Transition every still-live request to its shutdown terminal and wake the
  // reader. An in-flight request becomes Draining and retains its lease until
  // a real fence arrives.
  for (std::size_t slot = 0; slot < impl.controls.size(); ++slot) {
    auto &control = impl.controls[slot];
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
  while (true) {
    {
      std::unique_lock<std::mutex> lock(impl.owner_mutex);
      if (impl.shutdown) {
        break;
      }
      auto deadline = next_deadline(impl);
      if (impl.work_pending) {
        impl.work_pending = false;
      } else if (deadline) {
        impl.owner_cv.wait_until(lock, *deadline, [&impl] {
          return impl.work_pending || impl.shutdown;
        });
        impl.work_pending = false;
      } else {
        impl.owner_cv.wait(
            lock, [&impl] { return impl.work_pending || impl.shutdown; });
        impl.work_pending = false;
      }
    }
    run_turn(impl);
  }
  drain_shutdown(impl);
  {
    std::lock_guard<std::mutex> lock(impl.done_mutex);
    impl.owner_done = true;
  }
  impl.done_cv.notify_all();
}

void wake_owner(EngineImpl &impl) {
  {
    std::lock_guard<std::mutex> lock(impl.owner_mutex);
    impl.work_pending = true;
  }
  impl.owner_cv.notify_one();
}

} // namespace

Engine::Engine() = default;

Engine::~Engine() {
  if (!impl_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(impl_->owner_mutex);
    impl_->shutdown = true;
    impl_->ingress->close();
  }
  impl_->owner_cv.notify_all();
  if (impl_->owner_thread.joinable()) {
    impl_->owner_thread.request_stop();
    impl_->owner_thread.join();
  }
}

Result<std::unique_ptr<Engine>>
EngineAccess::start(Limits limits, std::shared_ptr<Clock> clock,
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
  impl.owner_thread =
      std::jthread([&impl](std::stop_token) { owner_main(impl); });
  return ok(std::move(engine));
}

Result<RequestHandle> Engine::submit(RequestSpec request) {
  auto handle = impl_->ingress->accept(std::move(request));
  if (handle) {
    // Publish the control immediately so a concurrent cancel() can find it
    // before the owner has drained the ingress queue.
    if (auto control = handle.value().control_) {
      std::lock_guard<std::mutex> lock(impl_->controls_mutex);
      impl_->controls[control->key.slot] = control;
    }
    wake_owner(*impl_);
  }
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
  std::lock_guard<std::mutex> lock(impl_->controls_mutex);
  for (auto &control : impl_->controls) {
    if (control && control->id == id) {
      control->cancel_requested.store(true, std::memory_order_release);
      wake_owner(*impl_);
      return;
    }
  }
}

Result<void> Engine::shutdown(std::chrono::milliseconds timeout) {
  {
    std::lock_guard<std::mutex> lock(impl_->owner_mutex);
    impl_->shutdown = true;
    impl_->ingress->close();
  }
  impl_->owner_cv.notify_all();
  {
    std::unique_lock<std::mutex> lock(impl_->done_mutex);
    const bool finished = impl_->done_cv.wait_for(
        lock, timeout, [&impl = *impl_] { return impl.owner_done; });
    if (!finished) {
      return fail<void>(Error(StatusCode::timeout, "engine: drain timed out"));
    }
  }
  impl_->owner_thread.request_stop();
  if (impl_->owner_thread.joinable()) {
    impl_->owner_thread.join();
  }
  return ok();
}

} // namespace edgellm

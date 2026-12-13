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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "engine_fixture.hpp"
#include "test_support.hpp"

namespace {

using edgellm::Clock;
using edgellm::Deadline;
using edgellm::EndReason;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::Event;
using edgellm::ManualClock;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestSpec;
using edgellm::Result;
using edgellm::SamplingOptions;
using edgellm::StatusCode;
using edgellm::SteadyClock;
using edgellm::StepResult;
using edgellm::StepSource;
using edgellm::StepTicket;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;
using edgellm::test::build_engine;
using edgellm::test::DeterministicStepSource;

RawLimits test_limits() {
  RawLimits raw;
  raw.slots = 64;
  raw.ingress_count = 64;
  raw.ingress_bytes = 4096;
  raw.mailbox_tokens = 4;
  raw.max_prompt_tokens = 8;
  raw.max_prompt_bytes = 64;
  raw.max_new_tokens = 8;
  raw.context = 16;
  raw.vocab_size = 256;
  raw.seed = 1;
  return raw;
}

RequestSpec make_spec(std::vector<TokenId> prompt, std::uint32_t max_new,
                      Deadline deadline = Deadline::max()) {
  return std::move(RequestSpec::from(std::move(prompt), max_new,
                                     SamplingOptions::greedy(), 0, deadline)
                       .value());
}

// Holds the dispatched step until the test releases a matching fence.
class ReleasableStepSource final : public StepSource {
public:
  Result<void> start(StepTicket ticket) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ticket_ = ticket;
    cv_.notify_all();
    return edgellm::ok();
  }
  std::optional<StepResult> poll() override {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(result_, std::nullopt);
  }
  void wait_ready(std::chrono::milliseconds timeout) override {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] { return result_.has_value(); });
  }
  void set_wake_signal(std::shared_ptr<edgellm::WakeSignal> signal) override {
    std::lock_guard<std::mutex> lock(mutex_);
    wake_ = std::move(signal);
  }
  std::optional<StepTicket> ticket() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ticket_;
  }
  std::optional<StepTicket> wait_ticket(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] { return ticket_.has_value(); });
    return ticket_;
  }
  void release(StepResult result) {
    std::shared_ptr<edgellm::WakeSignal> wake;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (ticket_ && ticket_->key == result.key) {
        ticket_.reset();
      }
      result_ = result;
      wake = wake_;
      cv_.notify_all();
    }
    // Publish first, release the source lock, then wake the owner so it cannot
    // miss a result that arrived while it was polling.
    if (wake) {
      wake->signal();
    }
  }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::optional<StepTicket> ticket_;
  std::optional<StepResult> result_;
  std::shared_ptr<edgellm::WakeSignal> wake_;
};

// Holds the first dispatched step until released, so a test can fill the
// ingress and mailbox while the owner is not draining the queue. Every ticket
// is retained by slot so a multi-request scenario can answer each step.
class ControlledStepSource final : public StepSource {
public:
  Result<void> start(StepTicket ticket) override {
    std::unique_lock<std::mutex> lock(mutex_);
    tickets_[ticket.key.slot] = ticket;
    cv_.notify_all();
    if (block_first_) {
      block_first_ = false;
      entered_ = true;
      cv_.notify_all();
      cv_.wait(lock, [&] { return !blocked_; });
    }
    return edgellm::ok();
  }

  std::optional<StepResult> poll() override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (results_.empty()) {
      return std::nullopt;
    }
    StepResult result = results_.front();
    results_.pop_front();
    return result;
  }

  void wait_ready(std::chrono::milliseconds timeout) override {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] { return !results_.empty(); });
  }

  void set_wake_signal(std::shared_ptr<edgellm::WakeSignal> signal) override {
    std::lock_guard<std::mutex> lock(mutex_);
    wake_ = std::move(signal);
  }

  bool wait_entered(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, timeout, [&] { return entered_; });
  }

  void unblock() {
    std::lock_guard<std::mutex> lock(mutex_);
    blocked_ = false;
    cv_.notify_all();
  }

  std::optional<StepTicket> ticket_for(std::uint32_t slot) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tickets_.find(slot);
    if (it == tickets_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  std::optional<StepTicket>
  wait_ticket_after(std::uint32_t slot, std::uint64_t previous_epoch,
                    std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, timeout, [&] {
      auto it = tickets_.find(slot);
      return it != tickets_.end() && it->second.epoch != previous_epoch;
    });
    auto it = tickets_.find(slot);
    if (it == tickets_.end() || it->second.epoch == previous_epoch) {
      return std::nullopt;
    }
    return it->second;
  }

  void release(StepResult result) {
    std::shared_ptr<edgellm::WakeSignal> wake;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      results_.push_back(result);
      wake = wake_;
      cv_.notify_all();
    }
    if (wake) {
      wake->signal();
    }
  }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::map<std::uint32_t, StepTicket> tickets_;
  std::deque<StepResult> results_;
  std::shared_ptr<edgellm::WakeSignal> wake_;
  bool block_first_ = true;
  bool entered_ = false;
  bool blocked_ = true;
};

StepResult finished_result(const StepTicket &ticket, EndReason reason) {
  StepResult result;
  result.key = ticket.key;
  result.epoch = ticket.epoch;
  result.processed_count = ticket.query_count;
  result.finished = true;
  result.finish_reason = reason;
  return result;
}

StepResult token_result(const StepTicket &ticket, TokenId token) {
  StepResult result;
  result.key = ticket.key;
  result.epoch = ticket.epoch;
  result.processed_count = ticket.query_count;
  result.has_token = true;
  result.token = token;
  return result;
}

StepResult terminal_token_result(const StepTicket &ticket, TokenId token) {
  StepResult result = token_result(ticket, token);
  result.finished = true;
  result.finish_reason = EndReason::max_tokens;
  return result;
}

// Waits until the observed residency satisfies `predicate`. The timeout is a
// watchdog only; ordering comes from the owner-idle barrier or a table state.
template <typename Predicate>
bool wait_for_residency(Engine &engine, Predicate predicate,
                        std::chrono::milliseconds timeout) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (predicate(EngineAccess::residency(engine))) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return false;
}

void test_submit_tokens_and_finish() {
  auto engine =
      build_engine(test_limits(), std::make_shared<SteadyClock>(),
                   std::make_unique<DeterministicStepSource>(/*max_new=*/2));
  CHECK(engine.has_value());
  if (!engine)
    return;

  auto handle = engine.value()->submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle)
    return;

  auto first =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(first.has_value());
  if (first) {
    const TokenEvent *token = std::get_if<TokenEvent>(&first.value());
    CHECK(token != nullptr);
    if (token) {
      CHECK(token->token == 100);
      CHECK(token->position == 2);
    }
  }

  auto second =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(second.has_value());
  if (second) {
    const TokenEvent *token = std::get_if<TokenEvent>(&second.value());
    CHECK(token != nullptr);
    if (token)
      CHECK(token->token == 101 && token->position == 3);
  }

  auto terminal =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(terminal.has_value());
  if (terminal) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&terminal.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::max_tokens);
  }

  auto exhausted =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(!exhausted.has_value());
  if (!exhausted)
    CHECK(exhausted.error().code() == StatusCode::invalid_argument);

  auto shutdown = engine.value()->shutdown(std::chrono::milliseconds(100));
  CHECK(shutdown.has_value());
}

void test_cancel_delivers_single_terminal() {
  auto source = std::make_unique<ReleasableStepSource>();
  ReleasableStepSource *src = source.get();
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;

  auto handle = engine.value()->submit(make_spec({1, 2}, 8));
  CHECK(handle.has_value());
  if (!handle)
    return;
  const edgellm::RequestId id = handle.value().id();

  engine.value()->cancel(id);
  engine.value()->cancel(id); // idempotent

  auto event =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(event.has_value());
  if (event) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->status() == StatusCode::cancelled);
  }

  auto again =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(!again.has_value());
  if (!again)
    CHECK(again.error().code() == StatusCode::invalid_argument);

  // Release the held fence so the shutdown drain can release the lease.
  auto ticket = src->ticket();
  if (ticket) {
    StepResult result;
    result.key = ticket->key;
    result.epoch = ticket->epoch;
    result.processed_count = ticket->query_count;
    result.finished = true;
    result.finish_reason = EndReason::max_tokens;
    src->release(result);
  }

  CHECK(engine.value()->shutdown(std::chrono::milliseconds(100)).has_value());
}

void test_past_deadline_expires_before_dispatch() {
  auto engine =
      build_engine(test_limits(), std::make_shared<SteadyClock>(),
                   std::make_unique<DeterministicStepSource>(/*max_new=*/8));
  CHECK(engine.has_value());
  if (!engine)
    return;

  const Deadline past =
      std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
  auto handle = engine.value()->submit(make_spec({1, 2}, 8, past));
  CHECK(handle.has_value());
  if (!handle)
    return;

  auto event =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(event.has_value());
  if (event) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->status() == StatusCode::deadline_exceeded);
  }

  CHECK(engine.value()->shutdown(std::chrono::milliseconds(100)).has_value());
}

void test_slow_reader_overflow() {
  RawLimits raw = test_limits();
  raw.mailbox_tokens = 1; // one-token mailbox
  auto engine = build_engine(raw, std::make_shared<SteadyClock>(),
                             std::make_unique<DeterministicStepSource>(2));
  CHECK(engine.has_value());
  if (!engine)
    return;

  auto handle = engine.value()->submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle)
    return;

  // Let the owner emit the prefill token and overflow the second before the
  // reader drains the mailbox, so the slow-reader path is deterministic.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  auto first =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(first.has_value());
  if (first)
    CHECK(std::holds_alternative<TokenEvent>(first.value()));

  // The second token cannot fit the one-token mailbox; the slow reader is
  // terminated visibly.
  auto terminal =
      engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(terminal.has_value());
  if (terminal) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&terminal.value());
    CHECK(end != nullptr);
    if (end) {
      CHECK(end->reason() == EndReason::slow_reader);
      CHECK(end->status() == StatusCode::backpressure);
    }
  }

  CHECK(engine.value()->shutdown(std::chrono::milliseconds(100)).has_value());
}

// Admission-order normalization: external IDs are process-wide, so two fresh
// engines replaying the same script see different raw IDs. The trace records
// the ordinal assigned at admission instead.
using IdOrdinal = std::map<edgellm::RequestId, int>;

std::string ordinal_label(const IdOrdinal &order, edgellm::RequestId id) {
  const auto it = order.find(id);
  return it == order.end() ? std::string("?") : std::to_string(it->second);
}

std::string describe(const Event &event, const IdOrdinal &order) {
  if (const TokenEvent *token = std::get_if<TokenEvent>(&event)) {
    return "tok " + ordinal_label(order, token->id) + " " +
           std::to_string(token->token) + " " + std::to_string(token->position);
  }
  const TerminalEvent &end = std::get<TerminalEvent>(event);
  return "term " + ordinal_label(order, end.id()) + " " +
         std::to_string(static_cast<int>(end.reason()));
}

// Runs a fixed script against a fresh engine and returns the ordered event
// trace plus final resource counts. Virtual time is injected, each step is
// released at a barrier, and every wake crosses the same notifier the real
// clock and step source use, so two runs must normalize identically.
std::vector<std::string> run_replay_script() {
  std::vector<std::string> trace;
  IdOrdinal order;
  int next_ordinal = 0;
  auto clock = std::make_shared<ManualClock>();
  auto source = std::make_unique<ReleasableStepSource>();
  ReleasableStepSource *src = source.get();
  auto engine = build_engine(test_limits(), clock, std::move(source));
  if (!engine)
    return trace;
  Engine &eng = *engine.value();

  auto drain = [&](RequestHandle &handle) {
    while (true) {
      auto event = eng.poll(handle, std::chrono::milliseconds(250));
      if (!event)
        return;
      trace.push_back(describe(event.value(), order));
    }
  };

  // A: one token, then EOS.
  auto ha = eng.submit(make_spec({1, 2}, 2));
  if (!ha)
    return trace;
  order[ha.value().id()] = ++next_ordinal;
  auto ta1 = src->wait_ticket(std::chrono::milliseconds(300));
  if (ta1)
    src->release(token_result(*ta1, 50));
  auto ta2 = src->wait_ticket(std::chrono::milliseconds(300));
  if (ta2)
    src->release(finished_result(*ta2, EndReason::eos));
  drain(ha.value());

  // B: expires when virtual time advances past its deadline.
  const Deadline base = clock->now();
  auto hb =
      eng.submit(make_spec({3}, 2, base + std::chrono::milliseconds(100)));
  if (!hb)
    return trace;
  order[hb.value().id()] = ++next_ordinal;
  auto tb = src->wait_ticket(std::chrono::milliseconds(300));
  if (tb) {
    (void)EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300));
    clock->advance(std::chrono::milliseconds(150));
  }
  drain(hb.value());
  // The expired request keeps its lease until a real fence resolves it.
  if (tb)
    src->release(finished_result(*tb, EndReason::max_tokens));

  // C: reaches max_tokens.
  auto hc = eng.submit(make_spec({4, 5}, 1));
  if (!hc)
    return trace;
  order[hc.value().id()] = ++next_ordinal;
  auto tc = src->wait_ticket(std::chrono::milliseconds(300));
  if (tc)
    src->release(finished_result(*tc, EndReason::max_tokens));
  drain(hc.value());

  const EngineAccess::Residency before_release = EngineAccess::residency(eng);
  trace.push_back("res " + std::to_string(before_release.live_slots) + " " +
                  std::to_string(before_release.outstanding_clients) + " " +
                  std::to_string(before_release.queued_count) + " " +
                  std::to_string(before_release.queued_bytes));

  ha.value().reset();
  hb.value().reset();
  hc.value().reset();
  (void)wait_for_residency(
      eng, [](const EngineAccess::Residency &r) { return r.live_slots == 0; },
      std::chrono::milliseconds(300));
  const EngineAccess::Residency after_release = EngineAccess::residency(eng);
  trace.push_back("final " + std::to_string(after_release.live_slots) + " " +
                  std::to_string(after_release.outstanding_clients) + " " +
                  std::to_string(after_release.queued_count) + " " +
                  std::to_string(after_release.queued_bytes));

  (void)eng.shutdown(std::chrono::milliseconds(1000));
  return trace;
}

void test_deterministic_replay() {
  const std::vector<std::string> first = run_replay_script();
  const std::vector<std::string> second = run_replay_script();
  if (std::getenv("EDGELLM_M2_DUMP_REPLAY") != nullptr) {
    auto dump = [](const char *label, const std::vector<std::string> &trace) {
      std::printf("%s", label);
      for (const std::string &line : trace) {
        std::printf("|%s", line.c_str());
      }
      std::printf("\n");
    };
    dump("replay-a", first);
    dump("replay-b", second);
  }
  CHECK(first.size() > 0);
  CHECK(first == second);
}

const char *phase_name(edgellm::Phase phase) {
  using edgellm::Phase;
  switch (phase) {
  case Phase::Free:
    return "Free";
  case Phase::Queued:
    return "Queued";
  case Phase::Runnable:
    return "Runnable";
  case Phase::InFlight:
    return "InFlight";
  case Phase::Draining:
    return "Draining";
  case Phase::Preempted:
    return "Preempted";
  case Phase::Finished:
    return "Finished";
  case Phase::Cancelled:
    return "Cancelled";
  case Phase::Failed:
    return "Failed";
  }
  return "?";
}

const char *action_name(edgellm::ActionKind action) {
  using edgellm::ActionKind;
  switch (action) {
  case ActionKind::Admit:
    return "Admit";
  case ActionKind::ZeroOutput:
    return "ZeroOutput";
  case ActionKind::Dispatch:
    return "Dispatch";
  case ActionKind::Preempt:
    return "Preempt";
  case ActionKind::Retry:
    return "Retry";
  case ActionKind::ControlCommit:
    return "ControlCommit";
  case ActionKind::Replay:
    return "Replay";
  case ActionKind::Progress:
    return "Progress";
  case ActionKind::LastStep:
    return "LastStep";
  case ActionKind::Error:
    return "Error";
  case ActionKind::Overflow:
    return "Overflow";
  case ActionKind::Fence:
    return "Fence";
  case ActionKind::Cancel:
    return "Cancel";
  case ActionKind::Detach:
    return "Detach";
  case ActionKind::Shutdown:
    return "Shutdown";
  case ActionKind::Deadline:
    return "Deadline";
  case ActionKind::Quarantine:
    return "Quarantine";
  case ActionKind::TeardownVerified:
    return "TeardownVerified";
  }
  return "?";
}

std::string describe_transition(const edgellm::TransitionRecord &record,
                                const IdOrdinal &order) {
  return "tr " + ordinal_label(order, record.id) + " " +
         phase_name(record.from) + " " + action_name(record.action) + " " +
         phase_name(record.to);
}

struct SeededRequest {
  std::vector<TokenId> prompt;
  std::uint32_t max_new = 1;
  std::uint32_t outcome = 0; // 0 complete, 1 cancel, 2 expire
  std::uint64_t deadline_ms = 100;
};

// The seed determines every request's prompt, length, outcome and deadline.
// Execution is sequential and barrier-driven, so the normalized trace must be
// identical across fresh engines.
std::vector<SeededRequest> seed_request_script(std::uint64_t seed, int count) {
  std::mt19937_64 rng(seed);
  std::vector<SeededRequest> script;
  for (int i = 0; i < count; ++i) {
    SeededRequest request;
    const std::uint32_t length = 1 + static_cast<std::uint32_t>(rng() % 3);
    for (std::uint32_t j = 0; j < length; ++j) {
      request.prompt.push_back(static_cast<TokenId>(1 + rng() % 200));
    }
    request.max_new = 1 + static_cast<std::uint32_t>(rng() % 3);
    request.outcome = static_cast<std::uint32_t>(rng() % 3);
    request.deadline_ms = 50 + rng() % 200;
    script.push_back(std::move(request));
  }
  return script;
}

std::vector<std::string> run_seeded_replay(std::uint64_t seed) {
  std::vector<std::string> trace;
  IdOrdinal order;
  int next_ordinal = 0;
  const std::vector<SeededRequest> script = seed_request_script(seed, 4);

  trace.push_back("seed " + std::to_string(seed));
  for (const SeededRequest &request : script) {
    std::string action = "action prompt=";
    for (TokenId token : request.prompt) {
      action += std::to_string(token) + ",";
    }
    action += " max=" + std::to_string(request.max_new) +
              " outcome=" + std::to_string(request.outcome) +
              " deadline_ms=" + std::to_string(request.deadline_ms);
    trace.push_back(action);
  }

  auto clock = std::make_shared<ManualClock>();
  auto source = std::make_unique<ReleasableStepSource>();
  ReleasableStepSource *src = source.get();
  auto engine = build_engine(test_limits(), clock, std::move(source));
  if (!engine)
    return trace;
  Engine &eng = *engine.value();
  EngineAccess::set_record_transitions(eng, true);

  for (const SeededRequest &request : script) {
    Deadline deadline = Deadline::max();
    if (request.outcome == 2) {
      deadline = clock->now() + std::chrono::milliseconds(request.deadline_ms);
    }
    auto handle =
        eng.submit(make_spec(request.prompt, request.max_new, deadline));
    CHECK(handle.has_value());
    if (!handle)
      return trace;
    const edgellm::RequestId id = handle.value().id();
    order[id] = ++next_ordinal;
    trace.push_back("admit #" + std::to_string(next_ordinal));

    auto ticket = src->wait_ticket(std::chrono::milliseconds(500));
    CHECK(ticket.has_value());
    if (!ticket)
      return trace;

    if (request.outcome == 0) {
      for (std::uint32_t step = 1; step <= request.max_new; ++step) {
        StepResult result = token_result(
            *ticket, static_cast<TokenId>(500 + next_ordinal * 10 + step));
        if (step == request.max_new) {
          result.finished = true;
          result.finish_reason = EndReason::max_tokens;
        }
        src->release(result);
        if (step < request.max_new) {
          ticket = src->wait_ticket(std::chrono::milliseconds(500));
          CHECK(ticket.has_value());
          if (!ticket)
            return trace;
        }
      }
    } else if (request.outcome == 1) {
      eng.cancel(id);
      eng.cancel(id);
    } else {
      clock->advance(std::chrono::milliseconds(request.deadline_ms + 50));
    }

    std::size_t terminals = 0;
    while (true) {
      auto event = eng.poll(handle.value(), std::chrono::milliseconds(500));
      CHECK(event.has_value());
      if (!event)
        break;
      trace.push_back(describe(event.value(), order));
      if (std::holds_alternative<TerminalEvent>(event.value())) {
        ++terminals;
        break;
      }
    }
    CHECK(terminals == 1);

    // A control-terminated request keeps its lease until a real fence.
    if (request.outcome != 0) {
      src->release(finished_result(*ticket, EndReason::max_tokens));
    }
    CHECK(wait_for_residency(
        eng,
        [](const EngineAccess::Residency &r) {
          return r.outstanding_leases == 0;
        },
        std::chrono::milliseconds(500)));
    handle.value().reset();
    CHECK(wait_for_residency(
        eng, [](const EngineAccess::Residency &r) { return r.live_slots == 0; },
        std::chrono::milliseconds(500)));
  }

  const EngineAccess::Residency final_counts = EngineAccess::residency(eng);
  trace.push_back("final " + std::to_string(final_counts.live_slots) + " " +
                  std::to_string(final_counts.outstanding_clients) + " " +
                  std::to_string(final_counts.outstanding_leases) + " " +
                  std::to_string(final_counts.queued_count) + " " +
                  std::to_string(final_counts.queued_bytes));
  CHECK(final_counts.live_slots == 0);
  CHECK(final_counts.outstanding_clients == 0);
  CHECK(final_counts.outstanding_leases == 0);
  CHECK(final_counts.queued_count == 0);
  CHECK(final_counts.queued_bytes == 0);

  for (const edgellm::TransitionRecord &record :
       EngineAccess::take_transitions(eng)) {
    trace.push_back(describe_transition(record, order));
  }

  CHECK(eng.shutdown(std::chrono::milliseconds(1000)).has_value());
  return trace;
}

void test_seeded_replay() {
  constexpr std::uint64_t kSeed = 0x5eed2026ULL;
  const std::vector<std::string> first = run_seeded_replay(kSeed);
  const std::vector<std::string> second = run_seeded_replay(kSeed);
  if (std::getenv("EDGELLM_M2_DUMP_REPLAY") != nullptr) {
    auto dump = [](const char *label, const std::vector<std::string> &trace) {
      std::printf("%s", label);
      for (const std::string &line : trace) {
        std::printf("|%s", line.c_str());
      }
      std::printf("\n");
    };
    dump("seeded-a", first);
    dump("seeded-b", second);
  }
  CHECK(first.size() > 0);
  CHECK(first == second);
}

void test_submit_cancel_race() {
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::make_unique<DeterministicStepSource>(2));
  CHECK(engine.has_value());
  if (!engine)
    return;

  constexpr int kThreads = 4;
  constexpr int kPerThread = 8;
  std::atomic<int> accepted{0};
  std::atomic<int> terminals{0};
  std::atomic<int> poll_timeouts{0};
  std::atomic<int> poll_errors{0};
  std::vector<std::thread> threads;

  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < kPerThread; ++i) {
        auto handle = engine.value()->submit(make_spec({1, 2}, 2));
        if (!handle)
          continue;
        ++accepted;
        const edgellm::RequestId id = handle.value().id();
        if ((t + i) % 3 == 0) {
          engine.value()->cancel(id);
        }
        while (true) {
          auto event = engine.value()->poll(handle.value(),
                                            std::chrono::milliseconds(200));
          if (!event) {
            if (event.error().code() == StatusCode::timeout) {
              ++poll_timeouts;
            } else {
              ++poll_errors;
            }
            break;
          }
          if (std::holds_alternative<TerminalEvent>(event.value())) {
            ++terminals;
            break;
          }
        }
      }
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }
  CHECK(engine.value()->shutdown(std::chrono::milliseconds(1000)).has_value());
  if (terminals.load() != accepted.load()) {
    const EngineAccess::Residency residency =
        EngineAccess::residency(*engine.value());
    std::fprintf(stderr,
                 "race: accepted=%d terminals=%d timeouts=%d errors=%d "
                 "live=%u clients=%u leases=%u queued=%zu\n",
                 accepted.load(), terminals.load(), poll_timeouts.load(),
                 poll_errors.load(), residency.live_slots,
                 residency.outstanding_clients, residency.outstanding_leases,
                 residency.queued_count);
  }
  CHECK(accepted.load() == kThreads * kPerThread);
  CHECK(terminals.load() == accepted.load());
}

void test_blocked_poll_shutdown() {
  auto source = std::make_unique<ReleasableStepSource>();
  ReleasableStepSource *src = source.get();
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;

  auto handle = engine.value()->submit(make_spec({1, 2}, 4));
  CHECK(handle.has_value());
  if (!handle)
    return;

  // A reader blocked in poll wakes on shutdown with a shutdown terminal.
  std::optional<edgellm::Event> observed;
  std::thread reader([&] {
    auto result = engine.value()->poll(handle.value(), std::chrono::seconds(5));
    if (result)
      observed = std::move(result.value());
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(20));

  // The fence is still outstanding, so the first shutdown reports timeout and
  // keeps the owner (and its lease) alive.
  auto first = engine.value()->shutdown(std::chrono::milliseconds(100));
  CHECK(!first.has_value());
  if (!first)
    CHECK(first.error().code() == StatusCode::timeout);

  reader.join();
  CHECK(observed.has_value());
  if (observed) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&*observed);
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::shutdown);
  }

  // A submit after closure is rejected with cancelled.
  auto post = engine.value()->submit(make_spec({1, 2}, 1));
  CHECK(!post.has_value());
  if (!post)
    CHECK(post.error().code() == StatusCode::cancelled);

  // Release the fence; the retry drains the lease and succeeds, and a repeat
  // observes the same success.
  auto ticket = src->ticket();
  CHECK(ticket.has_value());
  if (ticket) {
    StepResult result;
    result.key = ticket->key;
    result.epoch = ticket->epoch;
    result.processed_count = ticket->query_count;
    result.finished = true;
    result.finish_reason = EndReason::max_tokens;
    src->release(result);
  }

  CHECK(engine.value()->shutdown(std::chrono::milliseconds(1000)).has_value());
  CHECK(engine.value()->shutdown(std::chrono::milliseconds(100)).has_value());
}

// Regression for the acceptance review: dropping the last reader reference of
// a terminal request must wake an idle owner so the only slot is recycled,
// with no submit, cancel or shutdown in the meantime.
void test_idle_release_recycles_last_slot() {
  RawLimits raw = test_limits();
  raw.slots = 1;
  raw.ingress_count = 1;
  raw.mailbox_tokens = 1;
  auto engine = build_engine(raw, std::make_shared<SteadyClock>(),
                             std::make_unique<DeterministicStepSource>(1));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();

  auto handle = eng.submit(make_spec({1, 2}, 1));
  CHECK(handle.has_value());
  if (!handle)
    return;
  const edgellm::RequestId retired_id = handle.value().id();

  auto token = eng.poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(token.has_value());
  if (token)
    CHECK(std::holds_alternative<TokenEvent>(token.value()));
  auto terminal = eng.poll(handle.value(), std::chrono::milliseconds(100));
  CHECK(terminal.has_value());
  if (terminal)
    CHECK(std::holds_alternative<TerminalEvent>(terminal.value()));

  // The owner is parked and the finished slot is still charged to the reader.
  CHECK(EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300)));
  CHECK(EngineAccess::residency(eng).live_slots == 1);
  CHECK(EngineAccess::residency(eng).outstanding_clients == 1);

  // Drop the last reference. Nothing else is issued; the release alone must
  // wake the owner and make the slot free again.
  handle.value().reset();
  CHECK(wait_for_residency(
      eng, [](const EngineAccess::Residency &r) { return r.live_slots == 0; },
      std::chrono::milliseconds(300)));

  auto replacement = eng.submit(make_spec({3}, 1));
  CHECK(replacement.has_value());
  if (!replacement)
    return;

  // A retired external ID must not reach its successor.
  eng.cancel(retired_id);
  auto replacement_token =
      eng.poll(replacement.value(), std::chrono::milliseconds(100));
  CHECK(replacement_token.has_value());
  if (replacement_token)
    CHECK(std::holds_alternative<TokenEvent>(replacement_token.value()));
  auto replacement_terminal =
      eng.poll(replacement.value(), std::chrono::milliseconds(100));
  CHECK(replacement_terminal.has_value());
  if (replacement_terminal)
    CHECK(std::holds_alternative<TerminalEvent>(replacement_terminal.value()));

  CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());
}

// Both release orders must recycle, and neither may free the slot while a
// reference remains.
void test_idle_release_orders_recycle() {
  // Reader-first: drop the client, then deliver the delayed fence.
  {
    auto source = std::make_unique<ReleasableStepSource>();
    ReleasableStepSource *src = source.get();
    RawLimits raw = test_limits();
    raw.slots = 1;
    raw.ingress_count = 1;
    raw.mailbox_tokens = 1;
    auto engine =
        build_engine(raw, std::make_shared<SteadyClock>(), std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    auto handle = eng.submit(make_spec({1, 2}, 4));
    CHECK(handle.has_value());
    if (!handle)
      return;
    const edgellm::RequestId retired_id = handle.value().id();
    auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(ticket.has_value());
    CHECK(EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300)));

    // Reader release first. The lease is still outstanding, so the slot stays
    // charged and a replacement cannot be admitted.
    handle.value().reset();
    auto blocked = eng.submit(make_spec({3}, 1));
    CHECK(!blocked.has_value());
    if (!blocked)
      CHECK(blocked.error().code() == StatusCode::resource_exhausted);
    CHECK(EngineAccess::residency(eng).live_slots == 1);
    CHECK(EngineAccess::residency(eng).outstanding_leases == 1);

    // The delayed fence wakes the idle owner, releases the lease and recycles.
    if (ticket)
      src->release(finished_result(*ticket, EndReason::max_tokens));
    CHECK(wait_for_residency(
        eng, [](const EngineAccess::Residency &r) { return r.live_slots == 0; },
        std::chrono::milliseconds(300)));

    auto replacement = eng.submit(make_spec({3}, 1));
    CHECK(replacement.has_value());
    if (!replacement)
      return;
    eng.cancel(retired_id);
    auto next_ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(next_ticket.has_value());
    if (next_ticket)
      src->release(finished_result(*next_ticket, EndReason::max_tokens));
    auto replacement_terminal =
        eng.poll(replacement.value(), std::chrono::milliseconds(300));
    CHECK(replacement_terminal.has_value());
    if (replacement_terminal)
      CHECK(
          std::holds_alternative<TerminalEvent>(replacement_terminal.value()));
    CHECK(eng.shutdown(std::chrono::milliseconds(300)).has_value());
  }

  // Fence-first: the lease drains while the reader still holds the handle.
  {
    auto source = std::make_unique<ReleasableStepSource>();
    ReleasableStepSource *src = source.get();
    RawLimits raw = test_limits();
    raw.slots = 1;
    raw.ingress_count = 1;
    raw.mailbox_tokens = 1;
    auto engine =
        build_engine(raw, std::make_shared<SteadyClock>(), std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    auto handle = eng.submit(make_spec({1, 2}, 4));
    CHECK(handle.has_value());
    if (!handle)
      return;
    const edgellm::RequestId retired_id = handle.value().id();
    auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(ticket.has_value());
    CHECK(EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300)));

    if (ticket)
      src->release(finished_result(*ticket, EndReason::max_tokens));
    CHECK(wait_for_residency(
        eng,
        [](const EngineAccess::Residency &r) {
          return r.outstanding_leases == 0;
        },
        std::chrono::milliseconds(300)));
    // The lease is gone but the client reference still owns the slot.
    CHECK(EngineAccess::residency(eng).live_slots == 1);
    CHECK(EngineAccess::residency(eng).outstanding_clients == 1);
    auto blocked = eng.submit(make_spec({3}, 1));
    CHECK(!blocked.has_value());
    if (!blocked)
      CHECK(blocked.error().code() == StatusCode::resource_exhausted);

    // Dropping the last reference now wakes the idle owner and recycles.
    handle.value().reset();
    CHECK(wait_for_residency(
        eng, [](const EngineAccess::Residency &r) { return r.live_slots == 0; },
        std::chrono::milliseconds(300)));

    auto replacement = eng.submit(make_spec({3}, 1));
    CHECK(replacement.has_value());
    if (!replacement)
      return;
    eng.cancel(retired_id);
    auto next_ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(next_ticket.has_value());
    if (next_ticket)
      src->release(finished_result(*next_ticket, EndReason::max_tokens));
    auto replacement_terminal =
        eng.poll(replacement.value(), std::chrono::milliseconds(300));
    CHECK(replacement_terminal.has_value());
    if (replacement_terminal)
      CHECK(
          std::holds_alternative<TerminalEvent>(replacement_terminal.value()));
    CHECK(eng.shutdown(std::chrono::milliseconds(300)).has_value());
  }
}

// Regression for the acceptance review: an asynchronous completion must wake
// an idle owner, and a completion that loses to a cancel or deadline must not
// emit a late token or a second terminal.
void test_delayed_eos_wakes_idle_owner() {
  // Completion published after the owner has parked in its wait.
  {
    auto source = std::make_unique<ReleasableStepSource>();
    ReleasableStepSource *src = source.get();
    auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                               std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    auto handle = eng.submit(make_spec({1, 2}, 4));
    CHECK(handle.has_value());
    if (!handle)
      return;
    auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(ticket.has_value());
    CHECK(EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300)));

    if (ticket)
      src->release(finished_result(*ticket, EndReason::eos));
    auto event = eng.poll(handle.value(), std::chrono::milliseconds(250));
    CHECK(event.has_value());
    if (event) {
      const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
      CHECK(end != nullptr);
      if (end)
        CHECK(end->reason() == EndReason::eos);
    }
    auto again = eng.poll(handle.value(), std::chrono::milliseconds(10));
    CHECK(!again.has_value());
    if (!again)
      CHECK(again.error().code() == StatusCode::invalid_argument);
    CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());
  }

  // Completion published immediately after dispatch, before the owner parks.
  {
    auto source = std::make_unique<ReleasableStepSource>();
    ReleasableStepSource *src = source.get();
    auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                               std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    auto handle = eng.submit(make_spec({1, 2}, 4));
    CHECK(handle.has_value());
    if (!handle)
      return;
    auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(ticket.has_value());
    if (ticket)
      src->release(finished_result(*ticket, EndReason::eos));
    auto event = eng.poll(handle.value(), std::chrono::milliseconds(250));
    CHECK(event.has_value());
    if (event)
      CHECK(std::get_if<TerminalEvent>(&event.value()) != nullptr);
    CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());
  }

  // Cancel wins before the fence.
  {
    auto source = std::make_unique<ReleasableStepSource>();
    ReleasableStepSource *src = source.get();
    auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                               std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    auto handle = eng.submit(make_spec({1, 2}, 4));
    CHECK(handle.has_value());
    if (!handle)
      return;
    const edgellm::RequestId id = handle.value().id();
    auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(ticket.has_value());
    CHECK(EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300)));

    eng.cancel(id);
    eng.cancel(id); // duplicate cancellation stays bounded
    auto event = eng.poll(handle.value(), std::chrono::milliseconds(250));
    CHECK(event.has_value());
    if (event) {
      const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
      CHECK(end != nullptr);
      if (end)
        CHECK(end->status() == StatusCode::cancelled);
    }

    // The late token completion releases the lease without publishing.
    if (ticket)
      src->release(token_result(*ticket, 77));
    CHECK(wait_for_residency(
        eng,
        [](const EngineAccess::Residency &r) {
          return r.outstanding_leases == 0;
        },
        std::chrono::milliseconds(300)));
    auto late = eng.poll(handle.value(), std::chrono::milliseconds(10));
    CHECK(!late.has_value());
    if (!late)
      CHECK(late.error().code() == StatusCode::invalid_argument);
    CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());
  }

  // Deadline wins on an injected clock before the fence.
  {
    auto source = std::make_unique<ReleasableStepSource>();
    ReleasableStepSource *src = source.get();
    auto clock = std::make_shared<ManualClock>();
    const Deadline deadline = clock->now() + std::chrono::milliseconds(50);
    auto engine = build_engine(test_limits(), clock, std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    auto handle = eng.submit(make_spec({1, 2}, 4, deadline));
    CHECK(handle.has_value());
    if (!handle)
      return;
    auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
    CHECK(ticket.has_value());
    CHECK(EngineAccess::wait_owner_idle(eng, std::chrono::milliseconds(300)));

    clock->advance(std::chrono::milliseconds(60));
    auto event = eng.poll(handle.value(), std::chrono::milliseconds(250));
    CHECK(event.has_value());
    if (event) {
      const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
      CHECK(end != nullptr);
      if (end)
        CHECK(end->reason() == EndReason::deadline);
    }

    if (ticket)
      src->release(token_result(*ticket, 78));
    CHECK(wait_for_residency(
        eng,
        [](const EngineAccess::Residency &r) {
          return r.outstanding_leases == 0;
        },
        std::chrono::milliseconds(300)));
    auto late = eng.poll(handle.value(), std::chrono::milliseconds(10));
    CHECK(!late.has_value());
    if (!late)
      CHECK(late.error().code() == StatusCode::invalid_argument);
    CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());
  }
}

// A handle may outlive the engine. Its wake reference is weak, so dropping it
// after the owner is gone must not touch freed state.
void test_handle_outlives_engine() {
  std::optional<RequestHandle> survivor;
  {
    auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                               std::make_unique<DeterministicStepSource>(2));
    CHECK(engine.has_value());
    if (!engine)
      return;
    auto handle = engine.value()->submit(make_spec({1, 2}, 2));
    CHECK(handle.has_value());
    if (!handle)
      return;
    survivor = std::move(handle.value());
    CHECK(engine.value()->shutdown(std::chrono::milliseconds(100)).has_value());
  }
  survivor.reset();
  survivor.reset();
}

// Review regression: a control that wins while the first dispatch is still
// outstanding must suppress the queued completion. The completion may only
// resolve the lease; it must not emit a token or replace the terminal.
void test_control_wins_over_queued_completion() {
  for (const bool cancel_case : {true, false}) {
    RawLimits raw = test_limits();
    raw.slots = 3;
    raw.ingress_count = 2;
    raw.ingress_bytes = 12;
    raw.mailbox_tokens = 1;
    auto source = std::make_unique<ControlledStepSource>();
    ControlledStepSource *src = source.get();
    auto clock = std::make_shared<ManualClock>();
    const Deadline base = clock->now();
    auto engine = build_engine(raw, clock, std::move(source));
    CHECK(engine.has_value());
    if (!engine)
      return;
    Engine &eng = *engine.value();

    const Deadline a_deadline =
        cancel_case ? Deadline::max() : base + std::chrono::milliseconds(100);
    auto ha = eng.submit(make_spec({1, 2}, 4, a_deadline));
    CHECK(ha.has_value());
    if (!ha)
      return;
    const edgellm::RequestId id_a = ha.value().id();
    CHECK(src->wait_entered(std::chrono::milliseconds(300)));
    auto ticket_a = src->ticket_for(0);
    CHECK(ticket_a.has_value());

    // Two more admissions fill ingress. They stay queued or runnable behind
    // A's single outstanding command.
    auto hb =
        eng.submit(make_spec({3}, 2, base + std::chrono::milliseconds(200)));
    auto hc =
        eng.submit(make_spec({4, 5}, 2, base + std::chrono::milliseconds(300)));
    CHECK(hb.has_value());
    CHECK(hc.has_value());
    if (!hb || !hc)
      return;
    const EngineAccess::Residency blocked = EngineAccess::residency(eng);
    CHECK(blocked.outstanding_leases == 1);
    CHECK(blocked.queued_count == 2);

    // The control wins before the completion is published.
    if (cancel_case) {
      eng.cancel(id_a);
      eng.cancel(id_a);
    } else {
      clock->advance(std::chrono::milliseconds(150));
    }
    if (ticket_a) {
      src->release(terminal_token_result(*ticket_a, 41));
    }
    src->unblock();

    auto event = eng.poll(ha.value(), std::chrono::milliseconds(250));
    CHECK(event.has_value());
    if (event) {
      const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
      CHECK(end != nullptr); // no late token ahead of the terminal
      if (end) {
        CHECK(end->reason() ==
              (cancel_case ? EndReason::cancelled : EndReason::deadline));
      }
    }
    auto after = eng.poll(ha.value(), std::chrono::milliseconds(10));
    CHECK(!after.has_value());
    if (!after)
      CHECK(after.error().code() == StatusCode::invalid_argument);

    // Controls progressed while B and C waited, and the engine never held
    // more than one device lease.
    CHECK(EngineAccess::residency(eng).outstanding_leases <= 1);

    // Finish B and C in dispatch order, then shut down.
    for (std::pair<std::uint32_t, Result<RequestHandle> *> item :
         {std::pair<std::uint32_t, Result<RequestHandle> *>{1, &hb},
          std::pair<std::uint32_t, Result<RequestHandle> *>{2, &hc}}) {
      auto ticket =
          src->wait_ticket_after(item.first, 0, std::chrono::milliseconds(500));
      CHECK(ticket.has_value());
      if (ticket) {
        src->release(finished_result(*ticket, EndReason::max_tokens));
      }
      auto terminal =
          eng.poll(item.second->value(), std::chrono::milliseconds(500));
      CHECK(terminal.has_value());
      if (terminal)
        CHECK(std::holds_alternative<TerminalEvent>(terminal.value()));
    }
    CHECK(eng.shutdown(std::chrono::milliseconds(500)).has_value());
  }
}

// Review regression: request IDs are process-wide, so a retired ID from a
// destroyed engine cannot cancel a request in a new engine.
void test_retired_id_cannot_cancel_new_engine() {
  edgellm::RequestId old_id = 0;
  {
    auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                               std::make_unique<DeterministicStepSource>(1));
    CHECK(engine.has_value());
    if (!engine)
      return;
    auto handle = engine.value()->submit(make_spec({1, 2}, 1));
    CHECK(handle.has_value());
    if (!handle)
      return;
    old_id = handle.value().id();
    (void)engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
    (void)engine.value()->poll(handle.value(), std::chrono::milliseconds(100));
    handle.value().reset();
    (void)wait_for_residency(
        *engine.value(),
        [](const EngineAccess::Residency &r) { return r.live_slots == 0; },
        std::chrono::milliseconds(300));
    CHECK(engine.value()->shutdown(std::chrono::milliseconds(100)).has_value());
  }

  auto source = std::make_unique<ReleasableStepSource>();
  ReleasableStepSource *src = source.get();
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();

  auto handle = eng.submit(make_spec({3, 4}, 4));
  CHECK(handle.has_value());
  if (!handle)
    return;
  const edgellm::RequestId new_id = handle.value().id();
  CHECK(new_id != old_id);
  auto ticket = src->wait_ticket(std::chrono::milliseconds(300));
  CHECK(ticket.has_value());

  eng.cancel(old_id);

  if (ticket)
    src->release(finished_result(*ticket, EndReason::max_tokens));
  auto event = eng.poll(handle.value(), std::chrono::milliseconds(250));
  CHECK(event.has_value());
  if (event) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::max_tokens);
  }
  CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());
}

// Acceptance 1: one controlled scenario that saturates ingress and a
// one-token mailbox, duplicates a cancellation, advances a second request's
// deadline, delays a fence, and wakes a blocked shutdown poller while an
// outstanding lease preserves the timeout-and-retry path. Exactly one device
// command is outstanding at a time; B and C wait without blocking controls.
void test_saturated_channels_single_terminal() {
  RawLimits raw = test_limits();
  raw.slots = 3;
  raw.ingress_count = 2;
  raw.ingress_bytes = 12;
  raw.mailbox_tokens = 1;
  auto source = std::make_unique<ControlledStepSource>();
  ControlledStepSource *src = source.get();
  auto clock = std::make_shared<ManualClock>();
  const Deadline base = clock->now();
  auto engine = build_engine(raw, clock, std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();

  // A occupies slot 0 while the owner is parked inside the first dispatch.
  auto ha = eng.submit(make_spec({1, 2}, 4));
  CHECK(ha.has_value());
  if (!ha)
    return;
  const edgellm::RequestId id_a = ha.value().id();
  CHECK(src->wait_entered(std::chrono::milliseconds(300)));
  auto ticket_a_1 = src->ticket_for(0);
  CHECK(ticket_a_1.has_value());

  // B and C fill ingress to both its count and byte cap (4 + 8 = 12 bytes).
  auto hb =
      eng.submit(make_spec({3}, 4, base + std::chrono::milliseconds(100)));
  auto hc =
      eng.submit(make_spec({4, 5}, 4, base + std::chrono::milliseconds(300)));
  CHECK(hb.has_value());
  CHECK(hc.has_value());
  if (!hb || !hc)
    return;
  const EngineAccess::Residency saturated = EngineAccess::residency(eng);
  CHECK(saturated.queued_count == 2);
  CHECK(saturated.queued_count == raw.ingress_count);
  CHECK(saturated.queued_bytes == 12);
  CHECK(saturated.queued_bytes == raw.ingress_bytes);

  // The saturated ingress rejects without exposing an ID.
  auto hd = eng.submit(make_spec({6}, 1));
  CHECK(!hd.has_value());
  if (!hd)
    CHECK(hd.error().code() == StatusCode::backpressure);

  src->unblock();
  // Admission still progresses while A's command is outstanding, but only one
  // command may be leased at a time.
  CHECK(wait_for_residency(
      eng,
      [](const EngineAccess::Residency &r) {
        return r.queued_count == 0 && r.outstanding_leases == 1;
      },
      std::chrono::milliseconds(500)));

  if (std::getenv("EDGELLM_M2_DUMP_WATERMARKS") != nullptr) {
    const EngineAccess::Residency peak = EngineAccess::residency(eng);
    std::printf("watermarks slots_cap=%u ingress_count_cap=%u "
                "ingress_bytes_cap=%llu queued_count_peak=%zu "
                "queued_bytes_peak=%llu mailbox_tokens_cap=%u "
                "leases_peak=%u single_outstanding=1 accepted=3 "
                "terminals_per_id=1\n",
                raw.slots, raw.ingress_count,
                static_cast<unsigned long long>(raw.ingress_bytes),
                saturated.queued_count,
                static_cast<unsigned long long>(saturated.queued_bytes),
                raw.mailbox_tokens, peak.outstanding_leases);
  }

  // Fill A's one-token mailbox, then cancel twice. The queued token remains
  // readable ahead of exactly one terminal because the terminal cell is
  // independent of the ring.
  if (!ticket_a_1)
    return;
  src->release(token_result(*ticket_a_1, 40));
  auto ticket_a_2 = src->wait_ticket_after(0, ticket_a_1->epoch,
                                           std::chrono::milliseconds(300));
  CHECK(ticket_a_2.has_value());
  eng.cancel(id_a);
  eng.cancel(id_a);

  auto token_a = eng.poll(ha.value(), std::chrono::milliseconds(250));
  CHECK(token_a.has_value());
  if (token_a) {
    const TokenEvent *token = std::get_if<TokenEvent>(&token_a.value());
    CHECK(token != nullptr);
    if (token)
      CHECK(token->token == 40);
  }
  auto terminal_a = eng.poll(ha.value(), std::chrono::milliseconds(250));
  CHECK(terminal_a.has_value());
  if (terminal_a) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&terminal_a.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::cancelled);
  }

  // The delayed fence resolves A's Draining lease; only then may B dispatch.
  if (ticket_a_2)
    src->release(finished_result(*ticket_a_2, EndReason::max_tokens));
  auto ticket_b = src->wait_ticket_after(1, 0, std::chrono::milliseconds(500));
  CHECK(ticket_b.has_value());

  // Advancing virtual time expires B; C's later deadline stays live.
  clock->advance(std::chrono::milliseconds(150));
  auto terminal_b = eng.poll(hb.value(), std::chrono::milliseconds(250));
  CHECK(terminal_b.has_value());
  if (terminal_b) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&terminal_b.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::deadline);
  }

  // B's delayed fence releases the single outstanding command; C dispatches.
  if (ticket_b)
    src->release(finished_result(*ticket_b, EndReason::max_tokens));
  auto ticket_c = src->wait_ticket_after(2, 0, std::chrono::milliseconds(500));
  CHECK(ticket_c.has_value());

  // A blocked poller on C wakes on shutdown even though C's fence is late.
  std::optional<Event> observed;
  std::thread reader([&] {
    auto result = eng.poll(hc.value(), std::chrono::seconds(5));
    if (result)
      observed = std::move(result.value());
  });
  auto first_shutdown = eng.shutdown(std::chrono::milliseconds(100));
  CHECK(!first_shutdown.has_value());
  if (!first_shutdown)
    CHECK(first_shutdown.error().code() == StatusCode::timeout);
  reader.join();
  CHECK(observed.has_value());
  if (observed) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&*observed);
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::shutdown);
  }

  // Admission is closed; the retry succeeds only after the delayed fence.
  auto late = eng.submit(make_spec({7}, 1));
  CHECK(!late.has_value());
  if (!late)
    CHECK(late.error().code() == StatusCode::cancelled);
  if (ticket_c)
    src->release(finished_result(*ticket_c, EndReason::max_tokens));
  CHECK(eng.shutdown(std::chrono::milliseconds(1000)).has_value());
  CHECK(eng.shutdown(std::chrono::milliseconds(100)).has_value());

  // Each accepted ID produced one terminal and then closed its stream.
  auto after_a = eng.poll(ha.value(), std::chrono::milliseconds(10));
  CHECK(!after_a.has_value());
  if (!after_a)
    CHECK(after_a.error().code() == StatusCode::invalid_argument);
  auto after_b = eng.poll(hb.value(), std::chrono::milliseconds(10));
  CHECK(!after_b.has_value());
  if (!after_b)
    CHECK(after_b.error().code() == StatusCode::invalid_argument);
  auto after_c = eng.poll(hc.value(), std::chrono::milliseconds(10));
  CHECK(!after_c.has_value());
  if (!after_c)
    CHECK(after_c.error().code() == StatusCode::invalid_argument);
}

// Re-deliver the first fence while the next epoch of the same slot is live.
// Neither the duplicate token nor a stale error may affect the second step.
void test_duplicate_epoch_does_not_publish() {
  using namespace std::chrono_literals;
  auto source = std::make_unique<ControlledStepSource>();
  auto *src = source.get();
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();
  src->unblock();
  auto handle = eng.submit(make_spec({1}, 2));
  CHECK(handle.has_value());
  if (!handle)
    return;
  auto first = src->wait_ticket_after(0, 0, 1s);
  CHECK(first.has_value());
  if (!first)
    return;
  src->release(token_result(*first, 40));
  auto second = src->wait_ticket_after(0, first->epoch, 1s);
  CHECK(second.has_value());
  if (!second)
    return;

  src->release(token_result(*first, 40));
  auto stale_error = finished_result(*first, EndReason::failed);
  stale_error.error = StatusCode::device_lost;
  src->release(stale_error);
  src->release(terminal_token_result(*second, 41));

  for (const TokenId expected : {40, 41}) {
    auto event = eng.poll(handle.value(), 1s);
    CHECK(event.has_value());
    if (event) {
      const auto *token = std::get_if<TokenEvent>(&event.value());
      CHECK(token && token->token == expected);
      CHECK(token &&
            token->position == static_cast<std::uint32_t>(expected - 39));
    }
  }
  auto last = eng.poll(handle.value(), 1s);
  CHECK(last.has_value());
  if (last) {
    const auto *end = std::get_if<TerminalEvent>(&last.value());
    CHECK(end && end->reason() == EndReason::max_tokens);
  }
  CHECK(eng.shutdown(1s).has_value());
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
}

void test_malformed_completion_fails_without_token() {
  using namespace std::chrono_literals;
  auto source = std::make_unique<ControlledStepSource>();
  auto *src = source.get();
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();
  src->unblock();
  auto handle = eng.submit(make_spec({1, 2}, 1));
  auto ticket = src->wait_ticket_after(0, 0, 1s);
  CHECK(handle.has_value() && ticket.has_value());
  if (!handle || !ticket)
    return;
  auto malformed = terminal_token_result(*ticket, 40);
  malformed.processed_count = 1;
  src->release(malformed);
  auto event = eng.poll(handle.value(), 1s);
  CHECK(event.has_value());
  if (event) {
    const auto *end = std::get_if<TerminalEvent>(&event.value());
    CHECK(end && end->reason() == EndReason::failed &&
          end->status() == StatusCode::internal_invariant);
  }
  CHECK(eng.shutdown(1s).has_value());
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
}

void test_shutdown_during_dispatch_suppresses_result_and_redispatch() {
  using namespace std::chrono_literals;
  auto source = std::make_unique<ControlledStepSource>();
  auto *src = source.get();
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();
  auto handle = eng.submit(make_spec({1, 2}, 2));
  CHECK(src->wait_entered(1s));
  auto first = src->ticket_for(0);
  CHECK(handle.has_value() && first.has_value());
  auto queued = eng.submit(make_spec({3}, 0));
  CHECK(queued.has_value());
  auto stopped = eng.shutdown(0ms);
  CHECK(!stopped && stopped.error().code() == StatusCode::timeout);
  if (first)
    src->release(token_result(*first, 40));
  src->unblock();

  // A regressed loop may have acquired another lease. Resolve it even on
  // failure so teardown cannot hang and obscure the failing assertion.
  auto drained = eng.shutdown(500ms);
  CHECK(drained.has_value());
  auto latest = src->ticket_for(0);
  CHECK(first && latest && latest->epoch == first->epoch);
  if (!drained && latest && first && latest->epoch != first->epoch) {
    src->release(finished_result(*latest, EndReason::eos));
    CHECK(eng.shutdown(1s).has_value());
  }
  for (auto *request : {&handle, &queued}) {
    if (!*request)
      continue;
    auto event = eng.poll(request->value(), 0ms);
    CHECK(event.has_value());
    if (event) {
      const auto *end = std::get_if<TerminalEvent>(&event.value());
      CHECK(end && end->reason() == EndReason::shutdown);
    }
    auto closed = eng.poll(request->value(), 0ms);
    CHECK(!closed && closed.error().code() == StatusCode::invalid_argument);
  }
  CHECK(EngineAccess::residency(eng).outstanding_leases == 0);
  CHECK(EngineAccess::residency(eng).queued_count == 0);
}

// B and C are admitted together after A unblocks. B completes synchronously
// after C's deadline, so the owner's next dispatch needs a fresh timestamp.
void test_waiting_request_expires_before_next_dispatch() {
  using namespace std::chrono_literals;
  struct TimedSteps final : StepSource {
    ControlledStepSource steps;
    std::shared_ptr<ManualClock> clock = std::make_shared<ManualClock>();

    Result<void> start(StepTicket ticket) override {
      auto started = steps.start(ticket);
      if (ticket.key.slot == 1)
        clock->advance(100ms);
      steps.release(finished_result(ticket, EndReason::eos));
      return started;
    }

    std::optional<StepResult> poll() override { return steps.poll(); }
  };

  auto source = std::make_unique<TimedSteps>();
  auto *src = source.get();
  auto engine = build_engine(test_limits(), src->clock, std::move(source));
  CHECK(engine.has_value());
  if (!engine)
    return;
  Engine &eng = *engine.value();
  auto a = eng.submit(make_spec({1}, 1));
  CHECK(src->steps.wait_entered(1s));
  auto b = eng.submit(make_spec({2}, 1));
  auto c = eng.submit(make_spec({3}, 1, src->clock->now() + 100ms));
  src->steps.unblock();
  CHECK(a && b && c);
  if (!c)
    return;
  auto event = eng.poll(c.value(), 1s);
  CHECK(event.has_value());
  if (event) {
    const auto *end = std::get_if<TerminalEvent>(&event.value());
    CHECK(end && end->reason() == EndReason::deadline);
  }
  CHECK(eng.shutdown(1s).has_value());
  CHECK(src->steps.ticket_for(1).has_value());
  CHECK(!src->steps.ticket_for(2).has_value());
}

} // namespace

int main() {
  test_submit_tokens_and_finish();
  test_cancel_delivers_single_terminal();
  test_past_deadline_expires_before_dispatch();
  test_slow_reader_overflow();
  test_deterministic_replay();
  test_seeded_replay();
  test_submit_cancel_race();
  test_blocked_poll_shutdown();
  test_idle_release_recycles_last_slot();
  test_idle_release_orders_recycle();
  test_delayed_eos_wakes_idle_owner();
  test_control_wins_over_queued_completion();
  test_retired_id_cannot_cancel_new_engine();
  test_saturated_channels_single_terminal();
  test_handle_outlives_engine();
  test_duplicate_epoch_does_not_publish();
  test_malformed_completion_fails_without_token();
  test_shutdown_during_dispatch_suppresses_result_and_redispatch();
  test_waiting_request_expires_before_next_dispatch();

  if (edgellm::test::failures == 0) {
    std::printf("engine_queues: pass\n");
    return 0;
  }
  std::fprintf(stderr, "engine_queues: %d failures\n", edgellm::test::failures);
  return 1;
}

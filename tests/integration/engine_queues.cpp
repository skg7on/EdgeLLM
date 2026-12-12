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
#include <mutex>
#include <optional>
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
using edgellm::Event;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::Result;
using edgellm::RequestSpec;
using edgellm::SamplingOptions;
using edgellm::StatusCode;
using edgellm::SteadyClock;
using edgellm::StepResult;
using edgellm::StepSource;
using edgellm::StepTicket;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;
using edgellm::test::DeterministicStepSource;
using edgellm::test::build_engine;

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
  std::optional<StepTicket> ticket() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ticket_;
  }
  void release(StepResult result) {
    std::lock_guard<std::mutex> lock(mutex_);
    result_ = result;
    cv_.notify_all();
  }

private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::optional<StepTicket> ticket_;
  std::optional<StepResult> result_;
};

void test_submit_tokens_and_finish() {
  auto engine = build_engine(
      test_limits(), std::make_shared<SteadyClock>(),
      std::make_unique<DeterministicStepSource>(/*max_new=*/2));
  CHECK(engine.has_value());
  if (!engine)
    return;

  auto handle = engine.value()->submit(make_spec({1, 2}, 2));
  CHECK(handle.has_value());
  if (!handle)
    return;

  auto first = engine.value()->poll(handle.value(),
                                    std::chrono::milliseconds(100));
  CHECK(first.has_value());
  if (first) {
    const TokenEvent *token = std::get_if<TokenEvent>(&first.value());
    CHECK(token != nullptr);
    if (token) {
      CHECK(token->token == 100);
      CHECK(token->position == 2);
    }
  }

  auto second = engine.value()->poll(handle.value(),
                                     std::chrono::milliseconds(100));
  CHECK(second.has_value());
  if (second) {
    const TokenEvent *token = std::get_if<TokenEvent>(&second.value());
    CHECK(token != nullptr);
    if (token)
      CHECK(token->token == 101 && token->position == 3);
  }

  auto terminal = engine.value()->poll(handle.value(),
                                       std::chrono::milliseconds(100));
  CHECK(terminal.has_value());
  if (terminal) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&terminal.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->reason() == EndReason::max_tokens);
  }

  auto exhausted = engine.value()->poll(handle.value(),
                                        std::chrono::milliseconds(100));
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

  auto event = engine.value()->poll(handle.value(),
                                    std::chrono::milliseconds(100));
  CHECK(event.has_value());
  if (event) {
    const TerminalEvent *end = std::get_if<TerminalEvent>(&event.value());
    CHECK(end != nullptr);
    if (end)
      CHECK(end->status() == StatusCode::cancelled);
  }

  auto again = engine.value()->poll(handle.value(),
                                    std::chrono::milliseconds(100));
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
  auto engine = build_engine(
      test_limits(), std::make_shared<SteadyClock>(),
      std::make_unique<DeterministicStepSource>(/*max_new=*/8));
  CHECK(engine.has_value());
  if (!engine)
    return;

  const Deadline past = std::chrono::steady_clock::now() -
                        std::chrono::milliseconds(1);
  auto handle = engine.value()->submit(make_spec({1, 2}, 8, past));
  CHECK(handle.has_value());
  if (!handle)
    return;

  auto event = engine.value()->poll(handle.value(),
                                    std::chrono::milliseconds(100));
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

  auto first = engine.value()->poll(handle.value(),
                                    std::chrono::milliseconds(100));
  CHECK(first.has_value());
  if (first)
    CHECK(std::holds_alternative<TokenEvent>(first.value()));

  // The second token cannot fit the one-token mailbox; the slow reader is
  // terminated visibly.
  auto terminal = engine.value()->poll(handle.value(),
                                       std::chrono::milliseconds(100));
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

std::string describe(const Event &event) {
  if (const TokenEvent *token = std::get_if<TokenEvent>(&event)) {
    return "tok " + std::to_string(token->id) + " " +
           std::to_string(token->token) + " " + std::to_string(token->position);
  }
  const TerminalEvent &end = std::get<TerminalEvent>(event);
  return "term " + std::to_string(end.id()) + " " +
         std::to_string(static_cast<int>(end.reason()));
}

// Runs a fixed script against a fresh engine and returns the ordered event
// trace. The deterministic source and fixed operations make the trace stable.
std::vector<std::string> run_replay_script() {
  std::vector<std::string> trace;
  auto engine = build_engine(test_limits(), std::make_shared<SteadyClock>(),
                             std::make_unique<DeterministicStepSource>(3));
  if (!engine)
    return trace;

  auto drain = [&](RequestHandle &handle) {
    while (true) {
      auto event = engine.value()->poll(handle, std::chrono::milliseconds(200));
      if (!event)
        return;
      trace.push_back(describe(event.value()));
    }
  };

  auto ha = engine.value()->submit(make_spec({1, 2}, 2));
  if (!ha)
    return trace;
  drain(ha.value());

  auto hb = engine.value()->submit(make_spec({3}, 1));
  if (!hb)
    return trace;
  engine.value()->cancel(hb.value().id());
  drain(hb.value());

  auto hc = engine.value()->submit(make_spec({4, 5}, 3));
  if (!hc)
    return trace;
  drain(hc.value());

  (void)engine.value()->shutdown(std::chrono::milliseconds(1000));
  return trace;
}

void test_deterministic_replay() {
  const std::vector<std::string> first = run_replay_script();
  const std::vector<std::string> second = run_replay_script();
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
          if (!event)
            break;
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
    auto result = engine.value()->poll(handle.value(),
                                       std::chrono::seconds(5));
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

} // namespace

int main() {
  test_submit_tokens_and_finish();
  test_cancel_delivers_single_terminal();
  test_past_deadline_expires_before_dispatch();
  test_slow_reader_overflow();
  test_deterministic_replay();
  test_submit_cancel_race();
  test_blocked_poll_shutdown();

  if (edgellm::test::failures == 0) {
    std::printf("engine_queues: pass\n");
    return 0;
  }
  std::fprintf(stderr, "engine_queues: %d failures\n", edgellm::test::failures);
  return 1;
}

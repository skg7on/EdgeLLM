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

#include "model/checked_arith.hpp"
#include "runtime/engine_internal.hpp"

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
    return fail<RequestSpec>(
        Error(StatusCode::invalid_argument, "request: history length overflow"));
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
    if (expected == 0 || expected >= std::numeric_limits<std::uint64_t>::max()) {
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
    return fail<Limits>(Error(StatusCode::invalid_argument, "limits: zero slots"));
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
    return fail<Limits>(Error(StatusCode::invalid_argument, "limits: zero context"));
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
  const auto generated_pool = detail::checked_mul(
      slots, static_cast<std::uint64_t>(raw.max_new_tokens),
      "limits: generated pool");
  if (!generated_pool) {
    return fail<Limits>(generated_pool.error());
  }
  const auto token_cells = detail::checked_mul(
      slots, static_cast<std::uint64_t>(raw.mailbox_tokens),
      "limits: token cells");
  if (!token_cells) {
    return fail<Limits>(token_cells.error());
  }

  const auto min_prompt_bytes = detail::checked_mul(
      static_cast<std::uint64_t>(raw.max_prompt_tokens), sizeof(TokenId),
      "limits: min prompt bytes");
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
      id_source_(std::move(id_source)), controls_(limits_.slots()) {}

Result<std::unique_ptr<Ingress>> Ingress::create(Limits limits) {
  return create(std::move(limits), std::make_shared<IdSource>());
}

Result<std::unique_ptr<Ingress>>
Ingress::create(Limits limits, std::shared_ptr<IdSource> id_source) {
  auto table = RequestTable::from(limits.slots());
  if (!table) {
    return fail<std::unique_ptr<Ingress>>(table.error());
  }
  return ok(std::unique_ptr<Ingress>(new Ingress(
      std::move(limits),
      std::make_shared<RequestTable>(std::move(table.value())),
      std::move(id_source))));
}

Result<RequestHandle> Ingress::accept(RequestSpec spec) {
  const std::vector<TokenId> &prompt = spec.prompt();
  if (prompt.size() > limits_.max_prompt_tokens()) {
    return fail<RequestHandle>(
        Error(StatusCode::invalid_argument, "ingress: prompt exceeds token cap"));
  }
  if (prompt.size() > limits_.context()) {
    return fail<RequestHandle>(
        Error(StatusCode::invalid_argument, "ingress: prompt exceeds context"));
  }
  for (TokenId token : prompt) {
    if (token < 0 || static_cast<std::uint64_t>(token) >= limits_.vocab_size()) {
      return fail<RequestHandle>(
          Error(StatusCode::invalid_argument, "ingress: token out of vocabulary"));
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
    return fail<RequestHandle>(
        Error(StatusCode::resource_exhausted, "ingress: storage allocation "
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
    return fail<RequestHandle>(
        Error(StatusCode::resource_exhausted, "ingress: prompt storage exceeds "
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
  controls_[key.value().slot] = control;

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

} // namespace edgellm

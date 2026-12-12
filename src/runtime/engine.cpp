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

RequestHandle::~RequestHandle() = default;

void RequestHandle::reset() noexcept {
  id_ = 0;
  control_.reset();
}

} // namespace edgellm

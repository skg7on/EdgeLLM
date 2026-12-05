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

#pragma once

#include <cstdint>
#include <exception>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include <edgellm/backend/abi.h>

namespace edgellm {

// Mirrors the fixed-width values in backend/abi.h. A value that does not
// appear in this enum maps to internal_invariant at the boundary.
enum class StatusCode : std::int32_t {
  ok = ELLM_STATUS_OK,
  pending = ELLM_STATUS_PENDING,
  timeout = ELLM_STATUS_TIMEOUT,
  invalid_argument = ELLM_STATUS_INVALID_ARGUMENT,
  unsupported_capability = ELLM_STATUS_UNSUPPORTED_CAPABILITY,
  resource_exhausted = ELLM_STATUS_RESOURCE_EXHAUSTED,
  cancelled = ELLM_STATUS_CANCELLED,
  deadline_exceeded = ELLM_STATUS_DEADLINE_EXCEEDED,
  device_lost = ELLM_STATUS_DEVICE_LOST,
  internal_invariant = ELLM_STATUS_INTERNAL_INVARIANT,
  io_error = ELLM_STATUS_IO_ERROR,
  abi_mismatch = ELLM_STATUS_ABI_MISMATCH,
  backpressure = ELLM_STATUS_BACKPRESSURE
};

static_assert(static_cast<std::int32_t>(StatusCode::ok) == ELLM_STATUS_OK);
static_assert(static_cast<std::int32_t>(StatusCode::pending) ==
              ELLM_STATUS_PENDING);
static_assert(static_cast<std::int32_t>(StatusCode::backpressure) ==
              ELLM_STATUS_BACKPRESSURE);
static_assert(static_cast<std::int32_t>(StatusCode::abi_mismatch) ==
              ELLM_STATUS_ABI_MISMATCH);

// Error carries a typed code plus a non-owning context string. The context
// must be a string literal or outlive the Error; Result does not own it.
class [[nodiscard]] Error {
public:
  constexpr Error() noexcept = default;
  constexpr explicit Error(StatusCode code) noexcept : code_(code) {}
  constexpr Error(StatusCode code, std::string_view context) noexcept
      : code_(code), context_(context) {}

  [[nodiscard]] constexpr StatusCode code() const noexcept { return code_; }
  [[nodiscard]] constexpr std::string_view context() const noexcept {
    return context_;
  }
  [[nodiscard]] constexpr bool ok() const noexcept {
    return code_ == StatusCode::ok;
  }

private:
  StatusCode code_ = StatusCode::ok;
  std::string_view context_{};
};

constexpr StatusCode to_status_code(ellm_status status) noexcept {
  switch (status) {
  case ELLM_STATUS_OK:
    return StatusCode::ok;
  case ELLM_STATUS_PENDING:
    return StatusCode::pending;
  case ELLM_STATUS_TIMEOUT:
    return StatusCode::timeout;
  case ELLM_STATUS_INVALID_ARGUMENT:
    return StatusCode::invalid_argument;
  case ELLM_STATUS_UNSUPPORTED_CAPABILITY:
    return StatusCode::unsupported_capability;
  case ELLM_STATUS_RESOURCE_EXHAUSTED:
    return StatusCode::resource_exhausted;
  case ELLM_STATUS_CANCELLED:
    return StatusCode::cancelled;
  case ELLM_STATUS_DEADLINE_EXCEEDED:
    return StatusCode::deadline_exceeded;
  case ELLM_STATUS_DEVICE_LOST:
    return StatusCode::device_lost;
  case ELLM_STATUS_INTERNAL_INVARIANT:
    return StatusCode::internal_invariant;
  case ELLM_STATUS_IO_ERROR:
    return StatusCode::io_error;
  case ELLM_STATUS_ABI_MISMATCH:
    return StatusCode::abi_mismatch;
  case ELLM_STATUS_BACKPRESSURE:
    return StatusCode::backpressure;
  default:
    return StatusCode::internal_invariant;
  }
}

constexpr ellm_status to_abi_status(StatusCode code) noexcept {
  return static_cast<ellm_status>(code);
}

// Result<T> is a non-throwing discriminated union. Accessing value() on an
// error or error() on a value is a precondition violation and terminates;
// callers must check has_value() or operator bool first.
template <typename T> class [[nodiscard]] Result {
public:
  using value_type = T;

  Result(T value) : storage_(std::in_place_index<0>, std::move(value)) {}
  Result(Error error) : storage_(std::in_place_index<1>, error) {
    if (error.ok()) {
      std::terminate();
    }
  }

  Result(const Result &) = default;
  Result(Result &&) noexcept = default;
  Result &operator=(const Result &) = default;
  Result &operator=(Result &&) noexcept = default;
  ~Result() = default;

  [[nodiscard]] bool has_value() const noexcept {
    return storage_.index() == 0;
  }
  explicit operator bool() const noexcept { return has_value(); }

  T &value() & { return *require_value(); }
  const T &value() const & { return *require_value(); }
  T &&value() && { return std::move(*require_value()); }

  [[nodiscard]] Error error() const noexcept { return require_error(); }

private:
  T *require_value() noexcept {
    T *value = std::get_if<0>(&storage_);
    if (value == nullptr) {
      std::terminate();
    }
    return value;
  }

  const T *require_value() const noexcept {
    const T *value = std::get_if<0>(&storage_);
    if (value == nullptr) {
      std::terminate();
    }
    return value;
  }

  [[nodiscard]] Error require_error() const noexcept {
    const Error *error = std::get_if<1>(&storage_);
    if (error == nullptr) {
      std::terminate();
    }
    return *error;
  }

  std::variant<T, Error> storage_;
};

template <> class [[nodiscard]] Result<void> {
public:
  Result() noexcept = default;
  Result(Error error) noexcept : error_(error) {
    if (error.ok()) {
      std::terminate();
    }
  }

  [[nodiscard]] bool has_value() const noexcept { return !error_.has_value(); }
  explicit operator bool() const noexcept { return has_value(); }

  void value() const noexcept {
    if (!has_value()) {
      std::terminate();
    }
  }

  [[nodiscard]] Error error() const noexcept {
    if (!error_.has_value()) {
      std::terminate();
    }
    return *error_;
  }

private:
  std::optional<Error> error_;
};

using Status = Result<void>;

template <typename T> [[nodiscard]] Result<std::decay_t<T>> ok(T &&value) {
  return Result<std::decay_t<T>>(std::forward<T>(value));
}

[[nodiscard]] inline Result<void> ok() noexcept { return Result<void>(); }

template <typename T = void> [[nodiscard]] Result<T> fail(Error error) {
  return Result<T>(error);
}

} // namespace edgellm

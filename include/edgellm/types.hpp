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
#include <functional>
#include <optional>
#include <string>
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

// Token IDs are fixed-width and signed: -1 is reserved as an invalid sentinel
// by callers, and the stable C ABI uses the same width.
using TokenId = std::int32_t;

// Error carries a typed code plus an owning context string. The context is
// either a literal or a dynamically built field/tensor name; Error owns it
// so a Result can outlive the temporary that produced the name.
class [[nodiscard]] Error {
public:
  Error() noexcept = default;
  explicit Error(StatusCode code) noexcept : code_(code) {}
  Error(StatusCode code, std::string context)
      : code_(code), context_(std::move(context)) {}

  [[nodiscard]] StatusCode code() const noexcept { return code_; }
  [[nodiscard]] std::string_view context() const noexcept { return context_; }
  [[nodiscard]] bool ok() const noexcept { return code_ == StatusCode::ok; }

private:
  StatusCode code_ = StatusCode::ok;
  std::string context_{};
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
template <typename T> class [[nodiscard]] Result;

// True when T is a Result<...>; the Result<void> specialization is included.
template <typename> struct is_result : std::false_type {};
template <typename T> struct is_result<Result<T>> : std::true_type {};
template <typename T> inline constexpr bool is_result_v = is_result<T>::value;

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

  [[nodiscard]] Error error() const { return require_error(); }

  // Monadic bind over a temporary Result. On success the value is moved into
  // `f`, which returns a new Result; on failure the error propagates unchanged.
  template <typename F> [[nodiscard]] auto and_then(F &&f) && {
    using R = std::invoke_result_t<F, T &&>;
    static_assert(is_result_v<R>, "and_then callback must return a Result");
    if (!has_value()) {
      return R(std::move(*this).error());
    }
    return std::invoke(std::forward<F>(f), std::move(*this).value());
  }

  // Functor map: transform the value with `f`; propagate the error unchanged.
  template <typename F> [[nodiscard]] auto map(F &&f) && {
    using U = std::invoke_result_t<F, T &&>;
    using R = Result<std::decay_t<U>>;
    if (!has_value()) {
      return R(std::move(*this).error());
    }
    return R(std::invoke(std::forward<F>(f), std::move(*this).value()));
  }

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

  [[nodiscard]] Error require_error() const {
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
  Result(Error error) : error_(error) {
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

  [[nodiscard]] Error error() const {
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

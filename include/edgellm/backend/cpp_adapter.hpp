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
#include <functional>
#include <memory>
#include <utility>

#include <edgellm/backend/abi.h>
#include <edgellm/types.hpp>

namespace edgellm {

// The typed handle kinds the portable core knows how to scope. The values are
// the on-wire ABI kinds, so a handle's kind bits and this enum agree exactly.
enum class HandleKind : std::uint32_t {
  device = ELLM_HANDLE_DEVICE,
  model = ELLM_HANDLE_MODEL,
  sequence = ELLM_HANDLE_SEQUENCE,
  reservation = ELLM_HANDLE_RESERVATION,
  plan = ELLM_HANDLE_PLAN,
  event = ELLM_HANDLE_EVENT,
  result = ELLM_HANDLE_RESULT
};

namespace detail {

// True for every kind this adapter can own. The ABI reserves further values
// (for example the arena kind); the core never issues them, so adopt cleanup
// leaves them alone.
constexpr bool known_handle_kind(std::uint32_t kind) noexcept {
  switch (kind) {
  case ELLM_HANDLE_DEVICE:
  case ELLM_HANDLE_MODEL:
  case ELLM_HANDLE_SEQUENCE:
  case ELLM_HANDLE_RESERVATION:
  case ELLM_HANDLE_PLAN:
  case ELLM_HANDLE_EVENT:
  case ELLM_HANDLE_RESULT:
    return true;
  default:
    return false;
  }
}

} // namespace detail

// One device/model ownership scope: an owned copy of the backend dispatch
// table and the owner ID that scopes every handle it issues. The table must be
// one accepted by BackendRegistry::add, so full table validation is not
// repeated here; create() additionally requires an owner in [1, 255].
//
// The adapter checks only the kind and owner bits. Liveness, index bounds,
// generation and parent identity are the allocating backend's responsibility.
class BackendDomain : public std::enable_shared_from_this<BackendDomain> {
public:
  [[nodiscard]] static Result<std::shared_ptr<BackendDomain>>
  create(ellm_backend_api api, std::uint32_t owner) noexcept;

  BackendDomain(const BackendDomain &) = delete;
  BackendDomain &operator=(const BackendDomain &) = delete;

  [[nodiscard]] const ellm_backend_api &api() const noexcept { return api_; }
  [[nodiscard]] std::uint32_t owner() const noexcept { return owner_; }

  // Kind and owner only; the backend validates index/generation/liveness.
  [[nodiscard]] Result<void> validate(ellm_handle handle,
                                      HandleKind expected) const noexcept;

  // Checks kind/owner, then calls api().release with a release descriptor.
  [[nodiscard]] Result<void> release(ellm_handle handle,
                                     HandleKind kind) noexcept;

private:
  BackendDomain(ellm_backend_api api, std::uint32_t owner) noexcept;

  // A public-constructor proxy so a private domain can still be built by
  // std::make_shared without a raw new in the factory.
  struct MakeShared;

  ellm_backend_api api_{};
  std::uint32_t owner_ = 0;
};

// Notified exactly once after an owned handle is actually released (or its
// record is cleared because it can no longer be released). A refused close
// (live children) fires nothing. Implementations must not throw.
class HandleReleaseObserver {
public:
  HandleReleaseObserver() = default;
  HandleReleaseObserver(const HandleReleaseObserver &) = delete;
  HandleReleaseObserver &operator=(const HandleReleaseObserver &) = delete;
  virtual ~HandleReleaseObserver() = default;
  virtual void released() noexcept = 0;
};

// A move-only owner of one backend handle. Copying is forbidden: two owners
// would double-release. Moving empties the source, and move assignment closes
// the previous ownership exactly once before taking the source. Destruction
// never throws; a record that cannot be released yet stays in the backend
// table for drain.
template <HandleKind K> class OwnedHandle {
public:
  OwnedHandle() noexcept = default;

  OwnedHandle(OwnedHandle &&other) noexcept
      : handle_(std::exchange(other.handle_, ELLM_HANDLE_INVALID)),
        domain_(std::move(other.domain_)),
        observer_(std::move(other.observer_)) {}

  OwnedHandle &operator=(OwnedHandle &&other) noexcept {
    if (this != &other) {
      (void)close();
      handle_ = std::exchange(other.handle_, ELLM_HANDLE_INVALID);
      domain_ = std::move(other.domain_);
      observer_ = std::move(other.observer_);
    }
    return *this;
  }

  OwnedHandle(const OwnedHandle &) = delete;
  OwnedHandle &operator=(const OwnedHandle &) = delete;

  ~OwnedHandle() noexcept { (void)close(); }

  // Validates kind and owner. On failure, a same-owner handle of a known kind
  // is released once through its allocating backend so a partially built
  // object cannot leak; foreign handles are never released here. The original
  // invalid_argument is returned either way.
  [[nodiscard]] static Result<OwnedHandle>
  adopt(std::shared_ptr<BackendDomain> domain, ellm_handle handle) noexcept {
    if (!domain) {
      return fail<OwnedHandle>(
          Error(StatusCode::invalid_argument, "no domain"));
    }
    if (auto valid = domain->validate(handle, K); !valid) {
      if (handle != ELLM_HANDLE_INVALID &&
          ellm_handle_owner(handle) == domain->owner() &&
          detail::known_handle_kind(ellm_handle_kind(handle))) {
        (void)domain->release(
            handle, static_cast<HandleKind>(ellm_handle_kind(handle)));
      }
      return fail<OwnedHandle>(valid.error());
    }
    return OwnedHandle(std::move(domain), handle);
  }

  [[nodiscard]] ellm_handle get() const noexcept { return handle_; }

  [[nodiscard]] explicit operator bool() const noexcept {
    return handle_ != ELLM_HANDLE_INVALID;
  }

  // Exchanges ownership without releasing either handle. A containing object
  // can thus swap two owners safely: no close is attempted while a sibling
  // record is still live, and each side keeps exactly what it had.
  void swap(OwnedHandle &other) noexcept {
    std::swap(handle_, other.handle_);
    domain_.swap(other.domain_);
    observer_.swap(other.observer_);
  }

  [[nodiscard]] bool has_release_observer() const noexcept {
    return observer_ != nullptr;
  }

  // Replaces the observer. It fires at most once, when this owner's handle is
  // released or cleared.
  void set_release_observer(
      std::shared_ptr<HandleReleaseObserver> observer) noexcept {
    observer_ = std::move(observer);
  }

  friend void swap(OwnedHandle &left, OwnedHandle &right) noexcept {
    left.swap(right);
  }

  // Empty or already-closed is success. A validation failure clears the
  // handle: there is nothing safe to release. Any other failure (for example
  // resource_exhausted because live children pin the record) keeps the handle
  // so a later drain can release it.
  [[nodiscard]] Result<void> close() noexcept {
    if (handle_ == ELLM_HANDLE_INVALID) {
      return ok();
    }
    if (!domain_) {
      handle_ = ELLM_HANDLE_INVALID;
      notify_release();
      return ok();
    }
    auto released = domain_->release(handle_, K);
    if (!released) {
      if (released.error().code() == StatusCode::invalid_argument) {
        handle_ = ELLM_HANDLE_INVALID;
        domain_.reset();
        notify_release();
      }
      return released;
    }
    handle_ = ELLM_HANDLE_INVALID;
    domain_.reset();
    notify_release();
    return ok();
  }

  // Strict physical release for cleanup paths that must retain ownership until
  // the backend confirms release. Unlike close(), any failure (including
  // invalid_argument from a backend that still holds the record) keeps the
  // handle so a later retry can prove reclamation.
  [[nodiscard]] Result<void> close_requiring_proof() noexcept {
    if (handle_ == ELLM_HANDLE_INVALID) {
      return ok();
    }
    if (!domain_) {
      handle_ = ELLM_HANDLE_INVALID;
      notify_release();
      return ok();
    }
    auto released = domain_->release(handle_, K);
    if (!released) {
      return released;
    }
    handle_ = ELLM_HANDLE_INVALID;
    domain_.reset();
    notify_release();
    return ok();
  }

private:
  OwnedHandle(std::shared_ptr<BackendDomain> domain,
              ellm_handle handle) noexcept
      : handle_(handle), domain_(std::move(domain)) {}

  void notify_release() noexcept {
    if (observer_) {
      const std::shared_ptr<HandleReleaseObserver> observer =
          std::move(observer_);
      observer->released();
    }
  }

  ellm_handle handle_ = ELLM_HANDLE_INVALID;
  std::shared_ptr<BackendDomain> domain_;
  std::shared_ptr<HandleReleaseObserver> observer_;
};

using Device = OwnedHandle<HandleKind::device>;
using Model = OwnedHandle<HandleKind::model>;
using SequenceHandle = OwnedHandle<HandleKind::sequence>;
using Reservation = OwnedHandle<HandleKind::reservation>;
using Plan = OwnedHandle<HandleKind::plan>;
using EventHandle = OwnedHandle<HandleKind::event>;
using ResultHandle = OwnedHandle<HandleKind::result>;

// Validates kind and owner, then invokes `call`. A validation failure never
// reaches the backend. A non-OK backend status is mapped through
// to_status_code and returned as a typed error; OK is returned as the value.
template <typename F>
[[nodiscard]] Result<ellm_status> forward(const BackendDomain &domain,
                                          HandleKind expected,
                                          ellm_handle handle, F &&call) {
  if (auto valid = domain.validate(handle, expected); !valid) {
    return fail<ellm_status>(valid.error());
  }
  const ellm_status status =
      to_abi_status(to_status_code(std::invoke(std::forward<F>(call))));
  if (status == ELLM_STATUS_OK) {
    return ok(status);
  }
  return fail<ellm_status>(
      Error(to_status_code(status), "forwarded call failed"));
}

} // namespace edgellm

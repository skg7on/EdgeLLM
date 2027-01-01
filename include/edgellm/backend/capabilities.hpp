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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

class BackendRegistry;
class CheckedBatch;
class ExecutionResult;

namespace detail {
class TransferStore;
} // namespace detail

// Owns the manifest and fixture paths a backend reads through the sized C
// views of `ellm_model_source`. The views returned by `to_abi()` point into
// this object and are valid only while it is alive.
class ModelSource {
public:
  // Empty paths are rejected with `invalid_argument`; a sized view needs a
  // real path even when the backend ignores one of them.
  [[nodiscard]] static Result<ModelSource> from_paths(std::string manifest_path,
                                                      std::string fixture_path);

  [[nodiscard]] const std::string &manifest_path() const noexcept {
    return manifest_;
  }
  [[nodiscard]] const std::string &fixture_path() const noexcept {
    return fixture_;
  }

  // Views point into this object; valid only while it is alive.
  [[nodiscard]] ellm_model_source to_abi() const noexcept;

private:
  ModelSource(std::string manifest, std::string fixture);

  std::string manifest_;
  std::string fixture_;
};

// One caller-supplied execution profile. Categorical fields must equal the
// negotiated row exactly; numeric ceilings are upper bounds the request must
// fit. `required_features` is an additional subset test on the intersected
// feature bits and must include the state mode's own bit.
struct ProfileRequest {
  std::uint32_t state_mode = ELLM_STATE_MODE_DENSE;
  std::uint32_t layout_id = ELLM_LAYOUT_DENSE;
  std::uint32_t dtype = ELLM_DTYPE_F16;
  std::uint32_t page_span = 0;
  std::uint32_t batch = 1;
  std::uint32_t query = 1;
  std::uint32_t context = 0; // requested ceiling; must be <= effective max
  std::uint32_t required_features = ELLM_FEATURE_DENSE;
};

// The result of a successful negotiation: the index of the choice that fit
// and the pairwise-merged effective row. Exact-shape constraints come from
// the model row only.
struct NegotiatedProfile {
  std::size_t choice_index = 0;
  ellm_profile_row actual{}; // merged effective row

  // Intersects device ceilings with model ceilings and returns the first
  // caller-supplied choice that fits. A device-only or model-only match is
  // never accepted: every categorical field must agree pairwise and every
  // numeric ceiling is the pairwise minimum.
  [[nodiscard]] static Result<NegotiatedProfile>
  select(std::span<const ellm_model_caps> device,
         std::span<const ellm_profile_row> model,
         std::span<const ProfileRequest> choices);
};

// A move-only binding of one opened device and loaded model to its negotiated
// profile. The session owns both handles through its backend domain, so
// destroying it releases the model and then the device exactly once.
class BackendSession {
public:
  BackendSession(BackendSession &&) noexcept;
  BackendSession &operator=(BackendSession &&) noexcept;
  BackendSession(const BackendSession &) = delete;
  BackendSession &operator=(const BackendSession &) = delete;
  ~BackendSession() noexcept;

  [[nodiscard]] const NegotiatedProfile &profile() const noexcept {
    return profile_;
  }
  [[nodiscard]] const BackendDomain &domain() const noexcept {
    return *domain_;
  }
  [[nodiscard]] ellm_handle device() const noexcept { return device_.get(); }
  [[nodiscard]] ellm_handle model() const noexcept { return model_.get(); }

  // Releases the model and then the device explicitly through the backend and
  // reports whether both closures were acknowledged. A refused release keeps
  // the handle owned so a later call can retry; the destructor still attempts
  // a best-effort close of anything left as a last resort.
  [[nodiscard]] Result<void> close() noexcept;

  // Profile-level revalidation only: header, model identity, mode/layout,
  // batch/query ceilings and cursor bounds. Full descriptor validation is
  // `CheckedBatch::from`. No dispatch may occur before this check succeeds.
  [[nodiscard]] Result<void>
  validate_batch(const ellm_batch_desc &batch) const noexcept;

  // Polls one event. `ELLM_STATUS_OK`, `ELLM_STATUS_PENDING` and
  // `ELLM_STATUS_TIMEOUT` are successful call statuses; only other statuses
  // are `Error`. Polling never creates an owner: a terminal completion borrows
  // its raw result from the event and repeated polls return the same handle.
  [[nodiscard]] Result<ellm_completion> poll(EventHandle &event,
                                             std::uint64_t timeout_ns) noexcept;

  // The single checked transfer of a borrowed raw result. The completion must
  // be the terminal OK value that this same event produced, it must name that
  // event's recorded raw result, and the event must not have been adopted yet.
  // A completion from another event is `invalid_argument`. The recorded
  // operation status is what `read_result` later reports.
  [[nodiscard]] Result<ResultHandle>
  adopt_result(EventHandle &event, const ellm_completion &completion) noexcept;

  // Reads and validates the adopted result against the batch it executed. The
  // caller keeps the `ResultHandle` owner alive through the read. Repeated
  // reads report the same status while the binding is live.
  [[nodiscard]] Result<ExecutionResult>
  read_result(const ResultHandle &result, const CheckedBatch &batch) const;

private:
  friend class BackendRegistry;
  friend class ProbedDevice;
  friend class ExecutionResult;

  // Lifetime-tied transfer state shared with the release observers attached to
  // event and result handles. It is reclaimed when both handles are released
  // (or, for a no-result record, when the event is released).
  BackendSession(std::shared_ptr<BackendDomain> domain, Device device,
                 Model model, NegotiatedProfile profile,
                 std::shared_ptr<detail::TransferStore> transfers) noexcept;

  std::shared_ptr<BackendDomain> domain_;
  Device device_;
  Model model_;
  NegotiatedProfile profile_;
  std::shared_ptr<detail::TransferStore> transfers_;
};

// One opened and probed device before any model payload is materialized. The
// backend lookup, device open, probe and device-row feature checks run here so
// an owner can approve load bounds before calling `load`. Destroying an
// unloaded ProbedDevice releases only the device through the allocating
// backend.
class ProbedDevice {
public:
  ProbedDevice(ProbedDevice &&other) noexcept;
  ProbedDevice &operator=(ProbedDevice &&other) noexcept;
  ProbedDevice(const ProbedDevice &) = delete;
  ProbedDevice &operator=(const ProbedDevice &) = delete;
  ~ProbedDevice() noexcept = default;

  [[nodiscard]] const BackendDomain &domain() const noexcept {
    return *domain_;
  }
  [[nodiscard]] ellm_handle device() const noexcept { return device_.get(); }
  [[nodiscard]] std::span<const ellm_model_caps> device_rows() const noexcept {
    return device_rows_;
  }
  [[nodiscard]] const ellm_backend_api &api() const noexcept {
    return domain_->api();
  }

  // Validates the caller choices, enforces the table-backed extension feature
  // requirement before loading, loads the model from `source`, queries model
  // rows and negotiates the first compatible profile. Consumes the probed
  // device on success; on failure the device is released with no model left.
  [[nodiscard]] Result<BackendSession>
  load(const ModelSource &source, std::span<const ProfileRequest> choices) &&;

private:
  friend class BackendRegistry;

  ProbedDevice(std::shared_ptr<BackendDomain> domain, Device device,
               std::vector<ellm_model_caps> device_rows) noexcept;

  std::shared_ptr<BackendDomain> domain_;
  Device device_;
  std::vector<ellm_model_caps> device_rows_;
};

} // namespace edgellm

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
#include <span>
#include <vector>

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/types.hpp>

namespace edgellm {

namespace detail {
struct ExecutionResultTestAccess;
} // namespace detail

// A fully validated, plan-owned copy of one immutable execution batch. The
// caller's arrays may be overwritten as soon as `from` returns: every range,
// pointer, identity and cursor invariant was checked and copied first.
class CheckedBatch {
public:
  static Result<CheckedBatch> from(const BackendSession &session,
                                   const ellm_batch_desc &batch);

  // Scripted source adapter: the engine has no backend session, so it builds
  // the equivalent dense batch from already validated values. Model and
  // sequence handles are the invalid sentinel, matching a scripted
  // `SequenceState` whose owner is absent.
  [[nodiscard]] static Result<CheckedBatch>
  from_scripted(const ellm_batch_item &item,
                std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> positions);

  CheckedBatch(CheckedBatch &&) noexcept = default;
  CheckedBatch &operator=(CheckedBatch &&) noexcept = default;
  CheckedBatch(const CheckedBatch &) = delete;
  CheckedBatch &operator=(const CheckedBatch &) = delete;
  ~CheckedBatch() = default;

  [[nodiscard]] ellm_handle model() const noexcept { return model_; }
  [[nodiscard]] std::uint32_t layout_id() const noexcept { return layout_id_; }
  [[nodiscard]] std::uint32_t mode() const noexcept { return mode_; }

  [[nodiscard]] std::span<const ellm_batch_item> items() const noexcept {
    return std::span<const ellm_batch_item>(items_.data(), items_.size());
  }
  [[nodiscard]] std::span<const std::int32_t> tokens() const noexcept {
    return std::span<const std::int32_t>(tokens_.data(), tokens_.size());
  }
  [[nodiscard]] std::span<const std::uint32_t> positions() const noexcept {
    return std::span<const std::uint32_t>(positions_.data(), positions_.size());
  }
  // Dense: page_ids/write_slots are empty. The spans stay for paged work.
  [[nodiscard]] std::span<const std::uint32_t> page_ids() const noexcept {
    return std::span<const std::uint32_t>(page_ids_.data(), page_ids_.size());
  }
  [[nodiscard]] std::span<const std::uint32_t> write_slots() const noexcept {
    return std::span<const std::uint32_t>(write_slots_.data(),
                                          write_slots_.size());
  }

  // Builds the ABI descriptor from this object's const spans at the point of
  // use. The result never caches a self-pointer, so moving the batch and
  // asking again yields a descriptor into the new owner's storage.
  [[nodiscard]] ellm_batch_desc view() const noexcept;

private:
  CheckedBatch() = default;

  ellm_handle model_ = ELLM_HANDLE_INVALID;
  std::uint32_t layout_id_ = ELLM_LAYOUT_UNSPECIFIED;
  std::uint32_t mode_ = ELLM_STATE_MODE_UNSPECIFIED;
  std::vector<ellm_batch_item> items_;
  std::vector<std::int32_t> tokens_;
  std::vector<std::uint32_t> positions_;
  std::vector<std::uint32_t> page_ids_;
  std::vector<std::uint32_t> write_slots_;
};

// The validated, copied output of one execution. `operation_status` is the
// status recorded at adoption: an operation error is preserved without
// emitting, and a malformed response never produces a value.
class ExecutionResult {
public:
  struct Item {
    ellm_request_key request{};
    std::uint64_t epoch = 0;
    std::uint32_t processed_count = 0;
    std::uint32_t state_disposition = ELLM_STATE_PRESERVED;
    std::uint32_t selection_mode = ELLM_SELECTION_NONE;
    std::vector<float> logits;
    std::int32_t token = -1;
  };

  static Result<ExecutionResult> from(const BackendSession &session,
                                      const ResultHandle &result,
                                      const CheckedBatch &batch);

  // Scripted source adapter: a already-sampled, already-fenced reply. It
  // carries exactly the row an in-memory source produced; the shared commit
  // decision validates identity, counts, selection and cursor against it.
  [[nodiscard]] static Result<ExecutionResult>
  from_scripted(ellm_request_key request, std::uint64_t epoch,
                std::uint32_t processed_count, std::uint32_t state_disposition,
                std::uint32_t selection_mode, std::int32_t token,
                ellm_status operation_status);

  ExecutionResult(ExecutionResult &&) noexcept = default;
  ExecutionResult &operator=(ExecutionResult &&) noexcept = default;
  ExecutionResult(const ExecutionResult &) = delete;
  ExecutionResult &operator=(const ExecutionResult &) = delete;
  ~ExecutionResult() = default;

  [[nodiscard]] std::span<const Item> items() const noexcept {
    return std::span<const Item>(items_.data(), items_.size());
  }
  [[nodiscard]] ellm_status operation_status() const noexcept {
    return operation_status_;
  }

private:
  friend struct detail::ExecutionResultTestAccess;

  ExecutionResult() = default;

  std::vector<Item> items_;
  ellm_status operation_status_ = ELLM_STATUS_OK;
};

namespace detail {

// Test-only construction seam. Production code builds results exclusively
// through `ExecutionResult::from`, which keeps every protocol check; this
// accessor exists so fault-injection tests can hand the owner a synthetic
// payload (a wrong row, a duplicated row or a NaN logits row) that `from`
// would have rejected before the owner ever saw it.
struct ExecutionResultTestAccess {
  [[nodiscard]] static ExecutionResult
  make(std::vector<ExecutionResult::Item> items, ellm_status operation_status);
};

} // namespace detail

} // namespace edgellm

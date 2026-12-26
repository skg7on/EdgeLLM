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

#include <edgellm/backend/abi.h>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/types.hpp>

#include "execution/descriptors.hpp"
#include "runtime/request_table.hpp"
#include "state/sequence_cursor.hpp"

namespace edgellm::execution {

// Typed emission policy. The values map one-to-one to the ABI's `ELLM_EMIT_*`
// constants; `greedy_verify` is declared for the M6 track and rejected as
// unsupported until then.
enum class EmitPolicy : std::uint8_t {
  none,
  next_token,
  greedy_verify,
};

[[nodiscard]] constexpr std::uint32_t to_abi_emit(EmitPolicy emit) noexcept {
  switch (emit) {
  case EmitPolicy::none:
    return ELLM_EMIT_NONE;
  case EmitPolicy::next_token:
    return ELLM_EMIT_NEXT_TOKEN;
  case EmitPolicy::greedy_verify:
    return ELLM_EMIT_GREEDY_VERIFY;
  }
  return ELLM_EMIT_NONE;
}

// The checked ticket values for one execution step. The plan validates them
// against the negotiated profile before any descriptor is built.
struct StepIntent {
  RequestKey key{};
  std::uint64_t epoch = 0;
  std::uint32_t prior_kv = 0;
  std::uint32_t query_count = 0;
  EmitPolicy emit = EmitPolicy::none;
};

class ExecutionPlan;

// Test-only observation invoked on the thread that destroys a nonempty plan,
// immediately before its owned storage is released. A moved-from plan is
// skipped. Production never installs one.
using PlanReleaseHook = void (*)(const ExecutionPlan &plan) noexcept;
void set_plan_release_hook_for_test(PlanReleaseHook hook) noexcept;

// An immutable, plan-owned dense execution batch. The packed query tokens and
// absolute positions live in the owned `CheckedBatch`; nothing points into the
// caller's arrays after `from` returns. `view` builds the ABI descriptor from
// that owned storage at each call, so moving the plan cannot leave a stale
// self-pointer behind.
class ExecutionPlan {
public:
  [[nodiscard]] static Result<ExecutionPlan>
  from(const BackendSession &session, StepIntent intent, Cursor cursor,
       ellm_handle source, std::span<const TokenId> query);

  // Scripted source adapter: the engine has no backend profile to revalidate,
  // so the caller supplies the negotiated vocabulary and context. The batch
  // item names the invalid sequence handle, matching a scripted
  // `SequenceState` with no device owner.
  [[nodiscard]] static Result<ExecutionPlan>
  from_scripted(StepIntent intent, Cursor cursor, std::uint32_t vocab_size,
                std::uint32_t max_context, std::span<const TokenId> query);

  ExecutionPlan(ExecutionPlan &&) noexcept = default;
  ExecutionPlan &operator=(ExecutionPlan &&) noexcept = default;
  ExecutionPlan(const ExecutionPlan &) = delete;
  ExecutionPlan &operator=(const ExecutionPlan &) = delete;
  ~ExecutionPlan() noexcept;

  [[nodiscard]] const CheckedBatch &batch() const noexcept { return batch_; }
  [[nodiscard]] ellm_batch_desc view() const noexcept;
  [[nodiscard]] const StepIntent &intent() const noexcept { return intent_; }
  [[nodiscard]] const Cursor &cursor() const noexcept { return cursor_; }

private:
  ExecutionPlan(StepIntent intent, Cursor cursor, CheckedBatch batch) noexcept;

  StepIntent intent_{};
  Cursor cursor_{};
  CheckedBatch batch_;
};

} // namespace edgellm::execution

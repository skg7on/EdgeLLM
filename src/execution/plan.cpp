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

#include "execution/plan.hpp"

#include <atomic>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "model/checked_arith.hpp"

namespace edgellm::execution {
namespace {

std::atomic<PlanReleaseHook> g_plan_release_hook{nullptr};

[[nodiscard]] Error invalid(std::string context) {
  return Error(StatusCode::invalid_argument, std::move(context));
}

[[nodiscard]] Error unsupported(std::string context) {
  return Error(StatusCode::unsupported_capability, std::move(context));
}

// Rejects an emission policy the current runtime cannot lower. `greedy_verify`
// is a declared M6 feature, so it fails closed as unsupported rather than
// silently downgrading to next-token.
[[nodiscard]] Result<void> check_emission(EmitPolicy emit) {
  switch (emit) {
  case EmitPolicy::none:
  case EmitPolicy::next_token:
    return ok();
  case EmitPolicy::greedy_verify:
    return fail<void>(unsupported("greedy verify is M6-only"));
  }
  return fail<void>(invalid("unknown emit policy"));
}

} // namespace

void set_plan_release_hook_for_test(PlanReleaseHook hook) noexcept {
  g_plan_release_hook.store(hook, std::memory_order_release);
}

Result<ExecutionPlan> ExecutionPlan::from(const BackendSession &session,
                                          StepIntent intent, Cursor cursor,
                                          ellm_handle source,
                                          std::span<const TokenId> query) {
  const ellm_model_caps &caps = session.profile().actual.caps;

  // This milestone owns only the dense path. A different negotiated state
  // mode or layout is a capability error, never a silent fallback.
  if (caps.state_mode != ELLM_STATE_MODE_DENSE ||
      caps.layout_id != ELLM_LAYOUT_DENSE ||
      (caps.feature_flags & ELLM_FEATURE_DENSE) == 0) {
    return fail<ExecutionPlan>(
        unsupported("plan requires a negotiated dense profile"));
  }
  if (query.empty()) {
    return fail<ExecutionPlan>(invalid("query is empty"));
  }
  if (query.size() > caps.max_query) {
    return fail<ExecutionPlan>(unsupported("query exceeds the profile"));
  }
  if (intent.query_count != query.size()) {
    return fail<ExecutionPlan>(
        invalid("intent query count does not match the query"));
  }
  if (intent.prior_kv != cursor.committed_kv) {
    return fail<ExecutionPlan>(
        invalid("intent prior kv does not match the committed cursor"));
  }
  if (cursor.committed_kv > cursor.history_len) {
    return fail<ExecutionPlan>(
        invalid("committed kv exceeds the known history"));
  }
  if (auto supported = check_emission(intent.emit); !supported) {
    return fail<ExecutionPlan>(supported.error());
  }
  if (intent.prior_kv > caps.max_context) {
    return fail<ExecutionPlan>(unsupported("prior kv exceeds the context"));
  }
  // Prove the absolute window before constructing any position. The empty
  // query above already prevents a zero-length window.
  const auto end = detail::checked_add(
      static_cast<std::uint64_t>(intent.prior_kv),
      static_cast<std::uint64_t>(intent.query_count), "plan: position window");
  if (!end) {
    return fail<ExecutionPlan>(invalid("position window overflows"));
  }
  if (end.value() > caps.max_context) {
    return fail<ExecutionPlan>(unsupported("query does not fit the context"));
  }

  // Every query token must address the model vocabulary exactly. `TokenId` is
  // signed, so a negative sentinel is rejected rather than wrapped.
  const std::uint32_t vocab_size = session.profile().actual.vocab_size;
  for (const TokenId token : query) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= vocab_size) {
      return fail<ExecutionPlan>(
          invalid("query token is outside the model vocabulary"));
    }
  }

  // Dense absolute positions [prior_kv, prior_kv + query_count). The bound
  // above proves the cast and increment cannot wrap.
  std::vector<std::uint32_t> positions(query.size());
  for (std::size_t index = 0; index < query.size(); ++index) {
    positions[index] = intent.prior_kv + static_cast<std::uint32_t>(index);
  }

  ellm_batch_item item{};
  item.request.slot = intent.key.slot;
  item.request.generation = intent.key.generation;
  item.epoch = intent.epoch;
  item.prior_kv = intent.prior_kv;
  item.query_count = intent.query_count;
  item.emit_policy = to_abi_emit(intent.emit);
  item.token_range = {0, query.size()};
  item.position_range = {0, positions.size()};
  item.sequence_state = source;

  ellm_batch_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_batch_desc));
  desc.model = session.model();
  desc.layout_id = caps.layout_id;
  desc.mode = caps.state_mode;
  desc.items = &item;
  desc.item_count = 1;
  desc.tokens = query.data();
  desc.token_count = query.size();
  desc.positions = positions.data();
  desc.position_count = positions.size();

  // `CheckedBatch` is the sole packed storage: it validates every range and
  // copies the caller's tokens, positions and item metadata before returning.
  auto checked = CheckedBatch::from(session, desc);
  if (!checked) {
    return fail<ExecutionPlan>(checked.error());
  }
  return ok(ExecutionPlan(intent, cursor, std::move(checked).value()));
}

Result<ExecutionPlan> ExecutionPlan::from_scripted(
    StepIntent intent, Cursor cursor, std::uint32_t vocab_size,
    std::uint32_t max_context, std::span<const TokenId> query) {
  if (query.empty()) {
    return fail<ExecutionPlan>(invalid("scripted query is empty"));
  }
  if (intent.query_count != query.size()) {
    return fail<ExecutionPlan>(
        invalid("scripted intent query count does not match the query"));
  }
  if (intent.prior_kv != cursor.committed_kv) {
    return fail<ExecutionPlan>(
        invalid("scripted prior kv does not match the committed cursor"));
  }
  if (cursor.committed_kv > cursor.history_len) {
    return fail<ExecutionPlan>(
        invalid("scripted committed kv exceeds the known history"));
  }
  if (auto supported = check_emission(intent.emit); !supported) {
    return fail<ExecutionPlan>(supported.error());
  }
  const auto end =
      detail::checked_add(static_cast<std::uint64_t>(intent.prior_kv),
                          static_cast<std::uint64_t>(intent.query_count),
                          "scripted plan: position window");
  if (!end) {
    return fail<ExecutionPlan>(invalid("scripted position window overflows"));
  }
  if (end.value() > max_context) {
    return fail<ExecutionPlan>(
        unsupported("scripted query does not fit the context"));
  }
  for (const TokenId token : query) {
    if (token < 0 || static_cast<std::uint32_t>(token) >= vocab_size) {
      return fail<ExecutionPlan>(
          invalid("scripted query token is outside the vocabulary"));
    }
  }
  std::vector<std::uint32_t> positions(query.size());
  for (std::size_t index = 0; index < query.size(); ++index) {
    positions[index] = intent.prior_kv + static_cast<std::uint32_t>(index);
  }

  ellm_batch_item item{};
  item.request.slot = intent.key.slot;
  item.request.generation = intent.key.generation;
  item.epoch = intent.epoch;
  item.prior_kv = intent.prior_kv;
  item.query_count = intent.query_count;
  item.emit_policy = to_abi_emit(intent.emit);
  item.token_range = {0, query.size()};
  item.position_range = {0, positions.size()};
  item.sequence_state = ELLM_HANDLE_INVALID;

  auto checked = CheckedBatch::from_scripted(item, query, positions);
  if (!checked) {
    return fail<ExecutionPlan>(checked.error());
  }
  return ok(ExecutionPlan(intent, cursor, std::move(checked).value()));
}

ExecutionPlan::ExecutionPlan(StepIntent intent, Cursor cursor,
                             CheckedBatch batch) noexcept
    : intent_(intent), cursor_(cursor), batch_(std::move(batch)) {}

ExecutionPlan::~ExecutionPlan() noexcept {
  const PlanReleaseHook hook =
      g_plan_release_hook.load(std::memory_order_acquire);
  if (hook != nullptr && !batch_.tokens().empty()) {
    hook(*this);
  }
}

ellm_batch_desc ExecutionPlan::view() const noexcept { return batch_.view(); }

} // namespace edgellm::execution

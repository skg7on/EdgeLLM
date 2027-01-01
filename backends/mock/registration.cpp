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

// Deterministic mock backend. It has the same dense batch-1 shape as the CPU
// reference backend but loads no weights and emits a synthetic logits row whose
// maximum is at (last_input_id + 1) % vocab. A MockEventStream reports one
// pending poll, then a terminal state that every later poll repeats. Only the
// protocol and ownership are proven here; the CPU backend supplies numerical
// evidence.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <edgellm/backend/mock_events.hpp>
#include <edgellm/backend/registry.hpp>

#include <common/handle_table.hpp>
#include <common/memory_report.hpp>
#include <common/registration_support.hpp>

namespace edgellm {
namespace {

using backend::HandleTable;
using backend::OwnerIdAllocator;

// Synthetic shape shared with the tiny-gqa fixture, used only to derive real
// estimate numbers; the mock loads no weights.
constexpr std::uint32_t kVocabSize = 260;
constexpr std::uint32_t kMaxPositions = 64;
constexpr std::uint32_t kLayers = 2;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 8;
constexpr std::uint32_t kHidden = 32;
constexpr std::size_t kHandleSlots = 64;
// Host metadata the mock charges for a loaded model and a prepared plan, and
// the synthetic selected logits row it reports as output readback.
constexpr std::uint64_t kModelMetadataBytes = 64;
constexpr std::uint64_t kPlanMetadataOverhead = 64;
constexpr std::uint64_t kLogitsBytes =
    static_cast<std::uint64_t>(kVocabSize) * sizeof(float);

[[nodiscard]] std::uint64_t
device_lifetime_of(const OwnerIdAllocator::Lease &lease) noexcept {
  return (static_cast<std::uint64_t>(lease.owner) << 32) |
         static_cast<std::uint64_t>(lease.generation_base);
}

[[nodiscard]] ellm_status abi_status(const Error &error) noexcept {
  return to_abi_status(error.code());
}

[[nodiscard]] bool range_fits(const void *pointer, std::uint64_t count,
                              const ellm_range &range) noexcept {
  if (count != 0 && pointer == nullptr) {
    return false;
  }
  return range.offset <= count && range.length <= count - range.offset;
}

struct ModelState {};

struct SequenceState {
  std::uint32_t prior_kv = 0;
};

struct ReservationState {
  ellm_handle model = ELLM_HANDLE_INVALID;
};

struct PlanState {
  ellm_handle model = ELLM_HANDLE_INVALID;
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_handle sequence = ELLM_HANDLE_INVALID;
  ellm_batch_item item{};
  std::uint64_t epoch = 0;
  std::vector<std::int32_t> tokens;
  std::vector<std::uint32_t> positions;
  // At most one accepted submission per plan, and a back-pointer so verified
  // teardown can still find the event when the caller lost its handle.
  bool submitted = false;
  ellm_handle event = ELLM_HANDLE_INVALID;
};

struct ResultState {
  ellm_handle model = ELLM_HANDLE_INVALID;
  std::uint32_t selection_mode = ELLM_SELECTION_NONE;
  std::vector<ellm_result_item> rows;
  std::vector<float> logits;
};

struct EventState {
  std::vector<MockEventStep> steps;
  MockEventStream stream;
  ellm_handle result = ELLM_HANDLE_INVALID;

  explicit EventState(std::vector<MockEventStep> script)
      : steps(std::move(script)), stream(steps) {}
};

struct Slot {
  std::unique_ptr<ModelState> model;
  std::unique_ptr<SequenceState> sequence;
  std::unique_ptr<ReservationState> reservation;
  std::unique_ptr<PlanState> plan;
  std::unique_ptr<EventState> event;
  std::unique_ptr<ResultState> result;
};

struct DeviceState {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::vector<Slot> slots;
  backend::MemoryTracker memory;

  explicit DeviceState(OwnerIdAllocator::Lease value)
      : lease(value), table(value.owner, value.generation_base, kHandleSlots),
        slots(kHandleSlots), memory(device_lifetime_of(value)) {}
};

struct Instance {
  std::mutex mutex;
  std::unordered_map<std::uint32_t, std::shared_ptr<DeviceState>> devices;
};

Instance &instance() {
  static Instance value;
  return value;
}

[[nodiscard]] std::shared_ptr<DeviceState> find_device(std::uint32_t owner) {
  Instance &registry = instance();
  std::lock_guard<std::mutex> lock(registry.mutex);
  const auto found = registry.devices.find(owner);
  return found == registry.devices.end() ? nullptr : found->second;
}

void erase_device(std::uint32_t owner) {
  Instance &registry = instance();
  std::shared_ptr<DeviceState> removed;
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto found = registry.devices.find(owner);
    if (found != registry.devices.end()) {
      removed = std::move(found->second);
      registry.devices.erase(found);
    }
  }
}

[[nodiscard]] Slot &slot_of(DeviceState &state, ellm_handle handle) noexcept {
  return state.slots[ellm_handle_index(handle)];
}

[[nodiscard]] ellm_status
validate_dense_batch(DeviceState &state, ellm_handle model,
                     const ellm_batch_desc *batch) noexcept {
  if (batch == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (ellm_check_header(&batch->header,
                        static_cast<std::uint32_t>(sizeof(ellm_batch_desc))) !=
      ELLM_STATUS_OK) {
    return ELLM_STATUS_ABI_MISMATCH;
  }
  if (batch->model != model) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (auto valid = state.table.validate(model, HandleKind::model); !valid) {
    return abi_status(valid.error());
  }
  if (batch->mode != ELLM_STATE_MODE_DENSE ||
      batch->layout_id != ELLM_LAYOUT_DENSE) {
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  if (batch->item_count != 1) {
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  if (batch->items == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (batch->token_count != 0 && batch->tokens == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (batch->position_count != 0 && batch->positions == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  const ellm_batch_item &item = batch->items[0];
  if (item.query_count == 0 || item.query_count > kMaxPositions) {
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  if (item.prior_kv > kMaxPositions ||
      item.query_count > kMaxPositions - item.prior_kv) {
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  if (item.token_range.length != item.query_count ||
      item.position_range.length != item.query_count) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (!range_fits(batch->tokens, batch->token_count, item.token_range) ||
      !range_fits(batch->positions, batch->position_count,
                  item.position_range)) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (auto valid = state.table.validate(item.sequence_state,
                                        HandleKind::sequence, model);
      !valid) {
    return abi_status(valid.error());
  }
  return ELLM_STATUS_OK;
}

[[nodiscard]] ellm_model_caps dense_device_caps() noexcept {
  ellm_model_caps caps{};
  caps.header.abi_version = ELLM_ABI_VERSION;
  caps.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  caps.state_mode = ELLM_STATE_MODE_DENSE;
  caps.layout_id = ELLM_LAYOUT_DENSE;
  caps.dtype = ELLM_DTYPE_F32;
  caps.max_batch = 1;
  caps.max_query = kMaxPositions;
  caps.max_context = kMaxPositions;
  caps.page_span = 0;
  // The scripted-fault capability is test-only and does not add an ABI slot; it
  // identifies this backend to the engine even behind a test wrapper.
  caps.feature_flags = ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION |
                       ELLM_FEATURE_MEMORY_REPORT | kScriptedFaultFeature;
  caps.device_memory_limit = 0;
  return caps;
}

[[nodiscard]] ellm_profile_row dense_model_row() noexcept {
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  row.caps = dense_device_caps();
  row.exact_batch = 1;
  row.exact_query = 0;
  row.vocab_size = kVocabSize;
  row.reserved = 0;
  return row;
}

ellm_status open_device_thunk(const ellm_open_device_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->device_out == nullptr || desc->device_ordinal != 0 ||
        desc->reserved != 0) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    OwnerIdAllocator &allocator = OwnerIdAllocator::process();
    auto lease = allocator.acquire();
    if (!lease) {
      return abi_status(lease.error());
    }
    std::shared_ptr<DeviceState> state;
    try {
      state = std::make_shared<DeviceState>(lease.value());
    } catch (...) {
      allocator.release(lease.value().owner, 0);
      throw;
    }
    auto handle = state->table.allocate(HandleKind::device);
    if (!handle) {
      allocator.release(lease.value().owner, 0);
      return abi_status(handle.error());
    }
    Instance &registry = instance();
    try {
      std::lock_guard<std::mutex> lock(registry.mutex);
      registry.devices.emplace(lease.value().owner, std::move(state));
    } catch (...) {
      allocator.release(lease.value().owner, 0);
      throw;
    }
    *desc->device_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

ellm_status probe_thunk(const ellm_probe_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->device));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->device, HandleKind::device);
        !valid) {
      return abi_status(valid.error());
    }
    const ellm_model_caps row = dense_device_caps();
    return backend::write_rows(&row, 1, desc->profiles, desc->capacity,
                               desc->count_out);
  });
}

ellm_status load_model_thunk(const ellm_load_model_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->model_out == nullptr || desc->source == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->device));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->device, HandleKind::device);
        !valid) {
      return abi_status(valid.error());
    }
    const ellm_model_source &source = *desc->source;
    if (ellm_check_header(&source.header, static_cast<std::uint32_t>(
                                              sizeof(ellm_model_source))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    if (source.manifest_path_size == 0 || source.fixture_path_size == 0) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto handle = state->table.allocate(HandleKind::model, desc->device);
    if (!handle) {
      return abi_status(handle.error());
    }
    const auto metadata = state->memory.allocate(
        handle.value(), 0, ELLM_MEMORY_CLASS_HOST, kModelMetadataBytes);
    if (!metadata) {
      (void)state->table.release(handle.value());
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      state->slots[slot].model = std::make_unique<ModelState>();
    } catch (...) {
      (void)state->memory.release(handle.value(), 0, *metadata);
      (void)state->table.release(handle.value());
      throw;
    }
    *desc->model_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

ellm_status model_caps_thunk(const ellm_model_caps_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->model, HandleKind::model);
        !valid) {
      return abi_status(valid.error());
    }
    const ellm_profile_row row = dense_model_row();
    return backend::write_rows(&row, 1, desc->profiles, desc->capacity,
                               desc->count_out);
  });
}

ellm_status
create_sequence_thunk(const ellm_create_sequence_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->sequence_out == nullptr || desc->profile == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->model, HandleKind::model);
        !valid) {
      return abi_status(valid.error());
    }
    if (ellm_check_header(&desc->profile->header,
                          static_cast<std::uint32_t>(
                              sizeof(ellm_profile_row))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    if (ellm_check_header(&desc->profile->caps.header,
                          static_cast<std::uint32_t>(
                              sizeof(ellm_model_caps))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    auto handle = state->table.allocate(HandleKind::sequence, desc->model);
    if (!handle) {
      return abi_status(handle.error());
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      state->slots[slot].sequence = std::make_unique<SequenceState>();
    } catch (...) {
      (void)state->table.release(handle.value());
      throw;
    }
    *desc->sequence_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

ellm_status estimate_thunk(const ellm_estimate_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->batch == nullptr || desc->estimate_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const ellm_status batch_status =
        validate_dense_batch(*state, desc->model, desc->batch);
    if (batch_status != ELLM_STATUS_OK) {
      return batch_status;
    }
    const ellm_batch_item &item = desc->batch->items[0];
    const std::uint64_t query = item.query_count;
    // The private destination holds the full replacement prefix, not just the
    // new tokens: the source prefix stays resident while the candidate grows.
    const std::uint64_t kv_tokens =
        static_cast<std::uint64_t>(item.prior_kv) + query;
    const std::uint64_t kv_bytes = static_cast<std::uint64_t>(kLayers) *
                                   kKvHeads * kHeadDim * kv_tokens * 2u *
                                   sizeof(float);
    // Temporary forward buffers plus the selected output row.
    const std::uint64_t temporary =
        static_cast<std::uint64_t>(kVocabSize) * sizeof(float) +
        query * kHidden * sizeof(float);
    ellm_memory_estimate &estimate = *desc->estimate_out;
    if (ellm_check_header(&estimate.header, static_cast<std::uint32_t>(sizeof(
                                                ellm_memory_estimate))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    estimate.resident_delta = kv_bytes;
    estimate.temporary_peak = temporary;
    estimate.slots = 1;
    estimate.margin = 0;
    return ELLM_STATUS_OK;
  });
}

ellm_status reserve_thunk(const ellm_reserve_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->batch == nullptr || desc->estimate == nullptr ||
        desc->reservation_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const ellm_status batch_status =
        validate_dense_batch(*state, desc->model, desc->batch);
    if (batch_status != ELLM_STATUS_OK) {
      return batch_status;
    }
    if (ellm_check_header(&desc->estimate->header,
                          static_cast<std::uint32_t>(sizeof(
                              ellm_memory_estimate))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    auto handle = state->table.allocate(HandleKind::reservation, desc->model);
    if (!handle) {
      return abi_status(handle.error());
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      auto reservation = std::make_unique<ReservationState>();
      reservation->model = desc->model;
      state->slots[slot].reservation = std::move(reservation);
    } catch (...) {
      (void)state->table.release(handle.value());
      throw;
    }
    *desc->reservation_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

ellm_status prepare_thunk(const ellm_prepare_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->batch == nullptr || desc->plan_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(
            desc->reservation, HandleKind::reservation, desc->model);
        !valid) {
      return abi_status(valid.error());
    }
    const ellm_status batch_status =
        validate_dense_batch(*state, desc->model, desc->batch);
    if (batch_status != ELLM_STATUS_OK) {
      return batch_status;
    }
    const ellm_batch_item &item = desc->batch->items[0];
    // The plan depends directly on both the reservation and the sequence, so
    // neither may be released while it is live.
    auto handle = state->table.allocate(HandleKind::plan, desc->reservation,
                                        item.sequence_state);
    if (!handle) {
      return abi_status(handle.error());
    }
    const std::uint64_t plan_bytes =
        static_cast<std::uint64_t>(item.query_count) *
            (sizeof(std::int32_t) + sizeof(std::uint32_t)) +
        kPlanMetadataOverhead;
    const auto metadata = state->memory.allocate(
        handle.value(), desc->epoch, ELLM_MEMORY_CLASS_HOST, plan_bytes);
    if (!metadata) {
      (void)state->table.release(handle.value());
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      auto plan = std::make_unique<PlanState>();
      plan->model = desc->model;
      plan->reservation = desc->reservation;
      plan->sequence = item.sequence_state;
      plan->item = item;
      plan->epoch = desc->epoch;
      const std::size_t query = item.query_count;
      plan->tokens.assign(desc->batch->tokens + item.token_range.offset,
                          desc->batch->tokens + item.token_range.offset +
                              query);
      plan->positions.assign(
          desc->batch->positions + item.position_range.offset,
          desc->batch->positions + item.position_range.offset + query);
      state->slots[slot].plan = std::move(plan);
    } catch (...) {
      (void)state->memory.release(handle.value(), desc->epoch, *metadata);
      (void)state->table.release(handle.value());
      throw;
    }
    *desc->plan_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

// The synthetic logits row is zero everywhere except the deterministic maximum
// at (last_input_id + 1) % vocab.
[[nodiscard]] std::vector<float> synthetic_logits(std::int32_t last_input) {
  std::vector<float> logits(kVocabSize, 0.0f);
  const std::uint32_t index =
      static_cast<std::uint32_t>(last_input + 1) % kVocabSize;
  logits[index] = 1.0f;
  return logits;
}

ellm_status submit_thunk(const ellm_submit_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const backend::TxRecordStatus tx_status = backend::tx_submit_status(desc);
    if (tx_status == backend::TxRecordStatus::invalid) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (tx_status == backend::TxRecordStatus::absent) {
      // An unextended submit may not publish into the live source; a private
      // destination is mandatory.
      return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
    }
    const ellm_tx_submit_desc &tx = *backend::tx_submit_of(desc);
    // Default the outcome before any work can be transferred.
    *tx.outcome_out = ELLM_TX_UNPROVEN;

    const auto reject_no_work = [&](ellm_status status) {
      *tx.outcome_out = ELLM_TX_NO_WORK;
      return status;
    };

    if (desc->event_out == nullptr) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    const auto state = find_device(ellm_handle_owner(desc->plan));
    if (!state) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    if (auto valid = state->table.validate(desc->plan, HandleKind::plan);
        !valid) {
      return reject_no_work(abi_status(valid.error()));
    }
    Slot &plan_slot = slot_of(*state, desc->plan);
    if (!plan_slot.plan) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    PlanState &plan = *plan_slot.plan;
    if (plan.submitted) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    // The reservation is a direct dependency of the plan; revalidate its
    // identity and liveness before dispatch.
    if (auto valid = state->table.validate(plan.reservation,
                                           HandleKind::reservation, plan.model);
        !valid) {
      return reject_no_work(abi_status(valid.error()));
    }
    if (!slot_of(*state, plan.reservation).reservation) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    // Both sequence generations are validated: the plan's source and the empty
    // private destination.
    if (auto valid = state->table.validate(plan.sequence, HandleKind::sequence,
                                           plan.model);
        !valid) {
      return reject_no_work(abi_status(valid.error()));
    }
    Slot &sequence_slot = slot_of(*state, plan.sequence);
    if (!sequence_slot.sequence) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    SequenceState &sequence = *sequence_slot.sequence;
    if (plan.item.prior_kv != sequence.prior_kv) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    if (tx.candidate == ELLM_HANDLE_INVALID || tx.candidate == plan.sequence) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    if (auto valid = state->table.validate(tx.candidate, HandleKind::sequence,
                                           plan.model);
        !valid) {
      return reject_no_work(abi_status(valid.error()));
    }
    Slot &candidate_slot = slot_of(*state, tx.candidate);
    if (!candidate_slot.sequence) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    SequenceState &candidate = *candidate_slot.sequence;
    // The destination must be empty: a nonempty destination would alias an
    // existing prefix and the write range would no longer be private.
    if (candidate.prior_kv != 0) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    if (plan.item.emit_policy != ELLM_EMIT_NONE &&
        plan.item.emit_policy != ELLM_EMIT_NEXT_TOKEN) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    if (plan.tokens.empty()) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    bool terminal_error = false;
    for (const std::int32_t token : plan.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= kVocabSize) {
        terminal_error = true;
        break;
      }
    }

    // The full replacement prefix is the physical KV allocation the candidate
    // receives on acceptance; a terminal error leaves it unallocated.
    const std::uint64_t kv_tokens =
        static_cast<std::uint64_t>(plan.item.prior_kv) + plan.item.query_count;
    const std::uint64_t kv_bytes = static_cast<std::uint64_t>(kLayers) *
                                   kKvHeads * kHeadDim * kv_tokens * 2u *
                                   sizeof(float);

    // The destination is pinned through the event as a second parent, so neither
    // the empty candidate nor its new state can be released while the command
    // is outstanding.
    std::optional<backend::MemoryTracker::Identity> kv_identity;
    std::optional<backend::MemoryTracker::Identity> logits_identity;
    if (!terminal_error) {
      auto kv = state->memory.allocate(tx.candidate, plan.epoch,
                                       ELLM_MEMORY_CLASS_KV, kv_bytes);
      if (!kv) {
        return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
      }
      kv_identity = *kv;
    }
    auto event_handle =
        state->table.allocate(HandleKind::event, desc->plan, tx.candidate);
    if (!event_handle) {
      if (kv_identity) {
        (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      }
      return abi_status(event_handle.error());
    }
    std::unique_ptr<ResultState> result;
    ellm_handle result_handle = ELLM_HANDLE_INVALID;
    if (!terminal_error) {
      try {
        result = std::make_unique<ResultState>();
        result->model = plan.model;
        const bool emit = plan.item.emit_policy == ELLM_EMIT_NEXT_TOKEN;
        result->selection_mode =
            emit ? ELLM_SELECTION_LOGITS : ELLM_SELECTION_NONE;
        ellm_result_item row{};
        row.request = plan.item.request;
        row.epoch = plan.epoch;
        row.processed_count = plan.item.query_count;
        // The candidate holds the new prefix; the source stays unchanged.
        row.state_disposition = ELLM_STATE_REPLACED;
        if (emit) {
          row.selected.offset = 0;
          row.selected.length = kVocabSize;
          row.selected_count = kVocabSize;
        }
        result->rows.push_back(row);
        result->logits = synthetic_logits(plan.tokens.back());
      } catch (...) {
        if (kv_identity) {
          (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(event_handle.value());
        throw;
      }
      auto allocated =
          state->table.allocate(HandleKind::result, event_handle.value());
      if (!allocated) {
        if (kv_identity) {
          (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(event_handle.value());
        return abi_status(allocated.error());
      }
      result_handle = allocated.value();
      result->rows[0].selected_data =
          result->selection_mode == ELLM_SELECTION_LOGITS ? result_handle
                                                          : ELLM_HANDLE_INVALID;
      auto logits = state->memory.allocate(
          result_handle, plan.epoch, ELLM_MEMORY_CLASS_EXECUTION, kLogitsBytes);
      if (!logits) {
        if (kv_identity) {
          (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(result_handle);
        (void)state->table.release(event_handle.value());
        return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
      }
      logits_identity = *logits;
    }

    try {
      std::vector<MockEventStep> script;
      if (terminal_error) {
        script = {{CompletionState::pending, StatusCode::ok, 0},
                  {CompletionState::error, StatusCode::invalid_argument, 0}};
      } else {
        script = {{CompletionState::pending, StatusCode::ok, 0},
                  {CompletionState::ok, StatusCode::ok, 0}};
      }
      auto event = std::make_unique<EventState>(std::move(script));
      event->result = result_handle;
      if (result) {
        state->slots[ellm_handle_index(result_handle)].result =
            std::move(result);
      }
      state->slots[ellm_handle_index(event_handle.value())].event =
          std::move(event);
    } catch (...) {
      if (logits_identity && result_handle != ELLM_HANDLE_INVALID) {
        (void)state->memory.release(result_handle, plan.epoch,
                                    *logits_identity);
      }
      if (kv_identity) {
        (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      }
      if (result_handle != ELLM_HANDLE_INVALID) {
        (void)state->table.release(result_handle);
      }
      (void)state->table.release(event_handle.value());
      throw;
    }

    // Stage the new prefix in the private destination only. A terminal error
    // leaves both sequences untouched.
    if (!terminal_error) {
      candidate.prior_kv = plan.item.prior_kv + plan.item.query_count;
    }
    plan.submitted = true;
    plan.event = event_handle.value();
    *tx.outcome_out = ELLM_TX_ACCEPTED;
    *desc->event_out = event_handle.value();
    return ELLM_STATUS_OK;
  });
}

ellm_status poll_thunk(const ellm_poll_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->completion_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->event));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->event, HandleKind::event);
        !valid) {
      return abi_status(valid.error());
    }
    const auto &event = slot_of(*state, desc->event).event;
    if (!event) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    ellm_completion &completion = *desc->completion_out;
    // Validate before polling so a rejected call does not advance the script.
    if (ellm_check_header(&completion.header, static_cast<std::uint32_t>(
                                                  sizeof(ellm_completion))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    const MockEventPoll step = event->stream.poll();
    completion.operation_status = to_abi_status(step.operation_status);
    switch (step.state) {
    case CompletionState::ok:
      completion.completion_state = ELLM_COMPLETION_OK;
      completion.result = event->result;
      break;
    case CompletionState::error:
      completion.completion_state = ELLM_COMPLETION_ERROR;
      completion.result = ELLM_HANDLE_INVALID;
      break;
    default:
      completion.completion_state = ELLM_COMPLETION_PENDING;
      completion.operation_status = ELLM_STATUS_OK;
      completion.result = ELLM_HANDLE_INVALID;
      break;
    }
    return ELLM_STATUS_OK;
  });
}

ellm_status read_result_thunk(const ellm_read_result_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->items_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->result));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->result, HandleKind::result);
        !valid) {
      return abi_status(valid.error());
    }
    const auto &result = slot_of(*state, desc->result).result;
    if (!result) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    ellm_result_desc &out = *desc->items_out;
    if (ellm_check_header(&out.header, static_cast<std::uint32_t>(
                                           sizeof(ellm_result_desc))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    out.model = result->model;
    out.selection_mode = result->selection_mode;
    const std::size_t count = result->rows.size();
    out.item_count = count;
    if (count != 0 && out.items == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (out.item_capacity < count) {
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    for (std::size_t index = 0; index < count; ++index) {
      out.items[index] = result->rows[index];
      if (result->selection_mode == ELLM_SELECTION_LOGITS) {
        out.items[index].selected_data = desc->result;
      }
    }
    return ELLM_STATUS_OK;
  });
}

ellm_status
read_selection_thunk(const ellm_read_selection_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->written_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->result));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->result, HandleKind::result);
        !valid) {
      return abi_status(valid.error());
    }
    const auto &result = slot_of(*state, desc->result).result;
    if (!result) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    *desc->written_out = 0;
    if (desc->selection_mode != result->selection_mode) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (desc->selection_mode != ELLM_SELECTION_LOGITS) {
      return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
    }
    if (desc->logits == nullptr || desc->range.offset > result->logits.size()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const std::uint64_t available =
        static_cast<std::uint64_t>(result->logits.size()) - desc->range.offset;
    const std::uint64_t count =
        std::min({desc->range.length, desc->capacity, available});
    for (std::uint64_t index = 0; index < count; ++index) {
      desc->logits[index] =
          result->logits[static_cast<std::size_t>(desc->range.offset + index)];
    }
    *desc->written_out = count;
    return ELLM_STATUS_OK;
  });
}

ellm_status release_thunk(const ellm_release_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->kind != ellm_handle_kind(desc->handle)) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const std::uint32_t owner = ellm_handle_owner(desc->handle);
    const auto state = find_device(owner);
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const std::uint32_t kind = ellm_handle_kind(desc->handle);
    const std::uint32_t index = ellm_handle_index(desc->handle);
    if (index >= state->slots.size()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto released = state->table.release(desc->handle);
    if (!released) {
      return abi_status(released.error());
    }
    if (kind == ELLM_HANDLE_DEVICE) {
      (void)state->memory.release_all(desc->handle, 0);
    } else {
      (void)state->memory.release_subject(desc->handle, 0);
    }
    state->slots[index] = Slot{};
    if (kind == ELLM_HANDLE_DEVICE) {
      const std::uint32_t high = state->table.generation_high_water();
      erase_device(owner);
      OwnerIdAllocator::process().release(owner, high);
    }
    return ELLM_STATUS_OK;
  });
}

ellm_status telemetry_thunk(const ellm_telemetry_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const backend::ReportExtensionStatus extension =
        backend::report_extension_status(desc);
    if (extension == backend::ReportExtensionStatus::invalid) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->device));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->device, HandleKind::device);
        !valid) {
      return abi_status(valid.error());
    }
    if (extension == backend::ReportExtensionStatus::present) {
      const ellm_memory_report_desc &report = *backend::memory_report_of(desc);
      switch (report.tag) {
      case ELLM_MEMORY_REPORT_QUOTE_LOAD: {
        if (!backend::valid_quote_source(report.source)) {
          return ELLM_STATUS_INVALID_ARGUMENT;
        }
        return backend::write_quote(report.estimate_out, kModelMetadataBytes, 0,
                                    0, 0);
      }
      case ELLM_MEMORY_REPORT_CHANGES:
        return state->memory.copy_changes(report);
      case ELLM_MEMORY_REPORT_SAMPLE: {
        if (report.sample_out == nullptr) {
          return ELLM_STATUS_INVALID_ARGUMENT;
        }
        ellm_memory_sample &sample = *report.sample_out;
        if (ellm_check_header(&sample.header, static_cast<std::uint32_t>(sizeof(
                                                  ellm_memory_sample))) !=
            ELLM_STATUS_OK) {
          return ELLM_STATUS_ABI_MISMATCH;
        }
        state->memory.fill_sample(sample);
        return ELLM_STATUS_OK;
      }
      default:
        return ELLM_STATUS_INVALID_ARGUMENT;
      }
    }
    if (desc->telemetry_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    ellm_telemetry &out = *desc->telemetry_out;
    if (ellm_check_header(&out.header,
                          static_cast<std::uint32_t>(sizeof(ellm_telemetry))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    out.live_devices = 1;
    out.live_models = 0;
    out.live_sequences = 0;
    out.live_reservations = 0;
    out.live_plans = 0;
    out.live_events = 0;
    out.live_results = 0;
    for (const Slot &slot : state->slots) {
      out.live_models += slot.model ? 1u : 0u;
      out.live_sequences += slot.sequence ? 1u : 0u;
      out.live_reservations += slot.reservation ? 1u : 0u;
      out.live_plans += slot.plan ? 1u : 0u;
      out.live_events += slot.event ? 1u : 0u;
      out.live_results += slot.result ? 1u : 0u;
    }
    out.resident_bytes = state->memory.live_bytes();
    out.peak_bytes = state->memory.peak_bytes();
    return ELLM_STATUS_OK;
  });
}

ellm_status drain_thunk(const ellm_drain_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const backend::TxRecordStatus tx_status = backend::tx_teardown_status(desc);
    if (tx_status == backend::TxRecordStatus::invalid) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const auto state = find_device(ellm_handle_owner(desc->device));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->device, HandleKind::device);
        !valid) {
      return abi_status(valid.error());
    }
    if (tx_status == backend::TxRecordStatus::present) {
      // An explicit teardown stops pending work and reclaims unreachable
      // children: events and results whose handles the caller lost. Parent
      // records the owner still holds are then released by the owner
      // child-first. Proof is reported only after those children are gone.
      const std::size_t cleared =
          state->table.release_kinds({HandleKind::event, HandleKind::result});
      for (Slot &slot : state->slots) {
        if (slot.event) {
          slot.event.reset();
        }
        if (slot.result) {
          slot.result.reset();
        }
      }
      (void)cleared;
      // The production mock still does not claim context destruction by
      // itself; the test wrapper reports proof only after independently
      // confirming no events or results remain live in telemetry.
      *backend::tx_teardown_of(desc)->destroyed_out = 0;
    }
    return ELLM_STATUS_OK;
  });
}

[[nodiscard]] ellm_backend_api mock_api() noexcept {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_backend_api));
  api.provided_features = ELLM_FEATURE_TRANSACTION | ELLM_FEATURE_MEMORY_REPORT;
  api.open_device = &open_device_thunk;
  api.probe = &probe_thunk;
  api.load_model = &load_model_thunk;
  api.model_caps = &model_caps_thunk;
  api.create_sequence = &create_sequence_thunk;
  api.reserve = &reserve_thunk;
  api.estimate = &estimate_thunk;
  api.prepare = &prepare_thunk;
  api.submit = &submit_thunk;
  api.poll = &poll_thunk;
  api.read_result = &read_result_thunk;
  api.read_selection = &read_selection_thunk;
  api.release = &release_thunk;
  api.telemetry = &telemetry_thunk;
  api.drain = &drain_thunk;
  api.snapshot = nullptr;
  api.share = nullptr;
  api.copy = nullptr;
  api.rollback = nullptr;
  api.device_sampling = nullptr;
  return api;
}

} // namespace

Result<void> register_mock(BackendRegistry &registry) {
  (void)instance();
  return registry.add(
      BackendDescriptor{.id = "mock", .device = "cpu", .api = mock_api()});
}

} // namespace edgellm

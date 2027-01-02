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
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <edgellm/backend/mock_events.hpp>
#include <edgellm/backend/registry.hpp>

#include <common/handle_table.hpp>
#include <common/memory_report.hpp>
#include <common/registration_support.hpp>
#include <mock/memory.hpp>

namespace edgellm {
namespace {

using backend::HandleTable;
using backend::OwnerIdAllocator;
using mock::BackingId;
using mock::CommandKey;
using mock::Fault;
using mock::kHandleKindCount;
using mock::Phase;
using mock::Simulation;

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
  CommandKey key{};
};

struct ReservationState {
  ellm_handle model = ELLM_HANDLE_INVALID;
  CommandKey key{};
};

struct PlanState {
  ellm_handle model = ELLM_HANDLE_INVALID;
  ellm_handle reservation = ELLM_HANDLE_INVALID;
  ellm_handle sequence = ELLM_HANDLE_INVALID;
  ellm_batch_item item{};
  std::uint64_t epoch = 0;
  CommandKey key{};
  std::vector<std::int32_t> tokens;
  std::vector<std::uint32_t> positions;
  // At most one accepted submission per plan, and a back-pointer so verified
  // teardown can still find the event when the caller lost its handle.
  bool submitted = false;
  ellm_handle event = ELLM_HANDLE_INVALID;
};

struct ResultState {
  ellm_handle model = ELLM_HANDLE_INVALID;
  ellm_handle handle = ELLM_HANDLE_INVALID;
  CommandKey key{};
  std::uint32_t selection_mode = ELLM_SELECTION_NONE;
  std::vector<ellm_result_item> rows;
  std::vector<float> logits;
};

struct EventState {
  std::vector<MockEventStep> steps;
  MockEventStream stream;
  ellm_handle result = ELLM_HANDLE_INVALID;
  ellm_handle event = ELLM_HANDLE_INVALID;
  ellm_handle candidate = ELLM_HANDLE_INVALID;
  CommandKey key{};
  std::uint32_t query_count = 0;
  // Programmable boundary behaviour. Each flag is applied once per event.
  std::uint32_t delayed_polls = 0;
  std::uint32_t timeout_polls = 0;
  bool never_ready = false;
  bool device_lost = false;
  bool partial_write = false;
  bool bad_processed_count = false;
  bool bad_generation = false;
  bool bad_epoch = false;
  bool completed = false;
  bool poll_fault_checked = false;
  // Simultaneous temporary scratch held until the fenced completion or the
  // event's own physical release.
  std::optional<backend::MemoryTracker::Identity> scratch;
  ellm_handle scratch_subject = ELLM_HANDLE_INVALID;
  std::uint64_t scratch_serial = 0;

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

// One allocation mirrored between the M2.04 allocation table (the physical
// source of truth) and the simulation budget that enforces the device cap.
struct TrackedBacking {
  BackingId backing{};
  ellm_handle subject = ELLM_HANDLE_INVALID;
  std::uint64_t subject_serial = 0;
  backend::MemoryTracker::Identity identity{};
};

struct DeviceState {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::vector<Slot> slots;
  backend::MemoryTracker memory;
  // Optional finite-capacity simulation bound by the worker before open.
  std::shared_ptr<Simulation> simulation;
  std::uint64_t next_backing = 1;
  std::map<std::uint64_t, TrackedBacking> tracked;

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

[[nodiscard]] CommandKey
key_from_batch(DeviceState &state, const ellm_batch_desc &batch,
               std::uint64_t fallback_epoch = 0) noexcept {
  CommandKey key{};
  if (batch.items != nullptr && batch.item_count > 0) {
    const ellm_batch_item &item = batch.items[0];
    const std::uint64_t epoch = item.epoch != 0 ? item.epoch : fallback_epoch;
    if (state.simulation) {
      return state.simulation->resolve_command(item.request.slot,
                                               item.request.generation, epoch);
    }
    key.request = static_cast<std::uint64_t>(item.request.slot) + 1;
    key.step = epoch;
  } else {
    key.step = fallback_epoch;
  }
  return key;
}

[[nodiscard]] CommandKey key_for_handle(DeviceState &state,
                                        ellm_handle handle) noexcept {
  if (handle == ELLM_HANDLE_INVALID ||
      ellm_handle_index(handle) >= state.slots.size()) {
    return CommandKey{};
  }
  Slot &slot = state.slots[ellm_handle_index(handle)];
  switch (ellm_handle_kind(handle)) {
  case ELLM_HANDLE_PLAN:
    return slot.plan ? slot.plan->key : CommandKey{};
  case ELLM_HANDLE_EVENT:
    return slot.event ? slot.event->key : CommandKey{};
  case ELLM_HANDLE_RESULT:
    return slot.result ? slot.result->key : CommandKey{};
  case ELLM_HANDLE_SEQUENCE:
    return slot.sequence ? slot.sequence->key : CommandKey{};
  case ELLM_HANDLE_RESERVATION:
    return slot.reservation ? slot.reservation->key : CommandKey{};
  default:
    return CommandKey{};
  }
}

void publish_observation(DeviceState &state) noexcept {
  if (!state.simulation) {
    return;
  }
  std::array<std::uint64_t, kHandleKindCount> handles{};
  handles[0] = 1; // the open device itself
  std::uint64_t active_leases = 0;
  for (const Slot &slot : state.slots) {
    handles[1] += slot.model ? 1u : 0u;
    handles[2] += slot.sequence ? 1u : 0u;
    handles[3] += slot.reservation ? 1u : 0u;
    handles[4] += slot.plan ? 1u : 0u;
    handles[5] += slot.event ? 1u : 0u;
    handles[6] += slot.result ? 1u : 0u;
    if (slot.event) {
      ++active_leases;
    }
  }
  state.simulation->observe_device(
      state.memory.live_bytes(), state.memory.peak_bytes(),
      state.memory.live_allocations(), 0, handles, active_leases);
}

void publish_closed(DeviceState &state) noexcept {
  if (!state.simulation) {
    return;
  }
  const std::array<std::uint64_t, kHandleKindCount> handles{};
  state.simulation->observe_device(
      state.memory.live_bytes(), state.memory.peak_bytes(),
      state.memory.live_allocations(), 0, handles, 0);
}

[[nodiscard]] std::optional<backend::MemoryTracker::Identity>
tracked_allocate(DeviceState &state, ellm_handle subject,
                 std::uint64_t subject_serial, std::uint32_t class_id,
                 std::uint64_t capacity) {
  if (!state.simulation) {
    return state.memory.allocate(subject, subject_serial, class_id, capacity);
  }
  const BackingId backing{state.next_backing++, 1};
  if (!state.simulation->acquire(backing, capacity)) {
    publish_observation(state);
    return std::nullopt;
  }
  auto identity =
      state.memory.allocate(subject, subject_serial, class_id, capacity);
  if (!identity) {
    (void)state.simulation->release(backing);
    publish_observation(state);
    return std::nullopt;
  }
  TrackedBacking entry;
  entry.backing = backing;
  entry.subject = subject;
  entry.subject_serial = subject_serial;
  entry.identity = *identity;
  state.tracked[identity->index] = entry;
  publish_observation(state);
  return identity;
}

bool tracked_release(DeviceState &state, ellm_handle subject,
                     std::uint64_t subject_serial,
                     const backend::MemoryTracker::Identity &identity) {
  const bool released = state.memory.release(subject, subject_serial, identity);
  if (!released) {
    return false;
  }
  if (state.simulation) {
    const auto found = state.tracked.find(identity.index);
    if (found != state.tracked.end() &&
        found->second.identity.generation == identity.generation) {
      (void)state.simulation->release(found->second.backing);
      state.tracked.erase(found);
    }
    publish_observation(state);
  }
  return true;
}

std::size_t tracked_release_subject(DeviceState &state, ellm_handle subject,
                                    std::uint64_t subject_serial) {
  if (!state.simulation) {
    return state.memory.release_subject(subject, subject_serial);
  }
  std::vector<TrackedBacking> matching;
  for (const auto &[index, entry] : state.tracked) {
    (void)index;
    if (entry.subject == subject) {
      matching.push_back(entry);
    }
  }
  std::size_t released = 0;
  for (const TrackedBacking &entry : matching) {
    if (state.memory.release(entry.subject, entry.subject_serial,
                             entry.identity)) {
      (void)state.simulation->release(entry.backing);
      state.tracked.erase(entry.identity.index);
      ++released;
    }
  }
  publish_observation(state);
  return released;
}

std::size_t tracked_release_all(DeviceState &state, ellm_handle subject,
                                std::uint64_t subject_serial) {
  if (!state.simulation) {
    return state.memory.release_all(subject, subject_serial);
  }
  std::vector<TrackedBacking> entries;
  entries.reserve(state.tracked.size());
  for (const auto &[index, entry] : state.tracked) {
    (void)index;
    entries.push_back(entry);
  }
  std::size_t released = 0;
  for (const TrackedBacking &entry : entries) {
    if (state.memory.release(subject, subject_serial, entry.identity)) {
      (void)state.simulation->release(entry.backing);
      state.tracked.erase(entry.identity.index);
      ++released;
    }
  }
  publish_observation(state);
  return released;
}

[[nodiscard]] std::optional<Fault> take_fault(DeviceState &state,
                                              CommandKey key, Phase phase) {
  if (!state.simulation) {
    return std::nullopt;
  }
  return state.simulation->take(key, phase);
}

void apply_result_fault(DeviceState &state, EventState &event, Fault fault) {
  if (event.result == ELLM_HANDLE_INVALID) {
    return;
  }
  ResultState *result = slot_of(state, event.result).result.get();
  if (result == nullptr || result->rows.empty()) {
    return;
  }
  switch (fault) {
  case Fault::partial_write:
    event.partial_write = true;
    result->rows[0].state_disposition = ELLM_STATE_PRESERVED;
    result->rows[0].processed_count =
        event.query_count > 0 ? event.query_count - 1 : 0;
    if (event.candidate != ELLM_HANDLE_INVALID) {
      Slot &candidate_slot = slot_of(state, event.candidate);
      if (candidate_slot.sequence) {
        candidate_slot.sequence->prior_kv = 0;
      }
    }
    break;
  case Fault::bad_processed_count:
    event.bad_processed_count = true;
    result->rows[0].processed_count = event.query_count + 1;
    break;
  case Fault::bad_generation:
    event.bad_generation = true;
    result->rows[0].request.generation += 1;
    break;
  case Fault::bad_epoch:
    event.bad_epoch = true;
    result->rows[0].epoch += 1;
    break;
  default:
    break;
  }
}

bool apply_event_fault(DeviceState &state, EventState &event, Fault fault) {
  switch (fault) {
  case Fault::delayed_ready:
    event.delayed_polls = 3;
    return true;
  case Fault::poll_timeout:
    event.timeout_polls = 3;
    return true;
  case Fault::lost_event:
    event.never_ready = true;
    return true;
  case Fault::device_lost:
    event.device_lost = true;
    return true;
  case Fault::partial_write:
  case Fault::bad_processed_count:
  case Fault::bad_generation:
  case Fault::bad_epoch:
    apply_result_fault(state, event, fault);
    return true;
  default:
    return false;
  }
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
  // A scoped simulation binding is consumed once by the next open on this
  // thread, including a failed open, so an uninstrumented mock stays plain.
  auto bound_simulation = mock::detail::take_bound_simulation();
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
    if (bound_simulation) {
      state->simulation = std::move(*bound_simulation);
    }
    DeviceState *raw_state = state.get();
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
    publish_observation(*raw_state);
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
    const auto metadata = tracked_allocate(
        *state, handle.value(), 0, ELLM_MEMORY_CLASS_HOST, kModelMetadataBytes);
    if (!metadata) {
      (void)state->table.release(handle.value());
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      state->slots[slot].model = std::make_unique<ModelState>();
    } catch (...) {
      (void)tracked_release(*state, handle.value(), 0, *metadata);
      (void)state->table.release(handle.value());
      throw;
    }
    publish_observation(*state);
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
    publish_observation(*state);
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
    if (auto fault = take_fault(*state, key_from_batch(*state, *desc->batch),
                                Phase::estimate)) {
      if (*fault == Fault::oom) {
        return ELLM_STATUS_RESOURCE_EXHAUSTED;
      }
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
    const CommandKey key = key_from_batch(*state, *desc->batch);
    if (auto fault = take_fault(*state, key, Phase::reserve)) {
      if (*fault == Fault::oom) {
        return ELLM_STATUS_RESOURCE_EXHAUSTED;
      }
    }
    auto handle = state->table.allocate(HandleKind::reservation, desc->model);
    if (!handle) {
      return abi_status(handle.error());
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      auto reservation = std::make_unique<ReservationState>();
      reservation->model = desc->model;
      reservation->key = key;
      state->slots[slot].reservation = std::move(reservation);
    } catch (...) {
      (void)state->table.release(handle.value());
      throw;
    }
    publish_observation(*state);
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
    const CommandKey key = key_from_batch(*state, *desc->batch, desc->epoch);
    if (auto fault = take_fault(*state, key, Phase::prepare)) {
      if (*fault == Fault::failed_prepare || *fault == Fault::oom) {
        return ELLM_STATUS_RESOURCE_EXHAUSTED;
      }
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
    const auto metadata = tracked_allocate(*state, handle.value(), desc->epoch,
                                           ELLM_MEMORY_CLASS_HOST, plan_bytes);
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
      plan->key = key;
      const std::size_t query = item.query_count;
      plan->tokens.assign(desc->batch->tokens + item.token_range.offset,
                          desc->batch->tokens + item.token_range.offset +
                              query);
      plan->positions.assign(
          desc->batch->positions + item.position_range.offset,
          desc->batch->positions + item.position_range.offset + query);
      state->slots[slot].plan = std::move(plan);
    } catch (...) {
      (void)tracked_release(*state, handle.value(), desc->epoch, *metadata);
      (void)state->table.release(handle.value());
      throw;
    }
    publish_observation(*state);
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
    // The simultaneous temporary bytes for this shape: hidden-state scratch
    // plus the selected logits row.
    const std::uint64_t scratch_bytes =
        static_cast<std::uint64_t>(plan.item.query_count) * kHidden *
        sizeof(float);
    candidate.key = plan.key;

    const CommandKey submit_key = plan.key;
    const auto submit_fault = take_fault(*state, submit_key, Phase::submit);
    if (submit_fault) {
      switch (*submit_fault) {
      case Fault::submit_no_work:
        return reject_no_work(ELLM_STATUS_UNSUPPORTED_CAPABILITY);
      case Fault::cancelled:
        return reject_no_work(ELLM_STATUS_CANCELLED);
      case Fault::oom: {
        // Fail after the first successful allocation and refund it only after
        // its physical release: no unpublished candidate escapes.
        if (!terminal_error) {
          auto kv = tracked_allocate(*state, tx.candidate, plan.epoch,
                                     ELLM_MEMORY_CLASS_KV, kv_bytes);
          if (kv) {
            (void)tracked_release(*state, tx.candidate, plan.epoch, *kv);
          }
        }
        return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
      }
      default:
        break;
      }
    }
    const bool partial_write_fault =
        submit_fault && *submit_fault == Fault::partial_write;

    // The destination is pinned through the event as a second parent, so neither
    // the empty candidate nor its new state can be released while the command
    // is outstanding.
    std::optional<backend::MemoryTracker::Identity> kv_identity;
    std::optional<backend::MemoryTracker::Identity> logits_identity;
    std::optional<backend::MemoryTracker::Identity> scratch_identity;
    if (!terminal_error) {
      auto kv = tracked_allocate(*state, tx.candidate, plan.epoch,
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
        (void)tracked_release(*state, tx.candidate, plan.epoch, *kv_identity);
      }
      return abi_status(event_handle.error());
    }
    std::unique_ptr<ResultState> result;
    ellm_handle result_handle = ELLM_HANDLE_INVALID;
    if (!terminal_error) {
      try {
        result = std::make_unique<ResultState>();
        result->model = plan.model;
        result->key = plan.key;
        const bool emit = plan.item.emit_policy == ELLM_EMIT_NEXT_TOKEN;
        result->selection_mode =
            emit ? ELLM_SELECTION_LOGITS : ELLM_SELECTION_NONE;
        ellm_result_item row{};
        row.request = plan.item.request;
        row.epoch = plan.epoch;
        row.processed_count =
            partial_write_fault
                ? (plan.item.query_count > 0 ? plan.item.query_count - 1 : 0)
                : plan.item.query_count;
        // The candidate holds the new prefix; the source stays unchanged.
        row.state_disposition =
            partial_write_fault ? ELLM_STATE_PRESERVED : ELLM_STATE_REPLACED;
        if (emit) {
          row.selected.offset = 0;
          row.selected.length = kVocabSize;
          row.selected_count = kVocabSize;
        }
        if (submit_fault && *submit_fault == Fault::bad_processed_count) {
          row.processed_count = plan.item.query_count + 1;
        } else if (submit_fault && *submit_fault == Fault::bad_generation) {
          row.request.generation += 1;
        } else if (submit_fault && *submit_fault == Fault::bad_epoch) {
          row.epoch += 1;
        }
        result->rows.push_back(row);
        result->logits = synthetic_logits(plan.tokens.back());
      } catch (...) {
        if (kv_identity) {
          (void)tracked_release(*state, tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(event_handle.value());
        throw;
      }
      auto allocated =
          state->table.allocate(HandleKind::result, event_handle.value());
      if (!allocated) {
        if (kv_identity) {
          (void)tracked_release(*state, tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(event_handle.value());
        return abi_status(allocated.error());
      }
      result_handle = allocated.value();
      result->handle = result_handle;
      result->rows[0].selected_data =
          result->selection_mode == ELLM_SELECTION_LOGITS ? result_handle
                                                          : ELLM_HANDLE_INVALID;
      auto logits = tracked_allocate(*state, result_handle, plan.epoch,
                                     ELLM_MEMORY_CLASS_EXECUTION, kLogitsBytes);
      if (!logits) {
        if (kv_identity) {
          (void)tracked_release(*state, tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(result_handle);
        (void)state->table.release(event_handle.value());
        return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
      }
      logits_identity = *logits;
      auto scratch =
          tracked_allocate(*state, event_handle.value(), plan.epoch,
                           ELLM_MEMORY_CLASS_EXECUTION, scratch_bytes);
      if (!scratch) {
        (void)tracked_release(*state, result_handle, plan.epoch,
                              *logits_identity);
        if (kv_identity) {
          (void)tracked_release(*state, tx.candidate, plan.epoch, *kv_identity);
        }
        (void)state->table.release(result_handle);
        (void)state->table.release(event_handle.value());
        return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
      }
      scratch_identity = *scratch;
    }

    try {
      std::vector<MockEventStep> script;
      if (terminal_error) {
        script = {{CompletionState::pending, StatusCode::ok, 0},
                  {CompletionState::error, StatusCode::invalid_argument, 0}};
      } else if (partial_write_fault) {
        script = {{CompletionState::pending, StatusCode::ok, 0},
                  {CompletionState::error, StatusCode::io_error, 0}};
      } else {
        script = {{CompletionState::pending, StatusCode::ok, 0},
                  {CompletionState::ok, StatusCode::ok, 0}};
      }
      auto event = std::make_unique<EventState>(std::move(script));
      event->result = result_handle;
      event->event = event_handle.value();
      event->candidate = tx.candidate;
      event->key = plan.key;
      event->query_count = plan.item.query_count;
      if (scratch_identity) {
        event->scratch = *scratch_identity;
        event->scratch_subject = event_handle.value();
        event->scratch_serial = plan.epoch;
      }
      if (submit_fault) {
        switch (*submit_fault) {
        case Fault::delayed_ready:
          event->delayed_polls = 3;
          break;
        case Fault::poll_timeout:
          event->timeout_polls = 3;
          break;
        case Fault::lost_event:
          event->never_ready = true;
          break;
        case Fault::device_lost:
          event->device_lost = true;
          break;
        case Fault::partial_write:
          event->partial_write = true;
          break;
        case Fault::bad_processed_count:
          event->bad_processed_count = true;
          break;
        case Fault::bad_generation:
          event->bad_generation = true;
          break;
        case Fault::bad_epoch:
          event->bad_epoch = true;
          break;
        default:
          break;
        }
      }
      if (result) {
        state->slots[ellm_handle_index(result_handle)].result =
            std::move(result);
      }
      state->slots[ellm_handle_index(event_handle.value())].event =
          std::move(event);
    } catch (...) {
      if (scratch_identity) {
        (void)tracked_release(*state, event_handle.value(), plan.epoch,
                              *scratch_identity);
      }
      if (logits_identity && result_handle != ELLM_HANDLE_INVALID) {
        (void)tracked_release(*state, result_handle, plan.epoch,
                              *logits_identity);
      }
      if (kv_identity) {
        (void)tracked_release(*state, tx.candidate, plan.epoch, *kv_identity);
      }
      if (result_handle != ELLM_HANDLE_INVALID) {
        (void)state->table.release(result_handle);
      }
      (void)state->table.release(event_handle.value());
      throw;
    }

    // Stage the new prefix in the private destination only. A terminal error
    // or a fenced partial write leaves both sequences untouched.
    if (!terminal_error && !partial_write_fault) {
      candidate.prior_kv = plan.item.prior_kv + plan.item.query_count;
    }
    plan.submitted = true;
    plan.event = event_handle.value();
    *tx.outcome_out = ELLM_TX_ACCEPTED;
    *desc->event_out = event_handle.value();
    publish_observation(*state);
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
    EventState &event_state = *event;
    if (!event_state.poll_fault_checked) {
      event_state.poll_fault_checked = true;
      if (auto fault = take_fault(*state, event_state.key, Phase::poll)) {
        (void)apply_event_fault(*state, event_state, *fault);
      }
    }
    if (event_state.timeout_polls > 0) {
      --event_state.timeout_polls;
      return ELLM_STATUS_TIMEOUT;
    }
    if (!event_state.completed &&
        (event_state.never_ready || event_state.delayed_polls > 0)) {
      if (!event_state.never_ready) {
        --event_state.delayed_polls;
      }
      completion.completion_state = ELLM_COMPLETION_PENDING;
      completion.operation_status = ELLM_STATUS_OK;
      completion.result = ELLM_HANDLE_INVALID;
      return ELLM_STATUS_OK;
    }
    const MockEventPoll step = event_state.stream.poll();
    const bool terminal_step = step.state != CompletionState::pending;
    if (terminal_step && !event_state.completed) {
      event_state.completed = true;
      if (!event_state.device_lost && event_state.scratch) {
        (void)tracked_release(*state, event_state.scratch_subject,
                              event_state.scratch_serial, *event_state.scratch);
        event_state.scratch.reset();
      }
    }
    completion.operation_status = to_abi_status(step.operation_status);
    if (event_state.device_lost) {
      completion.completion_state = ELLM_COMPLETION_ERROR;
      completion.operation_status = ELLM_STATUS_DEVICE_LOST;
      completion.result = ELLM_HANDLE_INVALID;
      return ELLM_STATUS_OK;
    }
    if (step.state == CompletionState::ok && event_state.partial_write) {
      completion.completion_state = ELLM_COMPLETION_ERROR;
      completion.operation_status = ELLM_STATUS_IO_ERROR;
      completion.result = event_state.result;
      return ELLM_STATUS_OK;
    }
    switch (step.state) {
    case CompletionState::ok:
      completion.completion_state = ELLM_COMPLETION_OK;
      completion.result = event_state.result;
      break;
    case CompletionState::error:
      completion.completion_state = ELLM_COMPLETION_ERROR;
      completion.operation_status = event_state.partial_write
                                        ? to_abi_status(StatusCode::io_error)
                                        : completion.operation_status;
      completion.result =
          event_state.partial_write ? event_state.result : ELLM_HANDLE_INVALID;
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
    if (auto fault = take_fault(*state, key_for_handle(*state, desc->result),
                                Phase::read_result)) {
      if (*fault == Fault::device_lost) {
        return ELLM_STATUS_DEVICE_LOST;
      }
      if (*fault == Fault::oom) {
        return ELLM_STATUS_RESOURCE_EXHAUSTED;
      }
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
    if (auto fault = take_fault(*state, key_for_handle(*state, desc->handle),
                                Phase::release)) {
      if (*fault == Fault::refused_close) {
        state->simulation->record_refused_close();
        return ELLM_STATUS_RESOURCE_EXHAUSTED;
      }
      if (*fault == Fault::device_lost) {
        return ELLM_STATUS_DEVICE_LOST;
      }
    }
    auto released = state->table.release(desc->handle);
    if (!released) {
      return abi_status(released.error());
    }
    if (kind == ELLM_HANDLE_DEVICE) {
      (void)tracked_release_all(*state, desc->handle, 0);
    } else {
      (void)tracked_release_subject(*state, desc->handle, 0);
    }
    state->slots[index] = Slot{};
    if (kind == ELLM_HANDLE_DEVICE) {
      publish_closed(*state);
      const std::uint32_t high = state->table.generation_high_water();
      erase_device(owner);
      OwnerIdAllocator::process().release(owner, high);
    } else {
      publish_observation(*state);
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
      if (auto fault = take_fault(*state, CommandKey{}, Phase::teardown)) {
        if (*fault == Fault::failed_teardown) {
          return ELLM_STATUS_IO_ERROR;
        }
      }
      // An explicit teardown stops pending work and reclaims unreachable
      // children: events and results whose handles the caller lost. Parent
      // records the owner still holds are then released by the owner
      // child-first. Proof is reported only after those children are gone.
      std::vector<ellm_handle> child_results;
      std::vector<ellm_handle> child_events;
      for (const Slot &slot : state->slots) {
        if (slot.event) {
          child_events.push_back(slot.event->event);
          if (slot.event->result != ELLM_HANDLE_INVALID) {
            child_results.push_back(slot.event->result);
          }
        }
        if (slot.result && slot.result->handle != ELLM_HANDLE_INVALID) {
          child_results.push_back(slot.result->handle);
        }
      }
      const auto release_child = [&](ellm_handle handle) {
        if (handle == ELLM_HANDLE_INVALID) {
          return;
        }
        const std::uint32_t index = ellm_handle_index(handle);
        if (index >= state->slots.size()) {
          return;
        }
        auto released = state->table.release(handle);
        if (released) {
          (void)tracked_release_subject(*state, handle, 0);
        }
        Slot &slot = state->slots[index];
        if (slot.event && slot.event->event == handle) {
          slot.event.reset();
        }
        if (slot.result && slot.result->handle == handle) {
          slot.result.reset();
        }
      };
      for (const ellm_handle handle : child_results) {
        release_child(handle);
      }
      for (const ellm_handle handle : child_events) {
        release_child(handle);
      }
      bool children_gone = true;
      for (const Slot &slot : state->slots) {
        if (slot.event || slot.result) {
          children_gone = false;
          break;
        }
      }
      publish_observation(*state);
      // The plain mock still does not claim context destruction by itself; the
      // test wrapper reports proof independently. An instrumented simulation
      // owns the verified destruction proof once every child is gone.
      *backend::tx_teardown_of(desc)->destroyed_out =
          state->simulation && children_gone ? 1 : 0;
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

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

// Apple MLX backend registration. Device probing, model loading and model
// capability reporting are real: the backend opens the native MLX context,
// loads a validated safetensors checkpoint through the M1.04 loader and binds
// it to the dense MLX model. Execution entries stay unavailable until a fenced
// completion path exists, so estimate/reserve/prepare/submit/poll/read return
// unsupported_capability before allocating anything. The capability rows are
// still advertised for reporting; the cost of that ruling is that a caller can
// negotiate an MLX profile and only learns execution is unavailable at reserve.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include <edgellm/backend/registry.hpp>

#include <common/handle_table.hpp>
#include <common/registration_support.hpp>

#include "model/decoder.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "state/local_budget.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace edgellm {
namespace {

using backend::HandleTable;
using backend::OwnerIdAllocator;

constexpr std::uint32_t kMaxBatch = 1;
constexpr std::uint32_t kEnvelopeContext = 16384;
constexpr std::uint64_t kApplicationBudget = 8ull << 30;
constexpr std::size_t kHandleSlots = 16;

[[nodiscard]] ellm_status abi_status(const Error &error) noexcept {
  return to_abi_status(error.code());
}

struct ModelState {
  // Declaration order matters: the MLX weights hold a pointer to the budget and
  // release their charge in their destructor, so the budget must outlive them.
  std::unique_ptr<LocalBudget> budget;
  std::optional<MlxWeights> weights;
  std::optional<mlx_backend::MlxModel> model;
  std::uint64_t resident_bytes = 0;
};

struct SequenceState {};

struct Slot {
  std::unique_ptr<ModelState> model;
  std::unique_ptr<SequenceState> sequence;
};

struct DeviceState {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::vector<Slot> slots;
  std::uint64_t resident_bytes = 0;
  std::uint64_t peak_bytes = 0;

  explicit DeviceState(OwnerIdAllocator::Lease value)
      : lease(value), table(value.owner, value.generation_base, kHandleSlots),
        slots(kHandleSlots) {}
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

[[nodiscard]] std::uint32_t model_dtype(const ModelSpec &spec) noexcept {
  switch (spec.quantization.scales_dtype) {
  case DType::float16:
    return ELLM_DTYPE_F16;
  case DType::bfloat16:
    return ELLM_DTYPE_BF16;
  case DType::float32:
  case DType::uint32:
  default:
    return ELLM_DTYPE_F32;
  }
}

[[nodiscard]] ellm_model_caps make_caps(std::uint32_t dtype,
                                        std::uint32_t context) noexcept {
  ellm_model_caps caps{};
  caps.header.abi_version = ELLM_ABI_VERSION;
  caps.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  caps.state_mode = ELLM_STATE_MODE_DENSE;
  caps.layout_id = ELLM_LAYOUT_DENSE;
  caps.dtype = dtype;
  caps.max_batch = kMaxBatch;
  caps.max_query = context;
  caps.max_context = context;
  caps.page_span = 0;
  caps.feature_flags = ELLM_FEATURE_DENSE;
  caps.device_memory_limit = 0;
  return caps;
}

// The dense MLX device envelope: batch 1 and a 16K context/query ceiling, with
// the three activation dtypes the native kernels lower.
[[nodiscard]] std::vector<ellm_model_caps> device_rows() {
  return {make_caps(ELLM_DTYPE_F32, kEnvelopeContext),
          make_caps(ELLM_DTYPE_F16, kEnvelopeContext),
          make_caps(ELLM_DTYPE_BF16, kEnvelopeContext)};
}

[[nodiscard]] ellm_profile_row model_row(const ModelSpec &spec) noexcept {
  const std::uint32_t context =
      std::min(spec.max_position_embeddings, kEnvelopeContext);
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  row.caps = make_caps(model_dtype(spec), context);
  row.exact_batch = kMaxBatch;
  row.exact_query = 0;
  row.vocab_size = spec.vocab_size;
  row.reserved = 0;
  return row;
}

ellm_status open_device_thunk(const ellm_open_device_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    if (desc->device_out == nullptr || desc->device_ordinal != 0 ||
        desc->reserved != 0) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    // Bind MLX to the real GPU device before allocating any backend state.
    mlx::core::set_default_device(mlx::core::Device(mlx::core::Device::gpu, 0));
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

// Probes the real MLX device with a trivial materialized operation, then
// reports the three dense activation rows.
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
    mlx::core::array probe = mlx::core::zeros({1}, mlx::core::float32);
    mlx::core::eval(probe);
    const std::vector<ellm_model_caps> rows = device_rows();
    return backend::write_rows(rows.data(), rows.size(), desc->profiles,
                               desc->capacity, desc->count_out);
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
    const std::string manifest_path =
        backend::sized_string(source.manifest_path, source.manifest_path_size);
    const std::string fixture_path =
        backend::sized_string(source.fixture_path, source.fixture_path_size);

    auto manifest = backend::read_whole_file(manifest_path);
    if (!manifest) {
      return abi_status(manifest.error());
    }
    auto spec = parse_model_spec(manifest.value(), Limits{});
    if (!spec) {
      return abi_status(spec.error());
    }
    auto index = parse_tensor_index(manifest.value(), Limits{});
    if (!index) {
      return abi_status(index.error());
    }
    auto validated = validate_inventory(spec.value(), index.value());
    if (!validated) {
      return abi_status(validated.error());
    }
    ModelRoot root{fixture_path};
    auto checkpoint = open_checkpoint(root, validated.value(), ReaderLimits{});
    if (!checkpoint) {
      return abi_status(checkpoint.error());
    }
    auto budget = std::make_unique<LocalBudget>(kApplicationBudget);
    auto weights = load_weights(checkpoint.value(), *budget);
    if (!weights) {
      return abi_status(weights.error());
    }
    auto bound = mlx_backend::bind_model(spec.value(), weights.value());
    if (!bound) {
      return abi_status(bound.error());
    }
    std::uint64_t resident = 0;
    for (const ValidatedRange &range : checkpoint.value().ranges) {
      resident += range.length;
    }

    auto handle = state->table.allocate(HandleKind::model, desc->device);
    if (!handle) {
      return abi_status(handle.error());
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    try {
      auto record = std::make_unique<ModelState>();
      record->budget = std::move(budget);
      record->weights = std::move(weights).value();
      record->model = std::move(bound).value();
      record->resident_bytes = resident;
      state->resident_bytes += resident;
      state->peak_bytes = std::max(state->peak_bytes, state->resident_bytes);
      state->slots[slot].model = std::move(record);
    } catch (...) {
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
    const auto &record = slot_of(*state, desc->model).model;
    if (!record || !record->model.has_value()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const ellm_profile_row row = model_row(record->model->spec);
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

// Execution is not available until a fenced completion path exists. Each entry
// still validates its descriptor header and handle, then rejects before
// allocating or mutating anything.

ellm_status estimate_thunk(const ellm_estimate_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->model, HandleKind::model);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  });
}

ellm_status reserve_thunk(const ellm_reserve_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->model, HandleKind::model);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  });
}

ellm_status prepare_thunk(const ellm_prepare_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->model));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->model, HandleKind::model);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  });
}

ellm_status submit_thunk(const ellm_submit_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->plan));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->plan, HandleKind::plan);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  });
}

ellm_status poll_thunk(const ellm_poll_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->event));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->event, HandleKind::event);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  });
}

ellm_status read_result_thunk(const ellm_read_result_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->result));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->result, HandleKind::result);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  });
}

ellm_status
read_selection_thunk(const ellm_read_selection_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->result));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->result, HandleKind::result);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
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
    if (kind == ELLM_HANDLE_MODEL) {
      const auto &model = state->slots[index].model;
      if (model && state->resident_bytes >= model->resident_bytes) {
        state->resident_bytes -= model->resident_bytes;
      }
    }
    if (kind == ELLM_HANDLE_MODEL || kind == ELLM_HANDLE_SEQUENCE) {
      state->slots[index] = Slot{};
    }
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
    if (desc->telemetry_out == nullptr) {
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
    }
    out.resident_bytes = state->resident_bytes;
    out.peak_bytes = state->peak_bytes;
    return ELLM_STATUS_OK;
  });
}

ellm_status drain_thunk(const ellm_drain_desc *desc) noexcept {
  return backend::guarded_thunk(desc, [&]() -> ellm_status {
    const auto state = find_device(ellm_handle_owner(desc->device));
    if (!state) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = state->table.validate(desc->device, HandleKind::device);
        !valid) {
      return abi_status(valid.error());
    }
    return ELLM_STATUS_OK;
  });
}

[[nodiscard]] ellm_backend_api mlx_api() noexcept {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_backend_api));
  api.provided_features = 0;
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

Result<void> register_mlx(BackendRegistry &registry) {
  (void)instance();
  return registry.add(
      BackendDescriptor{.id = "mlx", .device = "gpu", .api = mlx_api()});
}

} // namespace edgellm

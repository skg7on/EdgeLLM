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
// it to the dense MLX model.
//
// The dense transaction path is qualified only for the locked tiny-GQA FP32
// fixture. `estimate`/`reserve`/`prepare`/`submit`/`poll`/`read_result`/
// `read_selection` implement the same private-destination semantics as the CPU
// reference, but the destination is a lazily built MLX graph: submit enqueues
// the full K/V and selected-logit roots through `async_eval`, and poll is the
// only place a fence is proven (`synchronize` + per-root availability) before
// readback. Every other profile stays ineligible and fails closed.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

#include <edgellm/backend/registry.hpp>

#include <common/handle_table.hpp>
#include <common/memory_report.hpp>
#include <common/registration_support.hpp>

#include "model/checked_arith.hpp"
#include "model/decoder.hpp"
#include "model/local_recipe.hpp"
#include "model/qwen_profile.hpp"
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "runtime/events.hpp"
#include "runtime/executor.hpp"
#include "runtime/memory.hpp"
#include "state/local_budget.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace edgellm {
namespace {

using backend::HandleTable;
using backend::OwnerIdAllocator;

constexpr std::uint32_t kMaxBatch = 1;
constexpr std::uint32_t kEnvelopeContext = 16384;
constexpr std::size_t kHandleSlots = 16;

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

struct ModelState {
  // Declaration order matters: the MLX weights hold a pointer to the budget and
  // release their charge in their destructor, so the budget must outlive them.
  std::unique_ptr<LocalBudget> budget;
  std::optional<MlxWeights> weights;
  std::optional<mlx_backend::MlxModel> model;
  std::uint64_t resident_bytes = 0;
};

// The dense source/destination sequence. The tiny FP32 fixture keeps M1's
// full replacement roots in `past`; verified Qwen rows keep fixed-capacity
// committed K/V buffers with the same physical KV dtype as the model so growth
// allocates a private replacement capacity without mutating the source.
struct SequenceState {
  mlx_backend::MlxPast past;
  struct DensePrefix {
    std::uint32_t capacity = 0;
    std::uint32_t committed_kv = 0;
    std::vector<mlx::core::array> k;
    std::vector<mlx::core::array> v;
  };
  std::optional<DensePrefix> dense;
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
  // At most one accepted submission per plan, plus a back-pointer so verified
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
  ellm_handle result = ELLM_HANDLE_INVALID;
  bool emit = false;
  bool observed = false;
  // The fenced destination owns the lazy candidate roots until release.
  std::optional<mlx_backend::DenseEvent> event;
};

struct Slot {
  std::unique_ptr<ModelState> model;
  std::unique_ptr<SequenceState> sequence;
  std::unique_ptr<ReservationState> reservation;
  std::unique_ptr<PlanState> plan;
  std::unique_ptr<EventState> event;
  std::unique_ptr<ResultState> result;
};

// Small host metadata charged for a loaded model and a prepared plan. The
// larger MLX weight and KV charges use the modeled checkpoint/prefix bytes and
// the opaque execution envelope is reported separately through the sample
// availability flag.
constexpr std::uint64_t kModelMetadataBytes = 64;
constexpr std::uint64_t kPlanMetadataOverhead = 64;

[[nodiscard]] std::uint64_t
device_lifetime_of(const OwnerIdAllocator::Lease &lease) noexcept {
  return (static_cast<std::uint64_t>(lease.owner) << 32) |
         static_cast<std::uint64_t>(lease.generation_base);
}

struct DeviceState {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::vector<Slot> slots;
  std::unique_ptr<mlx_backend::MlxContext> context;
  backend::MemoryTracker memory;
  std::uint64_t resident_bytes = 0;
  std::uint64_t peak_bytes = 0;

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

// The only recipe the dense transaction path is qualified for in Task 5: the
// locked tiny-GQA FP32 fixture. Verified Qwen rows keep transaction support off
// until Task 6 proves their physical path.
[[nodiscard]] bool qualified_recipe(const ModelSpec &spec) noexcept {
  return mlx_backend::qualified_tiny_recipe(spec);
}

[[nodiscard]] bool qualified_qwen_dense_recipe(const ModelSpec &spec) noexcept {
  return mlx_backend::qualified_qwen_recipe(spec);
}

[[nodiscard]] bool
qualified_transaction_recipe(const ModelSpec &spec) noexcept {
  return qualified_recipe(spec) || qualified_qwen_dense_recipe(spec);
}

[[nodiscard]] std::uint32_t serving_context(const ModelSpec &spec) noexcept {
  if (spec.architecture == Architecture::qwen2 ||
      spec.architecture == Architecture::qwen3) {
    return std::min(spec.max_position_embeddings,
                    mlx_backend::kQwenServingContext);
  }
  return spec.max_position_embeddings;
}

[[nodiscard]] mlx_backend::DenseConfig
dense_config_for(const ModelSpec &spec) noexcept {
  mlx_backend::DenseConfig config;
  config.max_context = serving_context(spec);
  config.initial_capacity = 1;
  config.num_layers = spec.num_hidden_layers;
  config.heads_kv = spec.num_key_value_heads;
  config.head_dim = spec.head_dim;
  config.kv_dtype = spec.quantization.scales_dtype;
  config.growth_factor = 2.0;
  return config;
}

[[nodiscard]] mlx::core::Dtype mlx_kv_dtype(DType dtype) noexcept {
  switch (dtype) {
  case DType::float16:
    return mlx::core::float16;
  case DType::bfloat16:
    return mlx::core::bfloat16;
  case DType::float32:
  case DType::uint32:
  default:
    return mlx::core::float32;
  }
}

// One checked capacity/byte calculation shared by estimate, allocation report
// and physical release accounting.
[[nodiscard]] Result<std::uint64_t> dense_bytes_for(const ModelSpec &spec,
                                                    std::uint32_t capacity) {
  return mlx_backend::checked_dense_bytes(dense_config_for(spec), capacity);
}

[[nodiscard]] Result<std::uint32_t>
dense_capacity_for(const ModelSpec &spec, std::uint32_t source_capacity,
                   std::uint32_t needed) {
  const mlx_backend::DenseConfig config = dense_config_for(spec);
  if (needed > config.max_context) {
    return fail<std::uint32_t>(
        Error(StatusCode::resource_exhausted, "dense: context limit exceeded"));
  }
  if (needed > source_capacity) {
    return ok(mlx_backend::next_capacity(config, source_capacity, needed));
  }
  return ok(source_capacity);
}

[[nodiscard]] Result<std::vector<mlx::core::array>>
dense_prefix_slices(const std::vector<mlx::core::array> &buffers,
                    std::uint32_t committed_kv,
                    const mlx_backend::DenseConfig &config) {
  std::vector<mlx::core::array> slices;
  slices.reserve(buffers.size());
  const mlx::core::Shape start = {0, 0, 0, 0};
  const mlx::core::Shape stop = {1, static_cast<int>(config.heads_kv),
                                 static_cast<int>(committed_kv),
                                 static_cast<int>(config.head_dim)};
  for (const mlx::core::array &buffer : buffers) {
    slices.push_back(mlx::core::slice(buffer, start, stop));
  }
  return ok(std::move(slices));
}

[[nodiscard]] ellm_model_caps make_caps(std::uint32_t dtype,
                                        std::uint32_t context,
                                        std::uint32_t features) noexcept {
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
  caps.feature_flags = features;
  caps.device_memory_limit = 0;
  return caps;
}

// The dense MLX device envelope: batch 1 and a 16K context/query ceiling, with
// the three activation dtypes the native kernels lower. The transaction
// extension is provided by the dispatch table and intersected with the model
// row, which advertises it only for the qualified recipe.
[[nodiscard]] std::vector<ellm_model_caps> device_rows() {
  constexpr std::uint32_t kFeatures = ELLM_FEATURE_DENSE |
                                      ELLM_FEATURE_TRANSACTION |
                                      ELLM_FEATURE_MEMORY_REPORT;
  return {make_caps(ELLM_DTYPE_F32, kEnvelopeContext, kFeatures),
          make_caps(ELLM_DTYPE_F16, kEnvelopeContext, kFeatures),
          make_caps(ELLM_DTYPE_BF16, kEnvelopeContext, kFeatures)};
}

[[nodiscard]] Result<ellm_profile_row> model_row(const ModelSpec &spec) {
  return mlx_backend::model_row_for_spec(spec);
}

// True when the caller passes <model_root>/config.json as the manifest path,
// requesting embedded-lock snapshot resolution rather than a trusted local
// manifest. Existing external manifest fixtures keep the manifest path.
[[nodiscard]] bool is_snapshot_source(const std::string &manifest_path) {
  return std::filesystem::path(manifest_path).filename() == "config.json";
}

// Backend-private snapshot resolution used by both quote and load. The source
// must name the same read-only snapshot root the embedded lock resolves by
// content; the returned recipe carries the validated checkpoint inventory.
[[nodiscard]] Result<LocalRecipe>
resolve_qwen_source(const ellm_model_source &source) {
  const std::string manifest_path =
      backend::sized_string(source.manifest_path, source.manifest_path_size);
  const std::string fixture_path =
      backend::sized_string(source.fixture_path, source.fixture_path_size);
  namespace fs = std::filesystem;
  std::error_code error;
  const fs::path manifest_canonical = fs::canonical(manifest_path, error);
  if (error) {
    return fail<LocalRecipe>(
        Error(StatusCode::io_error, "model: cannot resolve snapshot config"));
  }
  error.clear();
  const fs::path fixture_canonical = fs::canonical(fixture_path, error);
  if (error) {
    return fail<LocalRecipe>(
        Error(StatusCode::io_error, "model: cannot resolve snapshot root"));
  }
  if (manifest_canonical.parent_path() != fixture_canonical ||
      manifest_canonical.filename() != "config.json") {
    return fail<LocalRecipe>(Error(
        StatusCode::invalid_argument,
        "model: native snapshot source must be <root>/config.json and <root>"));
  }
  auto resolved = resolve_local_recipe(ModelRoot{fixture_path}, Limits{});
  if (!resolved) {
    return resolved;
  }
  LocalRecipe recipe = std::move(resolved).value();
  if (recipe.tiny || (recipe.spec.architecture != Architecture::qwen2 &&
                      recipe.spec.architecture != Architecture::qwen3)) {
    return fail<LocalRecipe>(Error(StatusCode::unsupported_capability,
                                   "model: expected a verified Qwen snapshot"));
  }
  if (auto profile = mlx_backend::validate_recipe_profile(recipe); !profile) {
    return fail<LocalRecipe>(profile.error());
  }
  return ok(std::move(recipe));
}

struct CheckpointLoadPlan {
  std::uint64_t packed_bytes = 0;
  std::uint64_t embedding_bytes = 0;
  std::uint64_t metadata_bytes = kModelMetadataBytes;
  std::uint64_t staging_bytes = 0;
  std::uint64_t resident_bytes = 0;
  std::uint64_t local_limit_bytes = 0;
};

// One checked accounting computation shared by the load quote and the actual
// model allocation facts: packed weights, metadata, retained materialized
// embedding and the staging bound. The loader-local budget is constrained to
// these quoted bytes; the engine ledger remains the authoritative admission.
[[nodiscard]] Result<CheckpointLoadPlan>
summarize_checkpoint(const ModelSpec &spec,
                     const ValidatedCheckpoint &checkpoint) {
  CheckpointLoadPlan plan;
  for (const ValidatedRange &range : checkpoint.ranges) {
    auto sum = detail::checked_add(plan.packed_bytes, range.length,
                                   "model: packed weight bytes");
    if (!sum) {
      return fail<CheckpointLoadPlan>(sum.error());
    }
    plan.packed_bytes = sum.value();
  }
  auto embedding = mlx_backend::embedding_bytes(spec);
  if (!embedding) {
    return fail<CheckpointLoadPlan>(embedding.error());
  }
  plan.embedding_bytes = embedding.value();
  auto resident = detail::checked_add(plan.packed_bytes, plan.embedding_bytes,
                                      "model: resident bytes");
  if (resident) {
    resident = detail::checked_add(resident.value(), plan.metadata_bytes,
                                   "model: resident bytes");
  }
  if (!resident) {
    return fail<CheckpointLoadPlan>(resident.error());
  }
  plan.resident_bytes = resident.value();
  for (const ValidatedCheckpoint::ShardExpectation &shard : checkpoint.shards) {
    plan.staging_bytes = std::max(plan.staging_bytes, shard.data_start);
  }
  auto limit = detail::checked_add(plan.packed_bytes, plan.embedding_bytes,
                                   "model: loader budget");
  if (limit) {
    limit = detail::checked_add(limit.value(), plan.staging_bytes,
                                "model: loader budget");
  }
  if (!limit) {
    return fail<CheckpointLoadPlan>(limit.error());
  }
  plan.local_limit_bytes = limit.value();
  return ok(plan);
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
      state->context = std::make_unique<mlx_backend::MlxContext>();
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

    std::optional<ModelSpec> spec;
    std::optional<ValidatedCheckpoint> checkpoint;
    if (is_snapshot_source(manifest_path)) {
      auto resolved = resolve_qwen_source(source);
      if (!resolved) {
        return abi_status(resolved.error());
      }
      spec = resolved.value().spec;
      checkpoint = std::move(resolved.value().checkpoint);
    } else {
      auto manifest = backend::read_whole_file(manifest_path);
      if (!manifest) {
        return abi_status(manifest.error());
      }
      auto parsed_spec = parse_model_spec(manifest.value(), Limits{});
      if (!parsed_spec) {
        return abi_status(parsed_spec.error());
      }
      auto index = parse_tensor_index(manifest.value(), Limits{});
      if (!index) {
        return abi_status(index.error());
      }
      auto validated = validate_inventory(parsed_spec.value(), index.value());
      if (!validated) {
        return abi_status(validated.error());
      }
      ModelRoot root{fixture_path};
      auto opened = open_checkpoint(root, validated.value(), ReaderLimits{});
      if (!opened) {
        return abi_status(opened.error());
      }
      spec = std::move(parsed_spec.value());
      checkpoint = std::move(opened.value());
    }

    auto plan = summarize_checkpoint(*spec, *checkpoint);
    if (!plan) {
      return abi_status(plan.error());
    }
    // The loader-local budget is bounded by the quoted bytes; the engine
    // ledger remains the authoritative admission and the owner approves this
    // quote before the load is released.
    auto budget = std::make_unique<LocalBudget>(plan.value().local_limit_bytes);
    auto weights = load_weights(*checkpoint, *budget);
    if (!weights) {
      return abi_status(weights.error());
    }
    auto bound = mlx_backend::bind_model(*spec, weights.value());
    if (!bound) {
      return abi_status(bound.error());
    }
    if (spec->architecture != Architecture::tiny_gqa) {
      if (auto valid =
              mlx_backend::validate_bound_model(bound.value(), weights.value());
          !valid) {
        return abi_status(valid.error());
      }
    }

    // Materialize the retained embedding under the approved grant.
    const MemoryEstimate embedding_estimate{plan.value().embedding_bytes, 0, 0,
                                            0};
    if (!budget->reserve(embedding_estimate)) {
      return abi_status(Error(StatusCode::resource_exhausted,
                              "model: embedding charge exceeds load proof"));
    }
    budget->commit(embedding_estimate);
    bool embedding_charged = true;
    const auto release_embedding = [&]() noexcept {
      if (embedding_charged) {
        budget->release(embedding_estimate);
        embedding_charged = false;
      }
    };
    try {
      mlx::core::eval(bound.value().embedding);
      mlx::core::synchronize();
    } catch (const std::bad_alloc &) {
      release_embedding();
      return abi_status(Error(StatusCode::resource_exhausted,
                              "model: cannot materialize embedding table"));
    } catch (const std::runtime_error &error) {
      release_embedding();
      return abi_status(Error(StatusCode::internal_invariant,
                              std::string("model: embedding materialization "
                                          "failed: ") +
                                  error.what()));
    } catch (...) {
      release_embedding();
      throw;
    }

    auto handle = state->table.allocate(HandleKind::model, desc->device);
    if (!handle) {
      release_embedding();
      return abi_status(handle.error());
    }
    const std::uint32_t slot = ellm_handle_index(handle.value());
    const std::uint64_t load_serial = static_cast<std::uint64_t>(slot);
    auto weight_charge = state->memory.allocate(handle.value(), load_serial,
                                                ELLM_MEMORY_CLASS_WEIGHTS,
                                                plan.value().packed_bytes);
    auto embedding_charge = state->memory.allocate(
        handle.value(), load_serial, ELLM_MEMORY_CLASS_WEIGHTS,
        plan.value().embedding_bytes);
    auto metadata_charge = state->memory.allocate(handle.value(), load_serial,
                                                  ELLM_MEMORY_CLASS_HOST,
                                                  plan.value().metadata_bytes);
    if (!weight_charge || !embedding_charge || !metadata_charge) {
      if (metadata_charge) {
        (void)state->memory.release(handle.value(), load_serial,
                                    *metadata_charge);
      }
      if (embedding_charge) {
        (void)state->memory.release(handle.value(), load_serial,
                                    *embedding_charge);
      }
      if (weight_charge) {
        (void)state->memory.release(handle.value(), load_serial,
                                    *weight_charge);
      }
      (void)state->table.release(handle.value());
      release_embedding();
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    try {
      auto record = std::make_unique<ModelState>();
      record->budget = std::move(budget);
      record->weights = std::move(weights).value();
      record->model = std::move(bound).value();
      auto resident = detail::checked_add(plan.value().packed_bytes,
                                          plan.value().embedding_bytes,
                                          "model: resident bytes");
      if (!resident) {
        throw std::runtime_error("model: resident bytes overflow");
      }
      record->resident_bytes = resident.value();
      state->resident_bytes += record->resident_bytes;
      state->peak_bytes = std::max(state->peak_bytes, state->resident_bytes);
      state->slots[slot].model = std::move(record);
    } catch (...) {
      (void)state->memory.release(handle.value(), load_serial,
                                  *metadata_charge);
      (void)state->memory.release(handle.value(), load_serial,
                                  *embedding_charge);
      (void)state->memory.release(handle.value(), load_serial, *weight_charge);
      (void)state->table.release(handle.value());
      release_embedding();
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
    auto row_result = model_row(record->model->spec);
    if (!row_result) {
      return abi_status(row_result.error());
    }
    const ellm_profile_row row = row_result.value();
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

// Validates the descriptor fields every execution entry shares: model identity,
// the qualified recipe, dense/batch-1 shape, cursor/position bounds, the source
// sequence's committed prefix and its FP32 KV geometry.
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
  const auto &record = slot_of(state, model).model;
  if (!record || !record->model.has_value()) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  const ModelSpec &spec = record->model->spec;
  if (!qualified_transaction_recipe(spec)) {
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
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
  if (item.query_count == 0) {
    return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
  }
  const std::uint32_t context = serving_context(spec);
  if (item.prior_kv > context || item.query_count > context - item.prior_kv) {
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
  // Absolute positions must be contiguous from the committed prefix; RoPE and
  // the cache append both depend on it.
  for (std::uint32_t index = 0; index < item.query_count; ++index) {
    if (batch->positions[item.position_range.offset + index] !=
        item.prior_kv + index) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
  }
  if (auto valid = state.table.validate(item.sequence_state,
                                        HandleKind::sequence, model);
      !valid) {
    return abi_status(valid.error());
  }
  const auto &sequence = slot_of(state, item.sequence_state).sequence;
  if (!sequence) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  if (qualified_qwen_dense_recipe(spec)) {
    std::uint32_t committed = 0;
    if (sequence->dense.has_value()) {
      const SequenceState::DensePrefix &dense = *sequence->dense;
      if (dense.k.size() != spec.num_hidden_layers ||
          dense.v.size() != spec.num_hidden_layers || dense.capacity == 0 ||
          dense.committed_kv > dense.capacity) {
        return ELLM_STATUS_INTERNAL_INVARIANT;
      }
      committed = dense.committed_kv;
    }
    if (committed != item.prior_kv) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
  } else {
    const mlx_backend::MlxPast &past = sequence->past;
    if (past.prior_kv != item.prior_kv) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (!past.k.empty() && (past.k.size() != spec.num_hidden_layers ||
                            past.v.size() != spec.num_hidden_layers)) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
  }
  return ELLM_STATUS_OK;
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
    const auto &record = slot_of(*state, desc->model).model;
    if (!record || !record->model.has_value()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const ModelSpec &spec = record->model->spec;
    const ellm_batch_item &item = desc->batch->items[0];
    const std::uint64_t query = item.query_count;
    const std::uint64_t needed64 =
        static_cast<std::uint64_t>(item.prior_kv) + query;
    if (needed64 > std::numeric_limits<std::uint32_t>::max()) {
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
    const std::uint32_t needed = static_cast<std::uint32_t>(needed64);
    std::uint32_t destination_capacity = needed;
    std::uint64_t transient_bytes = 0;
    if (qualified_qwen_dense_recipe(spec)) {
      const auto &sequence = slot_of(*state, item.sequence_state).sequence;
      const std::uint32_t source_capacity =
          sequence && sequence->dense.has_value() ? sequence->dense->capacity
                                                  : 0;
      auto capacity = dense_capacity_for(spec, source_capacity, needed);
      if (!capacity) {
        return abi_status(capacity.error());
      }
      destination_capacity = capacity.value();
      // The concatenated prefix+new intermediate buffer coexists with the
      // candidate replacement capacity during materialization.
      auto needed_bytes = dense_bytes_for(spec, needed);
      if (!needed_bytes) {
        return abi_status(needed_bytes.error());
      }
      transient_bytes = needed_bytes.value();
    }
    auto kv_bytes = dense_bytes_for(spec, destination_capacity);
    if (!kv_bytes) {
      return abi_status(kv_bytes.error());
    }
    const std::uint32_t element_bytes =
        mlx_backend::physical_kv_element_bytes(spec);
    if (element_bytes == 0) {
      return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
    }
    // Simultaneous scratch/readback: the selected vocabulary row (converted
    // to F32 for host sampling) and one query-wide activation scratch buffer.
    auto scratch = detail::checked_mul(
        query, static_cast<std::uint64_t>(spec.hidden_size) * element_bytes,
        "dense estimate scratch");
    if (!scratch) {
      return abi_status(scratch.error());
    }
    auto logits =
        detail::checked_mul(static_cast<std::uint64_t>(spec.vocab_size),
                            sizeof(float), "dense estimate logits");
    if (!logits) {
      return abi_status(logits.error());
    }
    auto temporary = detail::checked_add(scratch.value(), logits.value(),
                                         "dense estimate temporary");
    if (!temporary) {
      return abi_status(temporary.error());
    }
    auto total_temporary = detail::checked_add(
        temporary.value(), transient_bytes, "dense estimate transient");
    if (!total_temporary) {
      return abi_status(total_temporary.error());
    }

    ellm_memory_estimate &estimate = *desc->estimate_out;
    if (ellm_check_header(&estimate.header, static_cast<std::uint32_t>(sizeof(
                                                ellm_memory_estimate))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    // Only the known fields are written; the caller's header is preserved.
    estimate.resident_delta = kv_bytes.value();
    estimate.temporary_peak = total_temporary.value();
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
    const std::uint32_t slot = ellm_handle_index(handle.value());
    const std::uint64_t plan_bytes =
        static_cast<std::uint64_t>(item.query_count) *
            (sizeof(std::int32_t) + sizeof(std::uint32_t)) +
        kPlanMetadataOverhead;
    auto metadata_charge = state->memory.allocate(
        handle.value(), desc->epoch, ELLM_MEMORY_CLASS_HOST, plan_bytes);
    if (!metadata_charge) {
      (void)state->table.release(handle.value());
      return ELLM_STATUS_RESOURCE_EXHAUSTED;
    }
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
      (void)state->memory.release(handle.value(), desc->epoch,
                                  *metadata_charge);
      (void)state->table.release(handle.value());
      throw;
    }
    *desc->plan_out = handle.value();
    return ELLM_STATUS_OK;
  });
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
    const auto &model = slot_of(*state, plan.model).model;
    if (!model || !model->model.has_value()) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    const ModelSpec &spec = model->model->spec;
    if (!qualified_transaction_recipe(spec)) {
      return reject_no_work(ELLM_STATUS_UNSUPPORTED_CAPABILITY);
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
    const bool qwen_dense = qualified_qwen_dense_recipe(spec);
    if (qwen_dense) {
      const std::uint32_t committed =
          sequence.dense.has_value() ? sequence.dense->committed_kv : 0;
      if (plan.item.prior_kv != committed) {
        return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
      }
    } else {
      if (plan.item.prior_kv != sequence.past.prior_kv) {
        return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
      }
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
    if (candidate.past.prior_kv != 0 || !candidate.past.k.empty() ||
        candidate.dense.has_value()) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }
    if (plan.item.emit_policy != ELLM_EMIT_NONE &&
        plan.item.emit_policy != ELLM_EMIT_NEXT_TOKEN) {
      return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
    }

    const std::uint32_t query = plan.item.query_count;
    const bool emit = plan.item.emit_policy == ELLM_EMIT_NEXT_TOKEN;

    // Build the lazy private destination. Tiny keeps M1 full replacement
    // roots; verified Qwen rows use the incremental forward, immutable source
    // prefix slices, fixed-capacity replacement buffers and a growth step.
    mlx_backend::StepInput input;
    input.token_ids = plan.tokens;
    input.prior_kv = plan.item.prior_kv;
    if (emit) {
      input.selected_rows = {query - 1};
    }
    const std::uint64_t needed64 =
        static_cast<std::uint64_t>(plan.item.prior_kv) + query;
    if (needed64 > std::numeric_limits<std::uint32_t>::max()) {
      return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
    }
    const std::uint32_t needed = static_cast<std::uint32_t>(needed64);
    std::uint32_t destination_capacity = needed;
    mlx_backend::DenseConfig qwen_config;
    mlx::core::Dtype root_dtype = mlx::core::float32;
    if (qwen_dense) {
      qwen_config = dense_config_for(spec);
      const std::uint32_t source_capacity =
          sequence.dense.has_value() ? sequence.dense->capacity : 0;
      auto capacity = dense_capacity_for(spec, source_capacity, needed);
      if (!capacity) {
        return reject_no_work(abi_status(capacity.error()));
      }
      destination_capacity = capacity.value();
      root_dtype = mlx_kv_dtype(qwen_config.kv_dtype);
    }
    mlx_backend::StepInput prepared_input = input;
    Result<mlx_backend::MlxStep> prepared = fail<mlx_backend::MlxStep>(
        Error(StatusCode::internal_invariant, "unprepared"));
    if (qwen_dense) {
      mlx_backend::MlxPast past;
      past.prior_kv = plan.item.prior_kv;
      if (plan.item.prior_kv > 0) {
        if (!sequence.dense.has_value() ||
            sequence.dense->committed_kv != plan.item.prior_kv) {
          return reject_no_work(ELLM_STATUS_INVALID_ARGUMENT);
        }
        auto k_slices = dense_prefix_slices(sequence.dense->k,
                                            plan.item.prior_kv, qwen_config);
        auto v_slices = dense_prefix_slices(sequence.dense->v,
                                            plan.item.prior_kv, qwen_config);
        if (!k_slices || !v_slices) {
          return reject_no_work(ELLM_STATUS_INTERNAL_INVARIANT);
        }
        past.k = std::move(k_slices).value();
        past.v = std::move(v_slices).value();
      }
      prepared =
          mlx_backend::prepare_qwen_dense(*model->model, past, prepared_input,
                                          qwen_config, destination_capacity);
    } else {
      prepared = mlx_backend::prepare_dense(*model->model, sequence.past,
                                            prepared_input);
    }
    if (!prepared) {
      return reject_no_work(abi_status(prepared.error()));
    }

    auto kv_bytes = dense_bytes_for(spec, destination_capacity);
    if (!kv_bytes) {
      return reject_no_work(abi_status(kv_bytes.error()));
    }
    const std::uint32_t element_bytes =
        mlx_backend::physical_kv_element_bytes(spec);
    if (element_bytes == 0) {
      return reject_no_work(ELLM_STATUS_UNSUPPORTED_CAPABILITY);
    }
    auto envelope = detail::checked_mul(static_cast<std::uint64_t>(query) *
                                            spec.hidden_size,
                                        element_bytes, "dense submit envelope");
    if (!envelope) {
      return reject_no_work(abi_status(envelope.error()));
    }
    auto logits =
        emit ? detail::checked_mul(static_cast<std::uint64_t>(spec.vocab_size),
                                   sizeof(float), "dense submit logits")
             : ok(std::uint64_t{0});
    if (!logits) {
      return reject_no_work(abi_status(logits.error()));
    }
    const std::uint64_t envelope_bytes = envelope.value();
    const std::uint64_t logits_bytes = logits.value();
    auto kv_identity = state->memory.allocate(
        tx.candidate, plan.epoch, ELLM_MEMORY_CLASS_KV, kv_bytes.value());
    if (!kv_identity) {
      return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
    }

    auto event_handle =
        state->table.allocate(HandleKind::event, desc->plan, tx.candidate);
    if (!event_handle) {
      (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      return reject_no_work(abi_status(event_handle.error()));
    }
    auto result_handle =
        state->table.allocate(HandleKind::result, event_handle.value());
    if (!result_handle) {
      (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      (void)state->table.release(event_handle.value());
      return reject_no_work(abi_status(result_handle.error()));
    }
    auto envelope_identity =
        state->memory.allocate(result_handle.value(), plan.epoch,
                               ELLM_MEMORY_CLASS_EXECUTION, envelope_bytes);
    std::optional<backend::MemoryTracker::Identity> logits_identity;
    if (emit) {
      logits_identity =
          state->memory.allocate(result_handle.value(), plan.epoch,
                                 ELLM_MEMORY_CLASS_EXECUTION, logits_bytes);
    }
    if (!envelope_identity || (emit && !logits_identity)) {
      if (envelope_identity) {
        (void)state->memory.release(result_handle.value(), plan.epoch,
                                    *envelope_identity);
      }
      (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      (void)state->table.release(result_handle.value());
      (void)state->table.release(event_handle.value());
      return reject_no_work(ELLM_STATUS_RESOURCE_EXHAUSTED);
    }

    auto result = std::make_unique<ResultState>();
    result->model = plan.model;
    result->selection_mode = emit ? ELLM_SELECTION_LOGITS : ELLM_SELECTION_NONE;
    ellm_result_item row{};
    row.request = plan.item.request;
    row.epoch = plan.epoch;
    row.processed_count = query;
    row.state_disposition = ELLM_STATE_REPLACED;
    if (emit) {
      row.selected.offset = 0;
      row.selected.length = spec.vocab_size;
      row.selected_count = spec.vocab_size;
    }
    result->rows.push_back(row);
    if (emit) {
      try {
        result->logits.assign(spec.vocab_size, 0.0f);
      } catch (...) {
        if (logits_identity) {
          (void)state->memory.release(result_handle.value(), plan.epoch,
                                      *logits_identity);
        }
        (void)state->memory.release(result_handle.value(), plan.epoch,
                                    *envelope_identity);
        (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
        (void)state->table.release(result_handle.value());
        (void)state->table.release(event_handle.value());
        throw;
      }
    }

    auto event = std::make_unique<EventState>();
    event->result = result_handle.value();
    event->emit = emit;
    try {
      if (qwen_dense) {
        event->event.emplace(
            std::move(prepared).value(), spec.num_hidden_layers,
            spec.num_key_value_heads, spec.head_dim, plan.item.prior_kv, query,
            plan.tokens, plan.item.request.slot, plan.item.request.generation,
            plan.epoch, root_dtype, destination_capacity);
      } else {
        event->event.emplace(std::move(prepared).value(),
                             spec.num_hidden_layers, spec.num_key_value_heads,
                             spec.head_dim, plan.item.prior_kv, query,
                             plan.tokens, plan.item.request.slot,
                             plan.item.request.generation, plan.epoch);
      }
    } catch (...) {
      if (logits_identity) {
        (void)state->memory.release(result_handle.value(), plan.epoch,
                                    *logits_identity);
      }
      (void)state->memory.release(result_handle.value(), plan.epoch,
                                  *envelope_identity);
      (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      (void)state->table.release(result_handle.value());
      (void)state->table.release(event_handle.value());
      throw;
    }

    // The candidate roots and the event are owned before enqueue. An ambiguous
    // enqueue keeps them reachable: observe will fail closed rather than
    // publish, and teardown can see the unproven context.
    (void)event->event->enqueue(*state->context);

    try {
      state->slots[ellm_handle_index(result_handle.value())].result =
          std::move(result);
      state->slots[ellm_handle_index(event_handle.value())].event =
          std::move(event);
    } catch (...) {
      if (logits_identity) {
        (void)state->memory.release(result_handle.value(), plan.epoch,
                                    *logits_identity);
      }
      (void)state->memory.release(result_handle.value(), plan.epoch,
                                  *envelope_identity);
      (void)state->memory.release(tx.candidate, plan.epoch, *kv_identity);
      (void)state->table.release(result_handle.value());
      (void)state->table.release(event_handle.value());
      throw;
    }

    // Commit the replacement into the private destination only after every
    // allocation succeeded; the source remains at its original prefix.
    const mlx_backend::MlxStep &committed_step =
        state->slots[ellm_handle_index(event_handle.value())]
            .event->event->step();
    if (qwen_dense) {
      SequenceState::DensePrefix dense;
      dense.capacity = destination_capacity;
      dense.committed_kv = plan.item.prior_kv + query;
      dense.k = committed_step.k_roots;
      dense.v = committed_step.v_roots;
      candidate.dense = std::move(dense);
    } else {
      candidate.past.prior_kv = plan.item.prior_kv + query;
      candidate.past.k = committed_step.k_roots;
      candidate.past.v = committed_step.v_roots;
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
    const auto &event_state = slot_of(*state, desc->event).event;
    if (!event_state || !event_state->event.has_value()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    ellm_completion &completion = *desc->completion_out;
    if (ellm_check_header(&completion.header, static_cast<std::uint32_t>(
                                                  sizeof(ellm_completion))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    if (!event_state->observed) {
      auto observed = event_state->event->observe(*state->context);
      if (!observed) {
        // The fence was not proven. This is not a completion error; the caller
        // must treat the command as quarantined.
        return abi_status(observed.error());
      }
      if (event_state->emit) {
        const auto &result_slot = slot_of(*state, event_state->result).result;
        if (!result_slot) {
          return ELLM_STATUS_INTERNAL_INVARIANT;
        }
        result_slot->logits = event_state->event->logits();
      }
      event_state->observed = true;
    }
    completion.completion_state = ELLM_COMPLETION_OK;
    completion.operation_status = ELLM_STATUS_OK;
    completion.result = event_state->result;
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
    if (kind == ELLM_HANDLE_MODEL) {
      const auto &model = state->slots[index].model;
      if (model && state->resident_bytes >= model->resident_bytes) {
        state->resident_bytes -= model->resident_bytes;
      }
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
        const std::string manifest_path = backend::sized_string(
            report.source->manifest_path, report.source->manifest_path_size);
        const std::string fixture_path = backend::sized_string(
            report.source->fixture_path, report.source->fixture_path_size);
        if (is_snapshot_source(manifest_path)) {
          auto resolved = resolve_qwen_source(*report.source);
          if (!resolved) {
            return abi_status(resolved.error());
          }
          auto plan = summarize_checkpoint(resolved.value().spec,
                                           resolved.value().checkpoint);
          if (!plan) {
            return abi_status(plan.error());
          }
          return backend::write_quote(report.estimate_out,
                                      plan.value().resident_bytes,
                                      plan.value().staging_bytes, 0, 0);
        }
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
        auto checkpoint =
            open_checkpoint(root, validated.value(), ReaderLimits{});
        if (!checkpoint) {
          return abi_status(checkpoint.error());
        }
        auto plan = summarize_checkpoint(spec.value(), checkpoint.value());
        if (!plan) {
          return abi_status(plan.error());
        }
        return backend::write_quote(report.estimate_out,
                                    plan.value().resident_bytes,
                                    plan.value().staging_bytes, 0, 0);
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
        // MLX manages every device buffer through its allocator; the backend
        // creates no separately owned native Metal resources, so the verified
        // owned-device capacity is zero.
        sample.available |= ELLM_MEMORY_SAMPLE_OWNED_DEVICE;
        sample.owned_device_bytes = 0;
        // The reserved execution envelope is a modeled MLX term, identified
        // separately from the tracked active bytes.
        sample.available |= ELLM_MEMORY_SAMPLE_RESERVED_ENVELOPE;
        sample.reserved_bytes =
            state->memory.live_class_bytes(ELLM_MEMORY_CLASS_EXECUTION);
        // OS footprint, pressure and swap are independent observations with
        // their own availability; unavailable readings stay zero.
        auto host = mlx_backend::sample_memory();
        if (host) {
          if (host.value().footprint_available) {
            sample.available |= ELLM_MEMORY_SAMPLE_PROCESS_FOOTPRINT;
            sample.process_footprint_bytes = host.value().phys_footprint_bytes;
          }
          if (host.value().pressure_available) {
            sample.available |= ELLM_MEMORY_SAMPLE_PRESSURE;
            sample.pressure_level = host.value().pressure_level;
          }
          if (host.value().swap_available) {
            sample.available |= ELLM_MEMORY_SAMPLE_SWAP;
            sample.swap_bytes = host.value().swap_used_bytes;
          }
        }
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
      // Destructing an MLX array is a host-side release, but the pinned runtime
      // offers no completion fence proving the context is gone. Return no proof
      // so the engine follows the Task 5 containment policy.
      *backend::tx_teardown_of(desc)->destroyed_out = 0;
    }
    return ELLM_STATUS_OK;
  });
}

[[nodiscard]] ellm_backend_api mlx_api() noexcept {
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

Result<void> register_mlx(BackendRegistry &registry) {
  (void)instance();
  return registry.add(
      BackendDescriptor{.id = "mlx", .device = "gpu", .api = mlx_api()});
}

} // namespace edgellm

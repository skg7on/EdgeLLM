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

#include <edgellm/backend/capabilities.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include "execution/transfer_store.hpp"

#include <common/abi_guard.hpp>
#include <edgellm/backend/registry.hpp>

namespace edgellm {
namespace {

[[nodiscard]] bool known_state_mode(std::uint32_t mode) noexcept {
  return mode == ELLM_STATE_MODE_DENSE || mode == ELLM_STATE_MODE_PAGED ||
         mode == ELLM_STATE_MODE_OPAQUE;
}

[[nodiscard]] bool known_layout(std::uint32_t layout) noexcept {
  return layout == ELLM_LAYOUT_DENSE || layout == ELLM_LAYOUT_PAGED ||
         layout == ELLM_LAYOUT_OPAQUE;
}

[[nodiscard]] bool known_dtype(std::uint32_t dtype) noexcept {
  return dtype == ELLM_DTYPE_F32 || dtype == ELLM_DTYPE_F16 ||
         dtype == ELLM_DTYPE_BF16 || dtype == ELLM_DTYPE_Q4_AFFINE;
}

[[nodiscard]] std::uint32_t mode_feature(std::uint32_t mode) noexcept {
  switch (mode) {
  case ELLM_STATE_MODE_DENSE:
    return ELLM_FEATURE_DENSE;
  case ELLM_STATE_MODE_PAGED:
    return ELLM_FEATURE_PAGED;
  case ELLM_STATE_MODE_OPAQUE:
    return ELLM_FEATURE_OPAQUE;
  default:
    return 0;
  }
}

// Dense and opaque state has no page span; paged state must name one. A row or
// request that disagrees with its own mode is internally inconsistent.
[[nodiscard]] bool page_span_consistent(std::uint32_t mode,
                                        std::uint32_t page_span) noexcept {
  return mode == ELLM_STATE_MODE_PAGED ? page_span > 0 : page_span == 0;
}

// Returns a constant diagnostic when a row is internally inconsistent, or
// nullptr when it is well formed.
[[nodiscard]] const char *caps_violation(const ellm_model_caps &caps) noexcept {
  if (ellm_check_header(&caps.header,
                        static_cast<std::uint32_t>(sizeof(ellm_model_caps))) !=
      ELLM_STATUS_OK) {
    return "caps header";
  }
  if (!known_state_mode(caps.state_mode)) {
    return "caps state mode";
  }
  if (!known_layout(caps.layout_id)) {
    return "caps layout";
  }
  if (!known_dtype(caps.dtype)) {
    return "caps dtype";
  }
  if (caps.max_batch == 0 || caps.max_query == 0 || caps.max_context == 0) {
    return "caps zero ceiling";
  }
  if (!page_span_consistent(caps.state_mode, caps.page_span)) {
    return "caps page span";
  }
  if ((caps.feature_flags & ~kKnownFeatureMask) != 0) {
    return "caps feature bit";
  }
  if ((caps.feature_flags & mode_feature(caps.state_mode)) == 0) {
    return "caps mode feature";
  }
  return nullptr;
}

[[nodiscard]] Error invalid_request(std::size_t index, const char *what) {
  return Error(StatusCode::invalid_argument,
               "profile choice " + std::to_string(index) + ": " + what);
}

[[nodiscard]] Error invalid_backend_row(std::size_t index, const char *what) {
  return Error(StatusCode::internal_invariant,
               "profile row " + std::to_string(index) + ": " + what);
}

// A caps row that advertises an optional operation the validated dispatch
// table cannot provide is a backend contract violation, not a reason to pick
// another row.
[[nodiscard]] Error unprovided_optional(std::size_t index, const char *kind) {
  return Error(StatusCode::internal_invariant,
               std::string("profile ") + kind + " row " +
                   std::to_string(index) +
                   " advertises an operation the table does not provide");
}

// Validates one caller request. Categorical values must be known; the page
// span must match the mode; shape ceilings are positive; required features
// carry no unknown bit and include the mode's own feature.
[[nodiscard]] const char *request_violation(const ProfileRequest &request) {
  if (!known_state_mode(request.state_mode)) {
    return "unknown state mode";
  }
  if (!known_layout(request.layout_id)) {
    return "unknown layout";
  }
  if (!known_dtype(request.dtype)) {
    return "unknown dtype";
  }
  if (!page_span_consistent(request.state_mode, request.page_span)) {
    return "page span does not match mode";
  }
  if (request.batch == 0 || request.query == 0 || request.context == 0) {
    return "nonpositive shape";
  }
  if ((request.required_features & ~kKnownFeatureMask) != 0) {
    return "unknown feature bit";
  }
  if ((request.required_features & mode_feature(request.state_mode)) == 0) {
    return "required features omit the mode";
  }
  return nullptr;
}

// Zero means "unspecified/unbounded"; the effective limit is the nonzero
// minimum, and two zeros stay zero.
[[nodiscard]] std::uint64_t
effective_memory_limit(std::uint64_t device, std::uint64_t model) noexcept {
  if (device == 0) {
    return model;
  }
  if (model == 0) {
    return device;
  }
  return std::min(device, model);
}

[[nodiscard]] bool categorical_match(const ellm_model_caps &device,
                                     const ellm_model_caps &model) noexcept {
  return device.state_mode == model.state_mode &&
         device.layout_id == model.layout_id && device.dtype == model.dtype &&
         device.page_span == model.page_span;
}

// Merges one compatible device/model pair. Categorical fields are equal, so
// either side may supply them; numeric ceilings are pairwise minima and
// features are intersected. Exact-shape constraints and the vocabulary size
// come from the model row only.
[[nodiscard]] ellm_profile_row merge_pair(const ellm_model_caps &device,
                                          const ellm_profile_row &model) {
  ellm_profile_row merged{};
  merged.header.abi_version = ELLM_ABI_VERSION;
  merged.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  merged.caps.header.abi_version = ELLM_ABI_VERSION;
  merged.caps.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  merged.caps.state_mode = device.state_mode;
  merged.caps.layout_id = device.layout_id;
  merged.caps.dtype = device.dtype;
  merged.caps.page_span = device.page_span;
  merged.caps.max_batch = std::min(device.max_batch, model.caps.max_batch);
  merged.caps.max_query = std::min(device.max_query, model.caps.max_query);
  merged.caps.max_context =
      std::min(device.max_context, model.caps.max_context);
  merged.caps.feature_flags = device.feature_flags & model.caps.feature_flags;
  merged.caps.device_memory_limit = effective_memory_limit(
      device.device_memory_limit, model.caps.device_memory_limit);
  merged.exact_batch = model.exact_batch;
  merged.exact_query = model.exact_query;
  merged.vocab_size = model.vocab_size;
  merged.reserved = 0;
  return merged;
}

// A request fits a merged row only when every categorical value already
// matched, every ceiling holds, the page span is exact, the required feature
// set is a subset of the intersect, and any fixed shape equals the request.
[[nodiscard]] bool fits(const ellm_profile_row &merged,
                        const ProfileRequest &request) noexcept {
  return request.state_mode == merged.caps.state_mode &&
         request.layout_id == merged.caps.layout_id &&
         request.dtype == merged.caps.dtype &&
         request.batch <= merged.caps.max_batch &&
         request.query <= merged.caps.max_query &&
         request.context <= merged.caps.max_context &&
         request.page_span == merged.caps.page_span &&
         (request.required_features & ~merged.caps.feature_flags) == 0 &&
         (merged.exact_batch == 0 || merged.exact_batch == request.batch) &&
         (merged.exact_query == 0 || merged.exact_query == request.query);
}

// Releases a raw handle through the same validated dispatch table. Used only
// on paths where no BackendDomain exists yet to own the handle; the thunk is
// exception-guarded because a C++ backend may throw across the ABI.
void release_raw(ellm_backend_api api, ellm_handle handle,
                 HandleKind kind) noexcept {
  if (api.release == nullptr) {
    return;
  }
  ellm_release_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_release_desc));
  desc.handle = handle;
  desc.kind = static_cast<std::uint32_t>(kind);
  desc.flags = 0;
  (void)guard_thunk([&]() -> ellm_status { return api.release(&desc); });
}

template <typename Row, typename Call>
[[nodiscard]] Result<std::vector<Row>> collect_rows(Call call) {
  std::uint64_t required = 0;
  ellm_status status = guard_thunk([&]() -> ellm_status {
    return call(nullptr, std::uint64_t{0}, &required);
  });
  if (status != ELLM_STATUS_OK && status != ELLM_STATUS_RESOURCE_EXHAUSTED) {
    return fail<std::vector<Row>>(
        Error(to_status_code(status), "profile query failed"));
  }
  if (status == ELLM_STATUS_RESOURCE_EXHAUSTED && required == 0) {
    return fail<std::vector<Row>>(
        Error(StatusCode::internal_invariant, "zero profile count"));
  }

  // One fill attempt plus at most one retry when the backend reports a larger
  // required count while returning resource_exhausted.
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (required == 0) {
      return ok(std::vector<Row>{});
    }
    std::vector<Row> rows;
    try {
      if (required > static_cast<std::uint64_t>(rows.max_size())) {
        return fail<std::vector<Row>>(
            Error(StatusCode::resource_exhausted, "profile count too large"));
      }
      rows.resize(static_cast<std::size_t>(required));
    } catch (const std::bad_alloc &) {
      return fail<std::vector<Row>>(
          Error(StatusCode::resource_exhausted, "profile allocation failed"));
    }

    std::uint64_t filled = 0;
    status = guard_thunk(
        [&]() -> ellm_status { return call(rows.data(), required, &filled); });
    if (status == ELLM_STATUS_OK) {
      if (filled > required) {
        return fail<std::vector<Row>>(
            Error(StatusCode::internal_invariant, "profile count overflow"));
      }
      rows.resize(static_cast<std::size_t>(filled));
      return ok(std::move(rows));
    }
    if (status == ELLM_STATUS_RESOURCE_EXHAUSTED && filled > required) {
      required = filled;
      continue;
    }
    return fail<std::vector<Row>>(
        Error(to_status_code(status), "profile fetch failed"));
  }
  return fail<std::vector<Row>>(
      Error(StatusCode::resource_exhausted, "profile count grew twice"));
}

} // namespace

Result<ModelSource> ModelSource::from_paths(std::string manifest_path,
                                            std::string fixture_path) {
  if (manifest_path.empty() || fixture_path.empty()) {
    return fail<ModelSource>(
        Error(StatusCode::invalid_argument, "model source path is empty"));
  }
  return ok(ModelSource(std::move(manifest_path), std::move(fixture_path)));
}

ModelSource::ModelSource(std::string manifest, std::string fixture)
    : manifest_(std::move(manifest)), fixture_(std::move(fixture)) {}

ellm_model_source ModelSource::to_abi() const noexcept {
  ellm_model_source source{};
  source.header.abi_version = ELLM_ABI_VERSION;
  source.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_model_source));
  source.manifest_path = manifest_.data();
  source.manifest_path_size = manifest_.size();
  source.fixture_path = fixture_.data();
  source.fixture_path_size = fixture_.size();
  return source;
}

Result<NegotiatedProfile>
NegotiatedProfile::select(std::span<const ellm_model_caps> device,
                          std::span<const ellm_profile_row> model,
                          std::span<const ProfileRequest> choices) {
  // Caller validation happens before any backend row is considered, so a
  // malformed choice can never be hidden by an earlier success.
  for (std::size_t index = 0; index < choices.size(); ++index) {
    if (const char *what = request_violation(choices[index]); what != nullptr) {
      return fail<NegotiatedProfile>(invalid_request(index, what));
    }
  }

  // Every backend row must be internally consistent before pairing. A bad row
  // is a backend defect, not a reason to skip it and pick another row.
  for (std::size_t index = 0; index < device.size(); ++index) {
    if (const char *what = caps_violation(device[index]); what != nullptr) {
      return fail<NegotiatedProfile>(invalid_backend_row(index, what));
    }
  }
  for (std::size_t index = 0; index < model.size(); ++index) {
    const ellm_profile_row &row = model[index];
    if (ellm_check_header(&row.header, static_cast<std::uint32_t>(
                                           sizeof(ellm_profile_row))) !=
        ELLM_STATUS_OK) {
      return fail<NegotiatedProfile>(invalid_backend_row(index, "row header"));
    }
    if (const char *what = caps_violation(row.caps); what != nullptr) {
      return fail<NegotiatedProfile>(invalid_backend_row(index, what));
    }
    if (row.exact_batch != 0 && row.exact_batch > row.caps.max_batch) {
      return fail<NegotiatedProfile>(invalid_backend_row(index, "exact batch"));
    }
    if (row.exact_query != 0 && row.exact_query > row.caps.max_query) {
      return fail<NegotiatedProfile>(invalid_backend_row(index, "exact query"));
    }
    if (row.vocab_size == 0) {
      return fail<NegotiatedProfile>(invalid_backend_row(index, "vocab size"));
    }
  }

  if (device.empty() || model.empty()) {
    return fail<NegotiatedProfile>(
        Error(StatusCode::unsupported_capability, "no profile rows"));
  }

  // Try choices in order. For each choice, one device row is intersected with
  // one model row: categorical fields must agree exactly, numeric ceilings are
  // pairwise minima and feature bits are intersected. Rows from different
  // pairs are never mixed. A choice that fits no pair advances to the next
  // caller-supplied alternative on this same backend and model.
  for (std::size_t index = 0; index < choices.size(); ++index) {
    const ProfileRequest &request = choices[index];
    for (const ellm_model_caps &caps : device) {
      for (const ellm_profile_row &row : model) {
        if (!categorical_match(caps, row.caps)) {
          continue;
        }
        const ellm_profile_row merged = merge_pair(caps, row);
        if (!fits(merged, request)) {
          continue;
        }
        NegotiatedProfile selected;
        selected.choice_index = index;
        selected.actual = merged;
        return ok(selected);
      }
    }
  }
  return fail<NegotiatedProfile>(
      Error(StatusCode::unsupported_capability, "no compatible profile"));
}

BackendSession::BackendSession(
    std::shared_ptr<BackendDomain> domain, Device device, Model model,
    NegotiatedProfile profile,
    std::shared_ptr<detail::TransferStore> transfers) noexcept
    : domain_(std::move(domain)), device_(std::move(device)),
      model_(std::move(model)), profile_(profile),
      transfers_(std::move(transfers)) {}

BackendSession::BackendSession(BackendSession &&) noexcept = default;

// A member swap hands the destination's old session to the rvalue source. Its
// destructor then releases the old model before its device in declaration
// order. Default member-wise assignment would close the old device first, fail
// while the old model is still live, and discard the failed close.
BackendSession &BackendSession::operator=(BackendSession &&other) noexcept {
  if (this != &other) {
    domain_.swap(other.domain_);
    device_.swap(other.device_);
    model_.swap(other.model_);
    std::swap(profile_, other.profile_);
    transfers_.swap(other.transfers_);
  }
  return *this;
}

BackendSession::~BackendSession() noexcept = default;

Result<void> BackendSession::close() noexcept {
  if (model_) {
    auto closed = model_.close_requiring_proof();
    if (!closed) {
      return fail<void>(closed.error());
    }
  }
  if (device_) {
    auto closed = device_.close_requiring_proof();
    if (!closed) {
      return fail<void>(closed.error());
    }
  }
  domain_.reset();
  transfers_.reset();
  return ok();
}

Result<void>
BackendSession::validate_batch(const ellm_batch_desc &batch) const noexcept {
  if (!domain_) {
    return fail<void>(Error(StatusCode::internal_invariant, "session moved"));
  }
  if (ellm_check_header(&batch.header,
                        static_cast<std::uint32_t>(sizeof(ellm_batch_desc))) !=
      ELLM_STATUS_OK) {
    return fail<void>(Error(StatusCode::invalid_argument, "batch header"));
  }
  if (batch.model != model_.get()) {
    return fail<void>(Error(StatusCode::invalid_argument, "batch model"));
  }
  if (auto valid = domain_->validate(batch.model, HandleKind::model); !valid) {
    return valid;
  }
  if (batch.mode != profile_.actual.caps.state_mode) {
    return fail<void>(Error(StatusCode::invalid_argument, "batch mode"));
  }
  if (batch.layout_id != profile_.actual.caps.layout_id) {
    return fail<void>(Error(StatusCode::invalid_argument, "batch layout"));
  }
  if (batch.item_count > profile_.actual.caps.max_batch) {
    return fail<void>(
        Error(StatusCode::unsupported_capability, "batch too wide"));
  }
  if (profile_.actual.exact_batch != 0 &&
      batch.item_count != profile_.actual.exact_batch) {
    return fail<void>(Error(StatusCode::unsupported_capability, "batch shape"));
  }
  if (batch.item_count != 0 && batch.items == nullptr) {
    return fail<void>(Error(StatusCode::invalid_argument, "batch items"));
  }
  for (std::uint64_t index = 0; index < batch.item_count; ++index) {
    const ellm_batch_item &item = batch.items[index];
    if (item.query_count > profile_.actual.caps.max_query) {
      return fail<void>(
          Error(StatusCode::unsupported_capability, "query too wide"));
    }
    if (profile_.actual.exact_query != 0 &&
        item.query_count != profile_.actual.exact_query) {
      return fail<void>(
          Error(StatusCode::unsupported_capability, "query shape"));
    }
    if (item.prior_kv > profile_.actual.caps.max_context) {
      return fail<void>(
          Error(StatusCode::unsupported_capability, "kv over context"));
    }
    if (item.query_count > profile_.actual.caps.max_context - item.prior_kv) {
      return fail<void>(
          Error(StatusCode::unsupported_capability, "window overflow"));
    }
    if (auto valid =
            domain_->validate(item.sequence_state, HandleKind::sequence);
        !valid) {
      return valid;
    }
  }
  return ok();
}

Result<ProbedDevice> BackendRegistry::open_device(std::string_view id) const {
  auto found = find(id);
  if (!found) {
    return fail<ProbedDevice>(found.error());
  }
  const ellm_backend_api api = found.value().api;

  // 1. Open ordinal 0. A non-OK status is terminal: no cross-backend retry.
  ellm_handle raw_device = ELLM_HANDLE_INVALID;
  {
    ellm_open_device_desc desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_open_device_desc));
    desc.device_ordinal = 0;
    desc.reserved = 0;
    desc.device_out = &raw_device;
    const ellm_status status =
        guard_thunk([&]() -> ellm_status { return api.open_device(&desc); });
    if (status != ELLM_STATUS_OK) {
      return fail<ProbedDevice>(
          Error(to_status_code(status), "open_device failed"));
    }
  }

  // The backend allocates the owner; the core never fabricates one.
  const std::uint32_t owner = ellm_handle_owner(raw_device);
  if (owner == 0 || owner >= (std::uint32_t{1} << ELLM_HANDLE_OWNER_BITS)) {
    // No domain can own the handle, so release it here rather than leaking it.
    release_raw(api, raw_device, HandleKind::device);
    return fail<ProbedDevice>(
        Error(StatusCode::internal_invariant, "open_device owner"));
  }
  auto domain_result = BackendDomain::create(api, owner);
  if (!domain_result) {
    // Ownership construction failed before the device was adopted.
    release_raw(api, raw_device, HandleKind::device);
    return fail<ProbedDevice>(domain_result.error());
  }
  std::shared_ptr<BackendDomain> domain = std::move(domain_result).value();

  auto device_result = Device::adopt(domain, raw_device);
  if (!device_result) {
    return fail<ProbedDevice>(device_result.error());
  }
  Device device = std::move(device_result).value();

  // 2. Probe with a bounded row array. Zero device rows are unsupported.
  auto device_rows = collect_rows<ellm_model_caps>(
      [&](ellm_model_caps *rows, std::uint64_t capacity,
          std::uint64_t *count) -> ellm_status {
        ellm_probe_desc desc{};
        desc.header.abi_version = ELLM_ABI_VERSION;
        desc.header.struct_size =
            static_cast<std::uint32_t>(sizeof(ellm_probe_desc));
        desc.device = device.get();
        desc.profiles = rows;
        desc.capacity = capacity;
        desc.count_out = count;
        return api.probe(&desc);
      });
  if (!device_rows) {
    return fail<ProbedDevice>(device_rows.error());
  }
  if (device_rows.value().empty()) {
    return fail<ProbedDevice>(
        Error(StatusCode::unsupported_capability, "device has no profiles"));
  }

  // A row may only promise an operation the validated table provides. This
  // covers the optional slots and the slot-less extensions. The check runs
  // before the model is loaded and before any profile is exposed, so a lying
  // device row costs nothing downstream.
  const std::uint32_t provided_operations =
      api.provided_features & kTableBackedFeatureMask;
  for (std::size_t index = 0; index < device_rows.value().size(); ++index) {
    const std::uint32_t unprovided = device_rows.value()[index].feature_flags &
                                     kTableBackedFeatureMask &
                                     ~provided_operations;
    if (unprovided != 0) {
      return fail<ProbedDevice>(unprovided_optional(index, "device"));
    }
  }
  return ok(ProbedDevice(std::move(domain), std::move(device),
                         std::move(device_rows).value()));
}

Result<BackendSession>
BackendRegistry::open(std::string_view id, const ModelSource &source,
                      std::span<const ProfileRequest> choices) const {
  auto probed = open_device(id);
  if (!probed) {
    return fail<BackendSession>(probed.error());
  }
  return std::move(probed).value().load(source, choices);
}

ProbedDevice::ProbedDevice(std::shared_ptr<BackendDomain> domain, Device device,
                           std::vector<ellm_model_caps> device_rows) noexcept
    : domain_(std::move(domain)), device_(std::move(device)),
      device_rows_(std::move(device_rows)) {}

ProbedDevice::ProbedDevice(ProbedDevice &&other) noexcept
    : domain_(std::move(other.domain_)), device_(std::move(other.device_)),
      device_rows_(std::move(other.device_rows_)) {
  other.domain_.reset();
  other.device_rows_.clear();
}

ProbedDevice &ProbedDevice::operator=(ProbedDevice &&other) noexcept {
  if (this != &other) {
    domain_ = std::move(other.domain_);
    device_ = std::move(other.device_);
    device_rows_ = std::move(other.device_rows_);
    other.domain_.reset();
    other.device_rows_.clear();
  }
  return *this;
}

Result<BackendSession>
ProbedDevice::load(const ModelSource &source,
                   std::span<const ProfileRequest> choices) && {
  if (!domain_ || !device_) {
    return fail<BackendSession>(
        Error(StatusCode::internal_invariant, "probed device is moved"));
  }
  const ellm_backend_api api = domain_->api();
  const std::uint32_t provided_operations =
      api.provided_features & kTableBackedFeatureMask;

  // A caller that requires a slot-reusing table-backed extension (for example
  // ELLM_FEATURE_MEMORY_REPORT for governed execution) is refused before the
  // model is loaded when the validated table does not provide it. Legacy
  // callers requiring only dense state are unaffected.
  for (std::size_t index = 0; index < choices.size(); ++index) {
    if (const char *what = request_violation(choices[index]); what != nullptr) {
      return fail<BackendSession>(invalid_request(index, what));
    }
  }
  // Reject before loading only when no caller-supplied alternative can fit
  // the validated table; a later alternative that fits still negotiates.
  bool any_compatible = false;
  for (const ProfileRequest &choice : choices) {
    const std::uint32_t missing = choice.required_features &
                                  kTableBackedFeatureMask &
                                  ~provided_operations;
    if (missing == 0) {
      any_compatible = true;
      break;
    }
  }
  if (!any_compatible) {
    return fail<BackendSession>(
        Error(StatusCode::unsupported_capability,
              "requested extension feature is not provided by the backend"));
  }

  // 3. Load the model from the owned sized views.
  const ellm_model_source abi_source = source.to_abi();
  ellm_handle raw_model = ELLM_HANDLE_INVALID;
  {
    ellm_load_model_desc desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_load_model_desc));
    desc.device = device_.get();
    desc.source = &abi_source;
    desc.model_out = &raw_model;
    const ellm_status status =
        guard_thunk([&]() -> ellm_status { return api.load_model(&desc); });
    if (status != ELLM_STATUS_OK) {
      return fail<BackendSession>(
          Error(to_status_code(status), "load_model failed"));
    }
  }
  auto model_result = Model::adopt(domain_, raw_model);
  if (!model_result) {
    return fail<BackendSession>(model_result.error());
  }
  Model model = std::move(model_result).value();

  // 4. Fetch the model rows and negotiate. Any failure here unwinds the model
  // and then the device through their owners.
  auto model_rows = collect_rows<ellm_profile_row>(
      [&](ellm_profile_row *rows, std::uint64_t capacity,
          std::uint64_t *count) -> ellm_status {
        ellm_model_caps_desc desc{};
        desc.header.abi_version = ELLM_ABI_VERSION;
        desc.header.struct_size =
            static_cast<std::uint32_t>(sizeof(ellm_model_caps_desc));
        desc.model = model.get();
        desc.profiles = rows;
        desc.capacity = capacity;
        desc.count_out = count;
        return api.model_caps(&desc);
      });
  if (!model_rows) {
    return fail<BackendSession>(model_rows.error());
  }
  for (std::size_t index = 0; index < model_rows.value().size(); ++index) {
    const std::uint32_t unprovided =
        model_rows.value()[index].caps.feature_flags & kTableBackedFeatureMask &
        ~provided_operations;
    if (unprovided != 0) {
      return fail<BackendSession>(unprovided_optional(index, "model"));
    }
  }

  auto profile = NegotiatedProfile::select(
      std::span<const ellm_model_caps>(device_rows_),
      std::span<const ellm_profile_row>(model_rows.value()), choices);
  if (!profile) {
    return fail<BackendSession>(profile.error());
  }

  std::shared_ptr<detail::TransferStore> transfers;
  try {
    transfers = std::make_shared<detail::TransferStore>();
  } catch (const std::bad_alloc &) {
    return fail<BackendSession>(
        Error(StatusCode::resource_exhausted, "transfer store"));
  }

  return ok(BackendSession(std::move(domain_), std::move(device_),
                           std::move(model), std::move(profile).value(),
                           std::move(transfers)));
}

} // namespace edgellm

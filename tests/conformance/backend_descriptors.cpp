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

// T-M2-02.descriptors: an execution batch is copied and validated only after
// every range, pointer, identity and cursor invariant holds, with an
// overflow-safe range predicate. Poll keeps call success separate from
// completion state, a raw result is borrowed until one checked adoption, and a
// result row/selection is validated and copied before it is published. A
// malformed backend response is internal_invariant, a caller or batch violation
// is invalid_argument, and exceeding the negotiated profile is
// unsupported_capability.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <common/abi_guard.hpp>
#include <common/handle_table.hpp>
#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/backend/mock_events.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/types.hpp>
#include <execution/descriptors.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDescriptor;
using edgellm::BackendDomain;
using edgellm::BackendRegistry;
using edgellm::BackendSession;
using edgellm::CheckedBatch;
using edgellm::CompletionState;
using edgellm::EventHandle;
using edgellm::ExecutionResult;
using edgellm::HandleKind;
using edgellm::MockEventPoll;
using edgellm::MockEventStep;
using edgellm::MockEventStream;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::ResultHandle;
using edgellm::SequenceHandle;
using edgellm::StatusCode;
using edgellm::backend::HandleTable;
using edgellm::backend::OwnerIdAllocator;

constexpr std::size_t kSlots = 2300;
constexpr std::uint64_t kNoOverride = std::numeric_limits<std::uint64_t>::max();

static_assert(!std::is_copy_constructible_v<CheckedBatch>);
static_assert(!std::is_copy_assignable_v<CheckedBatch>);
static_assert(std::is_nothrow_move_constructible_v<CheckedBatch>);
static_assert(!std::is_copy_constructible_v<ExecutionResult>);
static_assert(std::is_nothrow_move_constructible_v<ExecutionResult>);

// --- Scripted test backend -------------------------------------------------

// One poll script. The stream borrows `steps`, which is stable because the
// script lives on the heap behind a unique_ptr.
struct EventScript {
  std::vector<MockEventStep> steps;
  MockEventStream stream;

  explicit EventScript(std::vector<MockEventStep> script)
      : steps(std::move(script)), stream(steps) {}
};

struct ResultScript {
  std::uint32_t selection_mode = ELLM_SELECTION_NONE;
  std::vector<ellm_result_item> rows;
  std::vector<float> logits;
  std::int32_t token = -1;
  bool corrupt_header = false;
  std::uint64_t item_count_override = kNoOverride;
  // Zero means "leave the caller's capacity in place".
  std::uint32_t item_capacity_override = 0;
  std::uint64_t row_scribble = 0;
  std::uint64_t written_override = kNoOverride;
  std::uint64_t selection_scribble = 0;
};

struct TestBackend {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::vector<ellm_model_caps> device_rows;
  std::vector<ellm_profile_row> model_rows;

  std::unordered_map<std::uint64_t, std::unique_ptr<EventScript>> scripts;
  std::unordered_map<std::uint64_t, std::uint64_t> event_result;
  std::unordered_map<std::uint64_t, ResultScript> results;
  std::unordered_map<std::uint64_t, std::uint32_t> result_release_counts;
  ResultScript result_script;
  ellm_status call_status = ELLM_STATUS_OK;
  // Adversarial envelope modes. `terminal_on_pending` writes terminal bytes
  // but returns a pending/timeout call status; the others write a
  // self-contradictory terminal envelope on an OK call.
  enum class EnvelopeSpoof {
    none,
    terminal_on_pending,
    pending_with_result,
    error_with_result,
    ok_with_positive_status,
  };
  EnvelopeSpoof envelope_spoof = EnvelopeSpoof::none;

  std::uint32_t open_calls = 0;
  std::uint32_t probe_calls = 0;
  std::uint32_t load_calls = 0;
  std::uint32_t caps_calls = 0;
  std::uint32_t create_sequence_calls = 0;
  std::uint32_t poll_calls = 0;
  std::uint32_t read_result_calls = 0;
  std::uint32_t read_selection_calls = 0;
  std::uint32_t release_calls = 0;

  explicit TestBackend(OwnerIdAllocator::Lease value)
      : lease(value), table(value.owner, value.generation_base, kSlots) {}
};

template <std::size_t I> TestBackend &backend() {
  static TestBackend instance = []() -> TestBackend {
    auto lease = OwnerIdAllocator::process().acquire();
    if (!lease) {
      std::fprintf(stderr, "FATAL: owner id allocation failed\n");
      std::terminate();
    }
    return TestBackend{lease.value()};
  }();
  return instance;
}

template <std::size_t I> void reset() {
  TestBackend &b = backend<I>();
  b.device_rows.clear();
  b.model_rows.clear();
  b.scripts.clear();
  b.event_result.clear();
  b.results.clear();
  b.result_release_counts.clear();
  b.result_script = ResultScript{};
  b.call_status = ELLM_STATUS_OK;
  b.envelope_spoof = TestBackend::EnvelopeSpoof::none;
  b.open_calls = 0;
  b.probe_calls = 0;
  b.load_calls = 0;
  b.caps_calls = 0;
  b.create_sequence_calls = 0;
  b.poll_calls = 0;
  b.read_result_calls = 0;
  b.read_selection_calls = 0;
  b.release_calls = 0;
}

void reset_all() { reset<0>(); }

template <typename Desc, typename Body>
ellm_status guarded(TestBackend &b, const Desc *desc, Body &&body) noexcept {
  return edgellm::guard_thunk([&]() -> ellm_status {
    if (desc == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (ellm_check_header(&desc->header, static_cast<std::uint32_t>(
                                             sizeof(Desc))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    return std::invoke(std::forward<Body>(body), b);
  });
}

template <typename Row>
ellm_status fill_rows(const std::vector<Row> &source, Row *out,
                      std::uint64_t capacity, std::uint64_t *count_out) {
  if (out == nullptr || capacity < source.size()) {
    *count_out = source.size();
    return source.empty() ? ELLM_STATUS_OK : ELLM_STATUS_RESOURCE_EXHAUSTED;
  }
  std::copy(source.begin(), source.end(), out);
  *count_out = source.size();
  return ELLM_STATUS_OK;
}

template <std::size_t I>
ellm_status open_device_thunk(const ellm_open_device_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.open_calls;
    if (desc->device_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto handle = b.table.allocate(HandleKind::device);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->device_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status probe_thunk(const ellm_probe_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.probe_calls;
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    return fill_rows(b.device_rows, desc->profiles, desc->capacity,
                     desc->count_out);
  });
}

template <std::size_t I>
ellm_status load_model_thunk(const ellm_load_model_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.load_calls;
    if (desc->model_out == nullptr || desc->source == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = b.table.allocate(HandleKind::model, desc->device);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->model_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status model_caps_thunk(const ellm_model_caps_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.caps_calls;
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->model, HandleKind::model); !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    return fill_rows(b.model_rows, desc->profiles, desc->capacity,
                     desc->count_out);
  });
}

template <std::size_t I>
ellm_status
create_sequence_thunk(const ellm_create_sequence_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.create_sequence_calls;
    if (desc->sequence_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->model, HandleKind::model); !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = b.table.allocate(HandleKind::sequence, desc->model);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->sequence_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status poll_thunk(const ellm_poll_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.poll_calls;
    if (desc->completion_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->event, HandleKind::event); !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    const bool spoof_terminal =
        b.envelope_spoof == TestBackend::EnvelopeSpoof::terminal_on_pending;
    if (b.call_status != ELLM_STATUS_OK && !spoof_terminal) {
      // A failed call leaves the caller's completion untouched.
      return b.call_status;
    }
    auto script = b.scripts.find(desc->event);
    if (script == b.scripts.end()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const MockEventPoll step = script->second->stream.poll();
    desc->completion_out->header.abi_version = ELLM_ABI_VERSION;
    desc->completion_out->header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_completion));

    if (step.state == CompletionState::ok) {
      std::uint64_t &raw = b.event_result[desc->event];
      if (raw == ELLM_HANDLE_INVALID) {
        auto allocated = b.table.allocate(HandleKind::result, desc->event);
        if (!allocated) {
          return edgellm::to_abi_status(allocated.error().code());
        }
        raw = allocated.value();
        b.results[raw] = b.result_script;
      }
      desc->completion_out->completion_state = ELLM_COMPLETION_OK;
      desc->completion_out->operation_status =
          edgellm::to_abi_status(step.operation_status);
      desc->completion_out->result = raw;
      if (b.envelope_spoof == TestBackend::EnvelopeSpoof::pending_with_result) {
        desc->completion_out->completion_state = ELLM_COMPLETION_PENDING;
        desc->completion_out->operation_status = ELLM_STATUS_OK;
        desc->completion_out->result = ellm_handle{1};
      } else if (b.envelope_spoof ==
                 TestBackend::EnvelopeSpoof::error_with_result) {
        desc->completion_out->completion_state = ELLM_COMPLETION_ERROR;
        desc->completion_out->result = raw;
      } else if (b.envelope_spoof ==
                 TestBackend::EnvelopeSpoof::ok_with_positive_status) {
        desc->completion_out->operation_status = ELLM_STATUS_PENDING;
      }
      // A pending/timeout call status may not prove this terminal envelope.
      return spoof_terminal ? b.call_status : ELLM_STATUS_OK;
    }
    if (step.state == CompletionState::error) {
      desc->completion_out->completion_state = ELLM_COMPLETION_ERROR;
      desc->completion_out->operation_status =
          edgellm::to_abi_status(step.operation_status);
      desc->completion_out->result = ELLM_HANDLE_INVALID;
      if (b.envelope_spoof == TestBackend::EnvelopeSpoof::error_with_result) {
        desc->completion_out->result = b.event_result.count(desc->event) != 0
                                           ? b.event_result[desc->event]
                                           : (ellm_handle{1});
      }
      return spoof_terminal ? b.call_status : ELLM_STATUS_OK;
    }
    desc->completion_out->completion_state = ELLM_COMPLETION_PENDING;
    desc->completion_out->operation_status = ELLM_STATUS_OK;
    desc->completion_out->result = ELLM_HANDLE_INVALID;
    if (b.envelope_spoof == TestBackend::EnvelopeSpoof::pending_with_result) {
      desc->completion_out->result = ellm_handle{1};
    }
    return spoof_terminal ? b.call_status : ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status read_result_thunk(const ellm_read_result_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.read_result_calls;
    if (desc->items_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->result, HandleKind::result);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto found = b.results.find(desc->result);
    if (found == b.results.end()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    ResultScript &script = found->second;
    ellm_result_desc *out = desc->items_out;
    if (script.corrupt_header) {
      out->header.abi_version = (std::uint32_t{2} << 16) | 1u;
      out->header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_result_desc));
    } else {
      out->header.abi_version = ELLM_ABI_VERSION;
      out->header.struct_size =
          static_cast<std::uint32_t>(sizeof(ellm_result_desc));
    }
    // The writes are bounded by the capacity the caller offered, before any
    // malformed override is published back to the caller.
    const std::uint64_t offered = out->item_capacity;
    out->selection_mode = script.selection_mode;
    out->item_count = script.item_count_override != kNoOverride
                          ? script.item_count_override
                          : script.rows.size();
    if (out->items != nullptr) {
      const std::uint64_t writable =
          std::min<std::uint64_t>(script.rows.size(), offered);
      for (std::uint64_t index = 0; index < writable; ++index) {
        out->items[index] = script.rows[static_cast<std::size_t>(index)];
      }
      // A buggy backend that scribbles into the core's padding.
      for (std::uint64_t index = 0; index < script.row_scribble; ++index) {
        out->items[offered + index] = ellm_result_item{};
      }
    }
    if (script.item_capacity_override != 0) {
      out->item_capacity = script.item_capacity_override;
    }
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status
read_selection_thunk(const ellm_read_selection_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.read_selection_calls;
    if (desc->written_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = b.table.validate(desc->result, HandleKind::result);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto found = b.results.find(desc->result);
    if (found == b.results.end()) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    const ResultScript &script = found->second;
    std::uint64_t written = 0;
    if (desc->selection_mode == ELLM_SELECTION_LOGITS) {
      if (desc->logits == nullptr) {
        return ELLM_STATUS_INVALID_ARGUMENT;
      }
      if (desc->range.offset > script.logits.size()) {
        return ELLM_STATUS_INVALID_ARGUMENT;
      }
      const std::uint64_t available =
          static_cast<std::uint64_t>(script.logits.size()) - desc->range.offset;
      const std::uint64_t count =
          std::min({desc->range.length, desc->capacity, available});
      for (std::uint64_t index = 0; index < count; ++index) {
        desc->logits[index] =
            script.logits[static_cast<std::size_t>(desc->range.offset + index)];
      }
      for (std::uint64_t index = 0; index < script.selection_scribble;
           ++index) {
        desc->logits[desc->capacity + index] = 1.0e30f;
      }
      written = count;
    } else if (desc->selection_mode == ELLM_SELECTION_TOKEN) {
      if (desc->tokens == nullptr) {
        return ELLM_STATUS_INVALID_ARGUMENT;
      }
      desc->tokens[0] = script.token;
      for (std::uint64_t index = 0; index < script.selection_scribble;
           ++index) {
        desc->tokens[desc->capacity + index] = 0x12345678;
      }
      written = 1;
    } else {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (script.written_override != kNoOverride) {
      written = script.written_override;
    }
    *desc->written_out = written;
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status release_thunk(const ellm_release_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &b) -> ellm_status {
    ++b.release_calls;
    if (desc->kind != ellm_handle_kind(desc->handle)) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto released = b.table.release(desc->handle);
    if (!released) {
      return edgellm::to_abi_status(released.error().code());
    }
    if (desc->kind == ELLM_HANDLE_RESULT) {
      ++b.result_release_counts[desc->handle];
    }
    return ELLM_STATUS_OK;
  });
}

template <typename Desc>
ellm_status unsupported_thunk(const Desc *desc) noexcept {
  if (desc == nullptr) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  return ELLM_STATUS_UNSUPPORTED_CAPABILITY;
}

template <std::size_t I> ellm_backend_api api_for() {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_backend_api));
  // The scripted table really provides device sampling so a row may advertise
  // it; the slot is never dispatched by these tests.
  api.provided_features = ELLM_FEATURE_DEVICE_SAMPLING;
  api.device_sampling = unsupported_thunk<ellm_device_sampling_desc>;
  api.open_device = &open_device_thunk<I>;
  api.probe = &probe_thunk<I>;
  api.load_model = &load_model_thunk<I>;
  api.model_caps = &model_caps_thunk<I>;
  api.create_sequence = &create_sequence_thunk<I>;
  api.reserve = unsupported_thunk<ellm_reserve_desc>;
  api.estimate = unsupported_thunk<ellm_estimate_desc>;
  api.prepare = unsupported_thunk<ellm_prepare_desc>;
  api.submit = unsupported_thunk<ellm_submit_desc>;
  api.poll = &poll_thunk<I>;
  api.read_result = &read_result_thunk<I>;
  api.read_selection = &read_selection_thunk<I>;
  api.release = &release_thunk<I>;
  api.telemetry = unsupported_thunk<ellm_telemetry_desc>;
  api.drain = unsupported_thunk<ellm_drain_desc>;
  return api;
}

template <std::size_t I> const ellm_backend_api &api_ref() {
  static const ellm_backend_api api = api_for<I>();
  return api;
}

// --- Fixtures --------------------------------------------------------------

ellm_model_caps make_caps(std::uint32_t mode, std::uint32_t layout,
                          std::uint32_t batch, std::uint32_t query,
                          std::uint32_t context, std::uint32_t page_span,
                          std::uint32_t features) {
  ellm_model_caps caps{};
  caps.header.abi_version = ELLM_ABI_VERSION;
  caps.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_model_caps));
  caps.state_mode = mode;
  caps.layout_id = layout;
  caps.dtype = ELLM_DTYPE_F16;
  caps.max_batch = batch;
  caps.max_query = query;
  caps.max_context = context;
  caps.page_span = page_span;
  caps.feature_flags = features;
  return caps;
}

ellm_model_caps dense_caps(std::uint32_t batch, std::uint32_t query,
                           std::uint32_t context,
                           std::uint32_t features = ELLM_FEATURE_DENSE) {
  return make_caps(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, batch, query,
                   context, 0, features);
}

ellm_model_caps paged_caps(std::uint32_t batch, std::uint32_t query,
                           std::uint32_t context, std::uint32_t page_span) {
  return make_caps(ELLM_STATE_MODE_PAGED, ELLM_LAYOUT_PAGED, batch, query,
                   context, page_span, ELLM_FEATURE_PAGED);
}

ellm_profile_row make_row(const ellm_model_caps &caps,
                          std::uint32_t exact_batch = 0,
                          std::uint32_t exact_query = 0,
                          std::uint32_t vocab_size = 260) {
  ellm_profile_row row{};
  row.header.abi_version = ELLM_ABI_VERSION;
  row.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_profile_row));
  row.caps = caps;
  row.exact_batch = exact_batch;
  row.exact_query = exact_query;
  row.vocab_size = vocab_size;
  row.reserved = 0;
  return row;
}

ProfileRequest make_request(std::uint32_t mode, std::uint32_t layout,
                            std::uint32_t page_span, std::uint32_t batch,
                            std::uint32_t query, std::uint32_t context,
                            std::uint32_t features) {
  ProfileRequest request;
  request.state_mode = mode;
  request.layout_id = layout;
  request.dtype = ELLM_DTYPE_F16;
  request.page_span = page_span;
  request.batch = batch;
  request.query = query;
  request.context = context;
  request.required_features = features;
  return request;
}

ProfileRequest dense_request(std::uint32_t batch, std::uint32_t query,
                             std::uint32_t context,
                             std::uint32_t features = ELLM_FEATURE_DENSE) {
  return make_request(ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE, 0, batch, query,
                      context, features);
}

ProfileRequest paged_request(std::uint32_t page_span, std::uint32_t batch,
                             std::uint32_t query, std::uint32_t context) {
  return make_request(ELLM_STATE_MODE_PAGED, ELLM_LAYOUT_PAGED, page_span,
                      batch, query, context, ELLM_FEATURE_PAGED);
}

ModelSource make_source() {
  auto created = ModelSource::from_paths("model.json", "fixture.bin");
  if (!created) {
    std::terminate();
  }
  return std::move(created).value();
}

BackendRegistry make_registry() {
  BackendRegistry registry;
  const auto added = registry.add(
      BackendDescriptor{.id = "test", .device = "cpu", .api = api_ref<0>()});
  CHECK(added.has_value());
  return registry;
}

edgellm::Result<BackendSession> open_session(const ProfileRequest &request) {
  BackendRegistry registry = make_registry();
  const ModelSource source = make_source();
  const std::array<ProfileRequest, 1> choices{request};
  return registry.open("test", source,
                       std::span<const ProfileRequest>(choices));
}

std::shared_ptr<BackendDomain> test_domain() {
  auto created = BackendDomain::create(api_ref<0>(), backend<0>().lease.owner);
  CHECK(created.has_value());
  return created ? created.value() : nullptr;
}

// Allocates a live sequence through the backend table.
ellm_handle make_sequence(ellm_handle model) {
  ellm_handle out = ELLM_HANDLE_INVALID;
  ellm_create_sequence_desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_create_sequence_desc));
  desc.model = model;
  desc.sequence_out = &out;
  CHECK(api_ref<0>().create_sequence(&desc) == ELLM_STATUS_OK);
  return out;
}

template <typename Body>
void with_session(const ProfileRequest &request, Body &&body) {
  auto opened = open_session(request);
  CHECK(opened.has_value());
  if (!opened) {
    return;
  }
  BackendSession session = std::move(opened).value();
  std::shared_ptr<BackendDomain> domain = test_domain();
  if (!domain) {
    return;
  }
  auto sequence = SequenceHandle::adopt(domain, make_sequence(session.model()));
  CHECK(sequence.has_value());
  if (!sequence) {
    return;
  }
  std::forward<Body>(body)(session, domain, sequence.value().get());
}

ellm_handle make_event(std::initializer_list<MockEventStep> steps) {
  TestBackend &b = backend<0>();
  auto allocated = b.table.allocate(HandleKind::event);
  CHECK(allocated.has_value());
  if (!allocated) {
    return ELLM_HANDLE_INVALID;
  }
  b.scripts[allocated.value()] =
      std::make_unique<EventScript>(std::vector<MockEventStep>(steps));
  return allocated.value();
}

template <typename Desc> Desc make_desc() {
  Desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(Desc));
  return desc;
}

struct BatchFixture {
  std::vector<ellm_batch_item> items;
  std::vector<std::int32_t> tokens;
  std::vector<std::uint32_t> positions;
  std::vector<std::uint32_t> pages;
  std::vector<std::uint32_t> slots;
  ellm_batch_desc desc{};

  BatchFixture &bind(ellm_handle model, std::uint32_t mode,
                     std::uint32_t layout) {
    desc = ellm_batch_desc{};
    desc.header.abi_version = ELLM_ABI_VERSION;
    desc.header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_batch_desc));
    desc.model = model;
    desc.layout_id = layout;
    desc.mode = mode;
    desc.items = items.empty() ? nullptr : items.data();
    desc.item_count = items.size();
    desc.tokens = tokens.empty() ? nullptr : tokens.data();
    desc.token_count = tokens.size();
    desc.positions = positions.empty() ? nullptr : positions.data();
    desc.position_count = positions.size();
    desc.page_ids = pages.empty() ? nullptr : pages.data();
    desc.page_count = pages.size();
    desc.write_slots = slots.empty() ? nullptr : slots.data();
    desc.slot_count = slots.size();
    return *this;
  }
};

ellm_batch_item make_item(ellm_handle sequence, ellm_request_key request,
                          std::uint64_t epoch, std::uint32_t prior_kv,
                          std::uint32_t query_count, std::uint64_t token_offset,
                          std::uint64_t position_offset,
                          std::uint32_t emit = ELLM_EMIT_NEXT_TOKEN) {
  ellm_batch_item item{};
  item.request = request;
  item.epoch = epoch;
  item.prior_kv = prior_kv;
  item.query_count = query_count;
  item.emit_policy = emit;
  item.reserved = 0;
  item.token_range = {token_offset, query_count};
  item.position_range = {position_offset, query_count};
  item.page_range = {0, 0};
  item.write_slot_range = {0, 0};
  item.sequence_state = sequence;
  return item;
}

BatchFixture valid_dense_batch(ellm_handle model, ellm_handle sequence) {
  BatchFixture batch;
  batch.tokens = {11, 12};
  batch.positions = {5, 6};
  batch.items.push_back(make_item(sequence, {3, 1}, 7, 0, 2, 0, 0));
  batch.bind(model, ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
  return batch;
}

ellm_result_item
make_result_row(ellm_request_key request, std::uint64_t epoch,
                std::uint32_t processed_count, std::uint32_t disposition,
                ellm_range selected = {0, 0},
                ellm_handle selected_data = ELLM_HANDLE_INVALID,
                std::uint32_t selected_count = 0) {
  ellm_result_item row{};
  row.request = request;
  row.epoch = epoch;
  row.processed_count = processed_count;
  row.state_disposition = disposition;
  row.selected = selected;
  row.selected_data = selected_data;
  row.selected_count = selected_count;
  return row;
}

// Polls until terminal and returns the last successful completion.
bool poll_terminal(BackendSession &session, EventHandle &event,
                   ellm_completion &completion) {
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto polled = session.poll(event, 0);
    CHECK(polled.has_value());
    if (!polled) {
      return false;
    }
    completion = polled.value();
    if (completion.completion_state != ELLM_COMPLETION_PENDING) {
      return true;
    }
  }
  CHECK(false);
  return false;
}

// --- CheckedBatch cases ----------------------------------------------------

void test_valid_dense_batch() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked.has_value()) {
          return;
        }
        const CheckedBatch &copy = checked.value();
        CHECK(copy.model() == session.model());
        CHECK(copy.mode() == ELLM_STATE_MODE_DENSE);
        CHECK(copy.layout_id() == ELLM_LAYOUT_DENSE);
        CHECK(copy.items().size() == 1);
        CHECK(copy.items()[0].query_count == 2);
        CHECK(copy.tokens().size() == 2);
        CHECK(copy.tokens()[0] == 11);
        CHECK(copy.positions()[1] == 6);
        CHECK(copy.page_ids().empty());
        CHECK(copy.write_slots().empty());
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_batch_null_and_count_discipline() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.tokens = nullptr;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.positions = nullptr;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.items = nullptr;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.item_count = 0;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_range_overflow_red_seam() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        // The naive end-offset predicate this task replaces accepts the wrap.
        const std::uint64_t offset = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t length = 2;
        CHECK(offset + length <= 8);

        BatchFixture batch;
        batch.tokens.assign(8, 0);
        batch.positions = {0, 1};
        ellm_batch_item item = make_item(sequence, {3, 1}, 7, 0, 2, offset, 0);
        batch.items.push_back(item);
        batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);

        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(!checked.has_value());
        if (!checked) {
          CHECK(checked.error().code() == StatusCode::invalid_argument);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_one_past_end_and_empty_tail() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch;
          batch.tokens = {11, 12};
          batch.positions = {0, 1};
          ellm_batch_item item = make_item(sequence, {3, 1}, 7, 0, 2, 2, 0);
          batch.items.push_back(item);
          batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].page_range = {0, 0};
          batch.items[0].write_slot_range = {0, 0};
          batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(checked.has_value());
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_empty_tail_paged_layout() {
  reset_all();
  backend<0>().device_rows = {paged_caps(2, 8, 64, 16)};
  backend<0>().model_rows = {make_row(paged_caps(2, 8, 64, 16))};
  with_session(
      paged_request(16, 2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        BatchFixture batch;
        batch.tokens = {11, 12};
        batch.positions = {0, 1};
        batch.pages = {0, 1, 2, 3};
        batch.slots = {0, 1, 2, 3};
        ellm_batch_item item = make_item(sequence, {3, 1}, 7, 0, 2, 0, 0);
        item.page_range = {4, 0};       // empty tail at offset == count
        item.write_slot_range = {4, 0}; // empty tail at offset == count
        batch.items.push_back(item);
        batch.bind(session.model(), ELLM_STATE_MODE_PAGED, ELLM_LAYOUT_PAGED);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (checked) {
          CHECK(checked.value().page_ids().size() == 4);
          CHECK(checked.value().write_slots().size() == 4);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_sequence_ownership() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].sequence_state = ELLM_HANDLE_INVALID;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].sequence_state =
              ellm_handle_make(ELLM_HANDLE_SEQUENCE,
                               (backend<0>().lease.owner % 255u) + 1u, 0, 0);
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].sequence_state = session.model();
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_emit_policy() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].emit_policy = ELLM_EMIT_GREEDY_VERIFY;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::unsupported_capability);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].emit_policy = 99;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].emit_policy = ELLM_EMIT_NONE;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(checked.has_value());
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_cursor_overflow() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        const std::array<std::array<std::uint32_t, 2>, 3> cases = {
            {{{64, 1}}, {{65, 1}}, {{0xffffffffu, 2}}}};
        for (const auto &entry : cases) {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.tokens = {11, 12};
          batch.positions = {0, 1};
          batch.items[0].prior_kv = entry[0];
          batch.items[0].query_count = entry[1];
          batch.items[0].token_range = {0, entry[1]};
          batch.items[0].position_range = {0, entry[1]};
          batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::unsupported_capability);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_duplicate_request_keys() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        BatchFixture batch;
        batch.tokens = {11, 12, 13, 14};
        batch.positions = {0, 1, 2, 3};
        batch.items.push_back(make_item(sequence, {3, 1}, 7, 0, 2, 0, 0));
        batch.items.push_back(make_item(sequence, {3, 1}, 7, 0, 2, 2, 2));
        batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(!checked.has_value());
        if (!checked) {
          CHECK(checked.error().code() == StatusCode::invalid_argument);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_batch_identity() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.model = session.device();
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.mode = ELLM_STATE_MODE_PAGED;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.layout_id = ELLM_LAYOUT_PAGED;
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.header.struct_size =
              static_cast<std::uint32_t>(sizeof(ellm_header));
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_dense_rejects_page_data() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.pages = {0};
          batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.items[0].page_range = {0, 1};
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_oversized_products() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.item_count = 3; // max_batch is 2
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::unsupported_capability);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.token_count = std::numeric_limits<std::uint64_t>::max();
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
        {
          BatchFixture batch = valid_dense_batch(session.model(), sequence);
          batch.desc.position_count = std::numeric_limits<std::uint64_t>::max();
          auto checked = CheckedBatch::from(session, batch.desc);
          CHECK(!checked.has_value());
          if (!checked) {
            CHECK(checked.error().code() == StatusCode::invalid_argument);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_copy_ownership() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        // Overwrite every caller array after the copy; execution state must not
        // observe the mutation.
        batch.items[0].epoch = 999;
        batch.items[0].query_count = 1;
        batch.tokens[0] = -1;
        batch.positions[0] = 100;
        CHECK(checked.value().items()[0].epoch == 7);
        CHECK(checked.value().items()[0].query_count == 2);
        CHECK(checked.value().tokens()[0] == 11);
        CHECK(checked.value().positions()[0] == 5);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// --- Result cases ----------------------------------------------------------

void test_result_none_selection() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        batch.items[0].emit_policy = ELLM_EMIT_NONE;
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }

        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(output.has_value());
        if (!output) {
          return;
        }
        CHECK(output.value().operation_status() == ELLM_STATUS_OK);
        CHECK(output.value().items().size() == 1);
        const ExecutionResult::Item &item = output.value().items()[0];
        CHECK(item.request.slot == 3);
        CHECK(item.request.generation == 1);
        CHECK(item.epoch == 7);
        CHECK(item.processed_count == 2);
        CHECK(item.state_disposition == ELLM_STATE_PRESERVED);
        CHECK(item.selection_mode == ELLM_SELECTION_NONE);
        CHECK(item.logits.empty());
        CHECK(item.token == -1);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A successful NEXT_TOKEN step that returns no selection is a backend defect:
// the caller asked for a token and would otherwise sample from nothing.
void test_result_missing_next_token_output() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        CHECK(batch.items[0].emit_policy == ELLM_EMIT_NEXT_TOKEN);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A step that requested no output must not publish a selection.
void test_result_unexpected_none_emission_output() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 2}, ELLM_HANDLE_INVALID, 2)};
  backend<0>().result_script.logits = {0.5f, 0.25f};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        batch.items[0].emit_policy = ELLM_EMIT_NONE;
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data = result.get();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A NEXT_TOKEN logits row must be exactly one full model vocabulary wide, and
// a sampled token must lie inside that vocabulary.
void test_result_vocab_shape() {
  reset_all();
  backend<0>().device_rows = {
      dense_caps(2, 8, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING)};
  backend<0>().model_rows = {make_row(
      dense_caps(2, 8, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING),
      0, 0, 260)};
  with_session(
      dense_request(2, 8, 64,
                    ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const auto run_logits = [&](std::uint32_t width, bool expect_ok) {
          backend<0>().result_script = ResultScript{};
          backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
          backend<0>().result_script.logits.assign(width, 0.5f);
          backend<0>().result_script.rows = {
              make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, width},
                              ELLM_HANDLE_INVALID, width)};
          auto event = EventHandle::adopt(
              domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          EventHandle owner = std::move(event).value();
          auto completion = session.poll(owner, 0);
          CHECK(completion.has_value());
          if (!completion) {
            return;
          }
          auto adopted = session.adopt_result(owner, completion.value());
          CHECK(adopted.has_value());
          if (!adopted) {
            return;
          }
          ResultHandle result = std::move(adopted).value();
          backend<0>().results[result.get()].rows[0].selected_data =
              result.get();
          auto output = session.read_result(result, checked.value());
          CHECK(output.has_value() == expect_ok);
          if (!expect_ok && !output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
          CHECK(result.close().has_value());
          CHECK(owner.close().has_value());
        };
        run_logits(1, false);
        run_logits(259, false);
        run_logits(260, true);
        run_logits(261, false);

        const auto run_token = [&](std::int32_t token, bool expect_ok) {
          backend<0>().result_script = ResultScript{};
          backend<0>().result_script.selection_mode = ELLM_SELECTION_TOKEN;
          backend<0>().result_script.token = token;
          backend<0>().result_script.rows = {
              make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 1},
                              ELLM_HANDLE_INVALID, 1)};
          auto event = EventHandle::adopt(
              domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          EventHandle owner = std::move(event).value();
          auto completion = session.poll(owner, 0);
          CHECK(completion.has_value());
          if (!completion) {
            return;
          }
          auto adopted = session.adopt_result(owner, completion.value());
          CHECK(adopted.has_value());
          if (!adopted) {
            return;
          }
          ResultHandle result = std::move(adopted).value();
          backend<0>().results[result.get()].rows[0].selected_data =
              result.get();
          auto output = session.read_result(result, checked.value());
          CHECK(output.has_value() == expect_ok);
          if (expect_ok && output) {
            CHECK(output.value().items()[0].token == token);
          }
          if (!expect_ok && !output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
          CHECK(result.close().has_value());
          CHECK(owner.close().has_value());
        };
        run_token(259, true);
        run_token(260, false);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_logits_selection() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64), 0, 0, 2)};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 2}, ELLM_HANDLE_INVALID, 2)};
  backend<0>().result_script.logits = {0.5f, 0.25f};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data = result.get();

        auto output = session.read_result(result, checked.value());
        CHECK(output.has_value());
        if (!output) {
          return;
        }
        const ExecutionResult::Item &item = output.value().items()[0];
        CHECK(item.selection_mode == ELLM_SELECTION_LOGITS);
        CHECK(item.logits.size() == 2);
        CHECK(item.logits[0] == 0.5f);
        CHECK(item.logits[1] == 0.25f);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_token_selection() {
  reset_all();
  backend<0>().device_rows = {
      dense_caps(2, 8, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING)};
  backend<0>().model_rows = {make_row(
      dense_caps(2, 8, 64, ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING))};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_TOKEN;
  backend<0>().result_script.token = 42;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 1}, ELLM_HANDLE_INVALID, 1)};
  with_session(
      dense_request(2, 8, 64,
                    ELLM_FEATURE_DENSE | ELLM_FEATURE_DEVICE_SAMPLING),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data = result.get();

        auto output = session.read_result(result, checked.value());
        CHECK(output.has_value());
        if (!output) {
          return;
        }
        const ExecutionResult::Item &item = output.value().items()[0];
        CHECK(item.selection_mode == ELLM_SELECTION_TOKEN);
        CHECK(item.token == 42);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_token_without_negotiated_sampling() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_TOKEN;
  backend<0>().result_script.token = 42;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 1}, ELLM_HANDLE_INVALID, 1)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data = result.get();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_bad_header() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.corrupt_header = true;
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_excess_rows() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED),
      make_result_row({4, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_row_canary() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  backend<0>().result_script.row_scribble = 1;
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_duplicate_and_wrong_epoch() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch;
        batch.tokens = {11, 12, 13, 14};
        batch.positions = {0, 1, 2, 3};
        batch.items.push_back(make_item(sequence, {3, 1}, 7, 0, 2, 0, 0));
        batch.items.push_back(make_item(sequence, {4, 1}, 7, 0, 2, 2, 2));
        batch.bind(session.model(), ELLM_STATE_MODE_DENSE, ELLM_LAYOUT_DENSE);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }

        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        {
          // Duplicate key.
          backend<0>().results[result.get()].rows = {
              make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED),
              make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
          auto output = session.read_result(result, checked.value());
          CHECK(!output.has_value());
          if (!output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
        }
        {
          // Wrong epoch on the second row.
          backend<0>().results[result.get()].rows = {
              make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED),
              make_result_row({4, 1}, 8, 2, ELLM_STATE_PRESERVED)};
          auto output = session.read_result(result, checked.value());
          CHECK(!output.has_value());
          if (!output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_partial_success() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 1, ELLM_STATE_INVALID)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::device_lost, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        CHECK(completion.completion_state == ELLM_COMPLETION_OK);
        CHECK(completion.operation_status == ELLM_STATUS_DEVICE_LOST);
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(output.has_value());
        if (!output) {
          return;
        }
        CHECK(output.value().operation_status() == ELLM_STATUS_DEVICE_LOST);
        const ExecutionResult::Item &item = output.value().items()[0];
        CHECK(item.processed_count == 1);
        CHECK(item.state_disposition == ELLM_STATE_INVALID);
        CHECK(item.selection_mode == ELLM_SELECTION_NONE);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_invalid_disposition_on_success() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_INVALID)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_invalid_selection_tag() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.selection_mode = 99;
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_foreign_selection_handle() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.logits = {0.5f};
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 1}, ELLM_HANDLE_INVALID, 1)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data =
            ellm_handle_make(ELLM_HANDLE_RESULT,
                             (backend<0>().lease.owner % 255u) + 1u, 0, 0);

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_selection_canary_and_written() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64), 0, 0, 2)};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.logits = {0.5f, 0.25f};
  backend<0>().result_script.selection_scribble = 1;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 2}, ELLM_HANDLE_INVALID, 2)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data = result.get();

        {
          auto output = session.read_result(result, checked.value());
          CHECK(!output.has_value());
          if (!output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
        }
        {
          backend<0>().results[result.get()].selection_scribble = 0;
          backend<0>().results[result.get()].written_override = 0;
          auto output = session.read_result(result, checked.value());
          CHECK(!output.has_value());
          if (!output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_missing_rows_and_processed_count() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        {
          backend<0>().results[result.get()].rows.clear();
          backend<0>().results[result.get()].item_count_override = 0;
          auto output = session.read_result(result, checked.value());
          CHECK(!output.has_value());
          if (!output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
        }
        {
          backend<0>().results[result.get()].item_count_override = kNoOverride;
          backend<0>().results[result.get()].rows = {
              make_result_row({3, 1}, 7, 1, ELLM_STATE_PRESERVED)};
          auto output = session.read_result(result, checked.value());
          CHECK(!output.has_value());
          if (!output) {
            CHECK(output.error().code() == StatusCode::internal_invariant);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// --- Poll and adoption cases -----------------------------------------------

void test_poll_repeated_terminal() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(dense_request(2, 8, 64),
               [&](BackendSession &session,
                   const std::shared_ptr<BackendDomain> &domain, ellm_handle) {
                 const ellm_handle event_handle =
                     make_event({{CompletionState::ok, StatusCode::ok, 0}});
                 auto event = EventHandle::adopt(domain, event_handle);
                 CHECK(event.has_value());
                 if (!event) {
                   return;
                 }
                 EventHandle owner = std::move(event).value();

                 auto first = session.poll(owner, 0);
                 auto second = session.poll(owner, 0);
                 CHECK(first.has_value());
                 CHECK(second.has_value());
                 if (first && second) {
                   CHECK(first.value().completion_state == ELLM_COMPLETION_OK);
                   CHECK(second.value().completion_state == ELLM_COMPLETION_OK);
                   CHECK(first.value().result == second.value().result);
                   CHECK(first.value().result != ELLM_HANDLE_INVALID);
                 }
                 CHECK(backend<0>().read_result_calls == 0);

                 auto adopted = session.adopt_result(owner, first.value());
                 CHECK(adopted.has_value());
                 if (!adopted) {
                   return;
                 }
                 ResultHandle result = std::move(adopted).value();
                 auto again = session.adopt_result(owner, second.value());
                 CHECK(!again.has_value());
                 if (!again) {
                   CHECK(again.error().code() == StatusCode::invalid_argument);
                 }
               });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_poll_pending_then_ok() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        const ellm_handle event_handle =
            make_event({{CompletionState::pending, StatusCode::ok, 1},
                        {CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();

        auto pending = session.poll(owner, 0);
        CHECK(pending.has_value());
        if (pending) {
          CHECK(pending.value().completion_state == ELLM_COMPLETION_PENDING);
          CHECK(pending.value().result == ELLM_HANDLE_INVALID);
          auto premature = session.adopt_result(owner, pending.value());
          CHECK(!premature.has_value());
          if (!premature) {
            CHECK(premature.error().code() == StatusCode::invalid_argument);
          }
        }

        auto terminal = session.poll(owner, 0);
        CHECK(terminal.has_value());
        if (terminal) {
          CHECK(terminal.value().completion_state == ELLM_COMPLETION_OK);
          auto adopted = session.adopt_result(owner, terminal.value());
          CHECK(adopted.has_value());
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_poll_pending_then_error() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        const ellm_handle event_handle =
            make_event({{CompletionState::pending, StatusCode::ok, 1},
                        {CompletionState::error, StatusCode::device_lost, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();

        auto pending = session.poll(owner, 0);
        CHECK(pending.has_value());
        if (pending) {
          CHECK(pending.value().completion_state == ELLM_COMPLETION_PENDING);
        }
        auto terminal = session.poll(owner, 0);
        CHECK(terminal.has_value());
        if (terminal) {
          CHECK(terminal.value().completion_state == ELLM_COMPLETION_ERROR);
          CHECK(terminal.value().operation_status == ELLM_STATUS_DEVICE_LOST);
          auto adopted = session.adopt_result(owner, terminal.value());
          CHECK(!adopted.has_value());
          if (!adopted) {
            CHECK(adopted.error().code() == StatusCode::invalid_argument);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_poll_call_status() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(dense_request(2, 8, 64),
               [&](BackendSession &session,
                   const std::shared_ptr<BackendDomain> &domain, ellm_handle) {
                 const ellm_handle event_handle =
                     make_event({{CompletionState::ok, StatusCode::ok, 0}});
                 auto event = EventHandle::adopt(domain, event_handle);
                 CHECK(event.has_value());
                 if (!event) {
                   return;
                 }
                 EventHandle owner = std::move(event).value();

                 backend<0>().call_status = ELLM_STATUS_TIMEOUT;
                 auto timeout = session.poll(owner, 5);
                 CHECK(timeout.has_value());
                 if (timeout) {
                   CHECK(timeout.value().completion_state ==
                         ELLM_COMPLETION_PENDING);
                 }

                 backend<0>().call_status = ELLM_STATUS_PENDING;
                 auto pending = session.poll(owner, 0);
                 CHECK(pending.has_value());

                 backend<0>().call_status = ELLM_STATUS_DEVICE_LOST;
                 auto failed = session.poll(owner, 0);
                 CHECK(!failed.has_value());
                 if (!failed) {
                   CHECK(failed.error().code() == StatusCode::device_lost);
                 }
               });
  CHECK(backend<0>().table.live_count() == 0);
}

// A pending or timeout call status is authoritative: terminal-looking bytes in
// the completion record grant no proof, cannot be adopted and are replaced by a
// normal pending envelope. The same event still proves terminal on a later OK
// call.
void test_pending_call_grants_no_terminal_proof() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        auto event = EventHandle::adopt(
            domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();

        backend<0>().call_status = ELLM_STATUS_PENDING;
        backend<0>().envelope_spoof =
            TestBackend::EnvelopeSpoof::terminal_on_pending;
        auto spoofed = session.poll(owner, 0);
        CHECK(spoofed.has_value());
        if (spoofed) {
          CHECK(spoofed.value().completion_state == ELLM_COMPLETION_PENDING);
          CHECK(spoofed.value().result == ELLM_HANDLE_INVALID);
          auto adopted = session.adopt_result(owner, spoofed.value());
          CHECK(!adopted.has_value());
          if (!adopted) {
            CHECK(adopted.error().code() == StatusCode::invalid_argument);
          }
        }

        backend<0>().call_status = ELLM_STATUS_TIMEOUT;
        backend<0>().envelope_spoof =
            TestBackend::EnvelopeSpoof::terminal_on_pending;
        auto timed_out = session.poll(owner, 0);
        CHECK(timed_out.has_value());
        if (timed_out) {
          CHECK(timed_out.value().completion_state == ELLM_COMPLETION_PENDING);
          CHECK(timed_out.value().result == ELLM_HANDLE_INVALID);
        }

        backend<0>().call_status = ELLM_STATUS_OK;
        backend<0>().envelope_spoof = TestBackend::EnvelopeSpoof::none;
        auto terminal = session.poll(owner, 0);
        CHECK(terminal.has_value());
        if (terminal) {
          CHECK(terminal.value().completion_state == ELLM_COMPLETION_OK);
          CHECK(terminal.value().result != ELLM_HANDLE_INVALID);
          auto adopted = session.adopt_result(owner, terminal.value());
          CHECK(adopted.has_value());
          if (adopted) {
            ResultHandle result = std::move(adopted).value();
            CHECK(result.close().has_value());
          }
        }
        CHECK(owner.close().has_value());
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A terminal envelope that contradicts itself is rejected before any result is
// adopted: pending with a result, an error with a result, and a completed OK
// with a nonterminal operation status.
void test_contradictory_envelopes_rejected() {
  const TestBackend::EnvelopeSpoof spoofs[] = {
      TestBackend::EnvelopeSpoof::pending_with_result,
      TestBackend::EnvelopeSpoof::error_with_result,
      TestBackend::EnvelopeSpoof::ok_with_positive_status};
  for (const TestBackend::EnvelopeSpoof spoof : spoofs) {
    reset_all();
    backend<0>().device_rows = {dense_caps(2, 8, 64)};
    backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
    with_session(
        dense_request(2, 8, 64),
        [&](BackendSession &session,
            const std::shared_ptr<BackendDomain> &domain, ellm_handle) {
          const ellm_handle event_handle =
              make_event({{CompletionState::ok, StatusCode::ok, 0}});
          auto event = EventHandle::adopt(domain, event_handle);
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          EventHandle owner = std::move(event).value();
          backend<0>().envelope_spoof = spoof;
          auto polled = session.poll(owner, 0);
          CHECK(!polled.has_value());
          if (!polled) {
            CHECK(polled.error().code() == StatusCode::internal_invariant);
          }
          backend<0>().envelope_spoof = TestBackend::EnvelopeSpoof::none;
          // The adversarial OK envelope allocated a real result before it was
          // rejected; release it so the event can close.
          const auto raw = backend<0>().event_result.find(event_handle);
          if (raw != backend<0>().event_result.end() &&
              raw->second != ELLM_HANDLE_INVALID) {
            CHECK(domain->release(raw->second, HandleKind::result).has_value());
          }
          CHECK(owner.close().has_value());
        });
    CHECK(backend<0>().table.live_count() == 0);
  }
}

void test_result_inflated_item_capacity() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  // The backend claims a huge row count and inflates the matching capacity.
  // The caller's locally known buffer (one row) is the only real bound.
  backend<0>().result_script.item_count_override = 1000000ULL;
  backend<0>().result_script.item_capacity_override = 1000000u;
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::internal_invariant);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_huge_selected_count() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 0xffffffffULL},
                      ELLM_HANDLE_INVALID, 0xffffffffu)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::ok, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();
        backend<0>().results[result.get()].rows[0].selected_data = result.get();

        auto output = session.read_result(result, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::resource_exhausted);
        }
        // The ceiling is enforced before any selection dispatch.
        CHECK(backend<0>().read_selection_calls == 0);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_result_error_does_not_emit_selection() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.logits = {0.5f};
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 1, ELLM_STATE_INVALID, {0, 1}, ELLM_HANDLE_INVALID, 1)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        const ellm_handle event_handle =
            make_event({{CompletionState::ok, StatusCode::device_lost, 0}});
        auto event = EventHandle::adopt(domain, event_handle);
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle owner = std::move(event).value();
        ellm_completion completion{};
        if (!poll_terminal(session, owner, completion)) {
          return;
        }
        auto adopted = session.adopt_result(owner, completion);
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle result = std::move(adopted).value();

        auto output = session.read_result(result, checked.value());
        CHECK(output.has_value());
        if (!output) {
          return;
        }
        CHECK(output.value().operation_status() == ELLM_STATUS_DEVICE_LOST);
        const ExecutionResult::Item &item = output.value().items()[0];
        CHECK(item.processed_count == 1);
        CHECK(item.state_disposition == ELLM_STATE_INVALID);
        CHECK(item.selection_mode == ELLM_SELECTION_NONE);
        CHECK(item.logits.empty());
        CHECK(item.token == -1);
        // No selection was read despite the descriptor advertising LOGITS.
        CHECK(backend<0>().read_selection_calls == 0);
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// Transfer state is retained for the event's lifetime. An event beyond the old
// 64-record FIFO bound still cannot be adopted twice.
void test_adoption_records_bounded() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        constexpr std::size_t kEvents = 70; // beyond the old 64-record bound
        std::vector<EventHandle> events;
        std::vector<ResultHandle> results;
        events.reserve(kEvents);
        results.reserve(kEvents);
        for (std::size_t index = 0; index < kEvents; ++index) {
          const ellm_handle event_handle =
              make_event({{CompletionState::ok, StatusCode::ok, 0}});
          auto event = EventHandle::adopt(domain, event_handle);
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          events.push_back(std::move(event).value());
          auto completion = session.poll(events.back(), 0);
          CHECK(completion.has_value());
          if (!completion) {
            return;
          }
          auto adopted =
              session.adopt_result(events.back(), completion.value());
          CHECK(adopted.has_value());
          if (!adopted) {
            return;
          }
          results.push_back(std::move(adopted).value());
        }

        // Neither the oldest nor the newest record was evicted: a second
        // adoption is rejected for both.
        auto reject_duplicate = [&](EventHandle &event) {
          auto repeated = session.poll(event, 0);
          CHECK(repeated.has_value());
          if (repeated) {
            auto duplicate = session.adopt_result(event, repeated.value());
            CHECK(!duplicate.has_value());
            if (!duplicate) {
              CHECK(duplicate.error().code() == StatusCode::invalid_argument);
            }
          }
        };
        reject_duplicate(events.front());
        reject_duplicate(events.back());
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// Transfer state is tied to handle lifetime: the release observers reclaim an
// event's record once both its event and result handles are closed, so
// sequential generation in one long-lived session never accumulates to the
// 1024-record cap.
void test_sequential_reads_release_transfers() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64), 0, 0, 2)};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 2}, ELLM_HANDLE_INVALID, 2)};
  backend<0>().result_script.logits = {0.5f, 0.25f};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        for (int step = 0; step < 1101; ++step) {
          const ellm_handle event_handle =
              make_event({{CompletionState::ok, StatusCode::ok, 0}});
          auto event = EventHandle::adopt(domain, event_handle);
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          {
            EventHandle owner = std::move(event).value();
            auto completion = session.poll(owner, 0);
            CHECK(completion.has_value());
            if (!completion) {
              return;
            }
            auto adopted = session.adopt_result(owner, completion.value());
            CHECK(adopted.has_value());
            if (!adopted) {
              return;
            }
            ResultHandle result = std::move(adopted).value();
            backend<0>().results[result.get()].rows[0].selected_data =
                result.get();
            auto read = session.read_result(result, checked.value());
            CHECK(read.has_value());
            if (!read) {
              return;
            }
            CHECK(result.close().has_value());
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A spent adoption is tied to the live event and result, not to a fixed
// history window. Keeping event 1 and its owner live while completing and
// releasing 64 later results must still reject a second adoption of result 1.
void test_live_result_cannot_be_readopted() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64), 0, 0, 2)};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 2}, ELLM_HANDLE_INVALID, 2)};
  backend<0>().result_script.logits = {0.5f, 0.25f};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }

        auto event = EventHandle::adopt(
            domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
        CHECK(event.has_value());
        if (!event) {
          return;
        }
        EventHandle first_event = std::move(event).value();
        auto completion = session.poll(first_event, 0);
        CHECK(completion.has_value());
        if (!completion) {
          return;
        }
        auto adopted = session.adopt_result(first_event, completion.value());
        CHECK(adopted.has_value());
        if (!adopted) {
          return;
        }
        ResultHandle first = std::move(adopted).value();
        backend<0>().results[first.get()].rows[0].selected_data = first.get();
        auto read = session.read_result(first, checked.value());
        CHECK(read.has_value());
        if (!read) {
          return;
        }
        const ellm_handle first_raw = first.get();
        CHECK(backend<0>().result_release_counts[first_raw] == 0);

        for (int step = 0; step < 64; ++step) {
          auto newer = EventHandle::adopt(
              domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
          CHECK(newer.has_value());
          if (!newer) {
            return;
          }
          {
            EventHandle newer_event = std::move(newer).value();
            auto newer_completion = session.poll(newer_event, 0);
            CHECK(newer_completion.has_value());
            if (!newer_completion) {
              return;
            }
            auto newer_adopted =
                session.adopt_result(newer_event, newer_completion.value());
            CHECK(newer_adopted.has_value());
            if (!newer_adopted) {
              return;
            }
            ResultHandle newer_result = std::move(newer_adopted).value();
            backend<0>().results[newer_result.get()].rows[0].selected_data =
                newer_result.get();
            auto newer_read =
                session.read_result(newer_result, checked.value());
            CHECK(newer_read.has_value());
            if (!newer_read) {
              return;
            }
            CHECK(newer_result.close().has_value());
          }
        }

        // Event 1 and its owner are still live, so the spent adoption survived
        // all 64 later reads.
        CHECK(static_cast<bool>(first));
        CHECK(backend<0>().result_release_counts[first_raw] == 0);
        auto repeated_poll = session.poll(first_event, 0);
        CHECK(repeated_poll.has_value());
        if (repeated_poll) {
          CHECK(repeated_poll.value().result == first_raw);
          auto duplicate =
              session.adopt_result(first_event, repeated_poll.value());
          CHECK(!duplicate.has_value());
          if (!duplicate) {
            CHECK(duplicate.error().code() == StatusCode::invalid_argument);
          }
        }
        CHECK(backend<0>().result_release_counts[first_raw] == 0);
        CHECK(first.close().has_value());
        CHECK(backend<0>().result_release_counts[first_raw] == 1);
        CHECK(first_event.close().has_value());
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A result closed without a read releases both sides of its binding, so
// sequential generation cannot exhaust the 1024-record table.
void test_result_closed_without_read_is_reclaimed() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64), 0, 0, 2)};
  backend<0>().result_script.selection_mode = ELLM_SELECTION_LOGITS;
  backend<0>().result_script.rows = {make_result_row(
      {3, 1}, 7, 2, ELLM_STATE_PRESERVED, {0, 2}, ELLM_HANDLE_INVALID, 2)};
  backend<0>().result_script.logits = {0.5f, 0.25f};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        for (int step = 0; step < 1101; ++step) {
          auto event = EventHandle::adopt(
              domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          {
            EventHandle owner = std::move(event).value();
            auto completion = session.poll(owner, 0);
            CHECK(completion.has_value());
            if (!completion) {
              return;
            }
            auto adopted = session.adopt_result(owner, completion.value());
            CHECK(adopted.has_value());
            if (!adopted) {
              return;
            }
            ResultHandle result = std::move(adopted).value();
            // Closed without reading; the event close then reclaims the record.
            CHECK(result.close().has_value());
          }
        }

        // A final poll must succeed, proving the table was not exhausted.
        auto final_event = EventHandle::adopt(
            domain,
            make_event({{CompletionState::pending, StatusCode::ok, 0}}));
        CHECK(final_event.has_value());
        if (final_event) {
          auto polled = session.poll(final_event.value(), 0);
          CHECK(polled.has_value());
          if (polled) {
            CHECK(polled.value().completion_state == ELLM_COMPLETION_PENDING);
          }
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// A completion borrowed from one event may not be adopted through another,
// even when both events are terminal.
void test_cross_event_completion_rejected() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        auto event_a = EventHandle::adopt(
            domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
        auto event_b = EventHandle::adopt(
            domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
        CHECK(event_a.has_value());
        CHECK(event_b.has_value());
        if (!event_a || !event_b) {
          return;
        }
        EventHandle owner_a = std::move(event_a).value();
        EventHandle owner_b = std::move(event_b).value();

        ellm_completion completion_a{};
        ellm_completion completion_b{};
        CHECK(poll_terminal(session, owner_a, completion_a));
        CHECK(poll_terminal(session, owner_b, completion_b));
        CHECK(completion_a.result != completion_b.result);

        // A's completion names A's result, so it cannot be adopted through B.
        auto swapped = session.adopt_result(owner_b, completion_a);
        CHECK(!swapped.has_value());
        if (!swapped) {
          CHECK(swapped.error().code() == StatusCode::invalid_argument);
        }
        // B's completion likewise cannot be adopted through A.
        auto crossed = session.adopt_result(owner_a, completion_b);
        CHECK(!crossed.has_value());
        if (!crossed) {
          CHECK(crossed.error().code() == StatusCode::invalid_argument);
        }

        // Each event still adopts exactly its own completion.
        auto adopted_a = session.adopt_result(owner_a, completion_a);
        auto adopted_b = session.adopt_result(owner_b, completion_b);
        CHECK(adopted_a.has_value());
        CHECK(adopted_b.has_value());
        if (adopted_a) {
          CHECK(adopted_a.value().get() == completion_a.result);
        }
        if (adopted_b) {
          CHECK(adopted_b.value().get() == completion_b.result);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

// The in-flight transfer table is bounded; a full table fails closed rather
// than evicting a live event's state.
void test_transfer_records_capped() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  backend<0>().result_script.rows = {
      make_result_row({3, 1}, 7, 2, ELLM_STATE_PRESERVED)};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle) {
        constexpr std::size_t kRecords = 1024;
        std::vector<EventHandle> events;
        std::vector<ResultHandle> results;
        events.reserve(kRecords);
        results.reserve(kRecords);
        for (std::size_t index = 0; index < kRecords; ++index) {
          auto event = EventHandle::adopt(
              domain, make_event({{CompletionState::ok, StatusCode::ok, 0}}));
          CHECK(event.has_value());
          if (!event) {
            return;
          }
          events.push_back(std::move(event).value());
          auto completion = session.poll(events.back(), 0);
          CHECK(completion.has_value());
          if (!completion) {
            return;
          }
          auto adopted =
              session.adopt_result(events.back(), completion.value());
          CHECK(adopted.has_value());
          if (!adopted) {
            return;
          }
          // Keep every event and result live: the table holds 1024 records.
          results.push_back(std::move(adopted).value());
        }

        // The 1025th distinct event cannot enter the table. A pending script
        // allocates no result handle, isolating the transfer-table failure.
        const ellm_handle overflow_handle =
            make_event({{CompletionState::pending, StatusCode::ok, 0}});
        auto overflow = EventHandle::adopt(domain, overflow_handle);
        CHECK(overflow.has_value());
        if (!overflow) {
          return;
        }
        EventHandle owner = std::move(overflow).value();
        auto polled = session.poll(owner, 0);
        CHECK(!polled.has_value());
        if (!polled) {
          CHECK(polled.error().code() == StatusCode::resource_exhausted);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

void test_read_result_requires_adoption() {
  reset_all();
  backend<0>().device_rows = {dense_caps(2, 8, 64)};
  backend<0>().model_rows = {make_row(dense_caps(2, 8, 64))};
  with_session(
      dense_request(2, 8, 64),
      [&](BackendSession &session, const std::shared_ptr<BackendDomain> &domain,
          ellm_handle sequence) {
        BatchFixture batch = valid_dense_batch(session.model(), sequence);
        auto checked = CheckedBatch::from(session, batch.desc);
        CHECK(checked.has_value());
        if (!checked) {
          return;
        }
        auto allocated = backend<0>().table.allocate(HandleKind::result);
        CHECK(allocated.has_value());
        if (!allocated) {
          return;
        }
        auto result = ResultHandle::adopt(domain, allocated.value());
        CHECK(result.has_value());
        if (!result) {
          return;
        }
        ResultHandle owner = std::move(result).value();

        auto output = session.read_result(owner, checked.value());
        CHECK(!output.has_value());
        if (!output) {
          CHECK(output.error().code() == StatusCode::invalid_argument);
        }
      });
  CHECK(backend<0>().table.live_count() == 0);
}

} // namespace

int main() {
  test_valid_dense_batch();
  test_batch_null_and_count_discipline();
  test_range_overflow_red_seam();
  test_one_past_end_and_empty_tail();
  test_empty_tail_paged_layout();
  test_sequence_ownership();
  test_emit_policy();
  test_cursor_overflow();
  test_duplicate_request_keys();
  test_batch_identity();
  test_dense_rejects_page_data();
  test_oversized_products();
  test_copy_ownership();

  test_result_none_selection();
  test_result_missing_next_token_output();
  test_result_unexpected_none_emission_output();
  test_result_logits_selection();
  test_result_token_selection();
  test_result_token_without_negotiated_sampling();
  test_result_vocab_shape();
  test_result_bad_header();
  test_result_excess_rows();
  test_result_row_canary();
  test_result_duplicate_and_wrong_epoch();
  test_result_partial_success();
  test_result_invalid_disposition_on_success();
  test_result_invalid_selection_tag();
  test_result_foreign_selection_handle();
  test_result_selection_canary_and_written();
  test_result_missing_rows_and_processed_count();
  test_result_inflated_item_capacity();
  test_result_huge_selected_count();
  test_result_error_does_not_emit_selection();
  test_adoption_records_bounded();
  test_sequential_reads_release_transfers();
  test_live_result_cannot_be_readopted();
  test_result_closed_without_read_is_reclaimed();
  test_cross_event_completion_rejected();
  test_transfer_records_capped();

  test_poll_repeated_terminal();
  test_poll_pending_then_ok();
  test_poll_pending_then_error();
  test_poll_call_status();
  test_pending_call_grants_no_terminal_proof();
  test_contradictory_envelopes_rejected();
  test_read_result_requires_adoption();

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

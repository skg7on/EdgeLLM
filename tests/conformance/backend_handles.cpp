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

// T-M2-02.handles: typed handles belong to one allocating backend. A handle
// from backend A must never be accepted as a plan by backend B, nor as the
// wrong kind by A itself. The core adapter rejects a cross-owner or wrong-kind
// call from the handle bits before dispatch; the backend's live-record table
// rejects zero, forged, stale and wrong-parent handles at its own boundary.
// Release always travels back through the allocating backend, exactly once.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <common/abi_guard.hpp>
#include <common/handle_table.hpp>
#include <edgellm/backend/cpp_adapter.hpp>
#include <edgellm/types.hpp>

namespace {

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

using edgellm::BackendDomain;
using edgellm::Error;
using edgellm::HandleKind;
using edgellm::Result;
using edgellm::StatusCode;
using edgellm::backend::HandleTable;
using edgellm::backend::OwnerIdAllocator;

constexpr std::size_t kSlots = 16;
constexpr std::uint32_t kGenerationLimit = std::uint32_t{1}
                                           << ELLM_HANDLE_GENERATION_BITS;

static_assert(!std::is_copy_constructible_v<edgellm::Device>);
static_assert(!std::is_copy_assignable_v<edgellm::Device>);
static_assert(std::is_nothrow_move_constructible_v<edgellm::Device>);
static_assert(std::is_nothrow_move_assignable_v<edgellm::Device>);
static_assert(std::is_nothrow_destructible_v<edgellm::Device>);
static_assert(!std::is_copy_constructible_v<edgellm::ResultHandle>);
static_assert(!std::is_copy_assignable_v<edgellm::ResultHandle>);

// Per-stage failure injection. A thunk allocates its record, then the injected
// failure forces it to unwind that partial allocation before returning.
enum class FailStage { none, create_sequence, prepare };

struct TestBackend {
  OwnerIdAllocator::Lease lease;
  HandleTable table;
  std::uint32_t dispatches = 0;
  std::uint32_t release_calls = 0;
  std::array<std::uint32_t, 9> live{};
  FailStage fail = FailStage::none;

  explicit TestBackend(OwnerIdAllocator::Lease value)
      : lease(value), table(value.owner, value.generation_base, kSlots) {}

  [[nodiscard]] Result<ellm_handle>
  allocate(HandleKind kind, ellm_handle parent = ELLM_HANDLE_INVALID) {
    auto allocated = table.allocate(kind, parent);
    if (allocated) {
      ++live[static_cast<std::size_t>(kind)];
    }
    return allocated;
  }

  [[nodiscard]] Result<void> release_handle(ellm_handle handle) {
    const auto kind = static_cast<std::size_t>(ellm_handle_kind(handle));
    auto released = table.release(handle);
    if (released && kind < live.size()) {
      --live[kind];
    }
    return released;
  }

  [[nodiscard]] std::uint32_t live_kind(HandleKind kind) const {
    return live[static_cast<std::size_t>(kind)];
  }

  [[nodiscard]] bool injected(FailStage stage) noexcept {
    if (fail != stage) {
      return false;
    }
    fail = FailStage::none;
    return true;
  }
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

template <typename Desc> Desc make_desc() {
  Desc desc{};
  desc.header.abi_version = ELLM_ABI_VERSION;
  desc.header.struct_size = static_cast<std::uint32_t>(sizeof(Desc));
  return desc;
}

template <typename Desc, typename Body>
ellm_status guarded(TestBackend &table, const Desc *desc,
                    Body &&body) noexcept {
  return edgellm::guard_thunk([&]() -> ellm_status {
    ++table.dispatches;
    if (desc == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (ellm_check_header(&desc->header, static_cast<std::uint32_t>(
                                             sizeof(Desc))) != ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    return std::invoke(std::forward<Body>(body), table);
  });
}

template <std::size_t I>
ellm_status open_device_thunk(const ellm_open_device_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->device_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto handle = table.allocate(HandleKind::device);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->device_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status load_model_thunk(const ellm_load_model_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->model_out == nullptr || desc->source == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = table.allocate(HandleKind::model, desc->device);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->model_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status
create_sequence_thunk(const ellm_create_sequence_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (auto valid = table.table.validate(desc->model, HandleKind::model);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = table.allocate(HandleKind::sequence, desc->model);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    if (table.injected(FailStage::create_sequence) ||
        desc->sequence_out == nullptr) {
      (void)table.release_handle(handle.value());
      return ELLM_STATUS_IO_ERROR;
    }
    *desc->sequence_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status reserve_thunk(const ellm_reserve_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->reservation_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->model, HandleKind::model);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = table.allocate(HandleKind::reservation, desc->model);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->reservation_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status estimate_thunk(const ellm_estimate_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->estimate_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->model, HandleKind::model);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    desc->estimate_out->header.abi_version = ELLM_ABI_VERSION;
    desc->estimate_out->header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status prepare_thunk(const ellm_prepare_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->plan_out == nullptr || desc->batch == nullptr ||
        desc->batch->items == nullptr || desc->batch->item_count == 0) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (ellm_check_header(&desc->batch->header, static_cast<std::uint32_t>(
                                                    sizeof(ellm_batch_desc))) !=
        ELLM_STATUS_OK) {
      return ELLM_STATUS_ABI_MISMATCH;
    }
    if (auto valid = table.table.validate(desc->model, HandleKind::model);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    if (auto valid =
            table.table.validate(desc->reservation, HandleKind::reservation);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    const ellm_handle sequence = desc->batch->items[0].sequence_state;
    if (auto valid =
            table.table.validate(sequence, HandleKind::sequence, desc->model);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = table.allocate(HandleKind::plan, sequence);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    if (table.injected(FailStage::prepare)) {
      (void)table.release_handle(handle.value());
      return ELLM_STATUS_IO_ERROR;
    }
    *desc->plan_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status submit_thunk(const ellm_submit_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->event_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->plan, HandleKind::plan);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = table.allocate(HandleKind::event, desc->plan);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    *desc->event_out = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status poll_thunk(const ellm_poll_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->completion_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->event, HandleKind::event);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    auto handle = table.allocate(HandleKind::result, desc->event);
    if (!handle) {
      return edgellm::to_abi_status(handle.error().code());
    }
    desc->completion_out->header.abi_version = ELLM_ABI_VERSION;
    desc->completion_out->header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_completion));
    desc->completion_out->completion_state = ELLM_COMPLETION_OK;
    desc->completion_out->operation_status = ELLM_STATUS_OK;
    desc->completion_out->result = handle.value();
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status read_result_thunk(const ellm_read_result_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->items_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->result, HandleKind::result);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    desc->items_out->item_count = 0;
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status
read_selection_thunk(const ellm_read_selection_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->written_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->result, HandleKind::result);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    *desc->written_out = 0;
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status release_thunk(const ellm_release_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->kind != ellm_handle_kind(desc->handle)) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    auto released = table.release_handle(desc->handle);
    if (!released) {
      return edgellm::to_abi_status(released.error().code());
    }
    ++table.release_calls;
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status telemetry_thunk(const ellm_telemetry_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->telemetry_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    desc->telemetry_out->header.abi_version = ELLM_ABI_VERSION;
    desc->telemetry_out->header.struct_size =
        static_cast<std::uint32_t>(sizeof(ellm_telemetry));
    desc->telemetry_out->live_devices = table.live_kind(HandleKind::device);
    desc->telemetry_out->live_models = table.live_kind(HandleKind::model);
    desc->telemetry_out->live_sequences = table.live_kind(HandleKind::sequence);
    desc->telemetry_out->live_reservations =
        table.live_kind(HandleKind::reservation);
    desc->telemetry_out->live_plans = table.live_kind(HandleKind::plan);
    desc->telemetry_out->live_events = table.live_kind(HandleKind::event);
    desc->telemetry_out->live_results = table.live_kind(HandleKind::result);
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status drain_thunk(const ellm_drain_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (auto valid = table.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status probe_thunk(const ellm_probe_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->device, HandleKind::device);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    *desc->count_out = 0;
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I>
ellm_status model_caps_thunk(const ellm_model_caps_desc *desc) noexcept {
  return guarded(backend<I>(), desc, [desc](TestBackend &table) -> ellm_status {
    if (desc->count_out == nullptr) {
      return ELLM_STATUS_INVALID_ARGUMENT;
    }
    if (auto valid = table.table.validate(desc->model, HandleKind::model);
        !valid) {
      return edgellm::to_abi_status(valid.error().code());
    }
    *desc->count_out = 0;
    return ELLM_STATUS_OK;
  });
}

template <std::size_t I> ellm_backend_api api_for() {
  ellm_backend_api api{};
  api.header.abi_version = ELLM_ABI_VERSION;
  api.header.struct_size = static_cast<std::uint32_t>(sizeof(ellm_backend_api));
  api.provided_features = 0;
  api.open_device = &open_device_thunk<I>;
  api.probe = &probe_thunk<I>;
  api.load_model = &load_model_thunk<I>;
  api.model_caps = &model_caps_thunk<I>;
  api.create_sequence = &create_sequence_thunk<I>;
  api.reserve = &reserve_thunk<I>;
  api.estimate = &estimate_thunk<I>;
  api.prepare = &prepare_thunk<I>;
  api.submit = &submit_thunk<I>;
  api.poll = &poll_thunk<I>;
  api.read_result = &read_result_thunk<I>;
  api.read_selection = &read_selection_thunk<I>;
  api.release = &release_thunk<I>;
  api.telemetry = &telemetry_thunk<I>;
  api.drain = &drain_thunk<I>;
  return api;
}

template <std::size_t I> const ellm_backend_api &api_ref() {
  static const ellm_backend_api api = api_for<I>();
  return api;
}

template <std::size_t I> std::shared_ptr<BackendDomain> domain() {
  auto created = BackendDomain::create(api_ref<I>(), backend<I>().lease.owner);
  CHECK(created.has_value());
  if (!created) {
    return nullptr;
  }
  return created.value();
}

template <typename Owned>
Owned adopt(std::shared_ptr<BackendDomain> dom, ellm_handle handle) {
  auto adopted = Owned::adopt(std::move(dom), handle);
  CHECK(adopted.has_value());
  if (!adopted) {
    return Owned{};
  }
  return std::move(adopted.value());
}

template <std::size_t I> ellm_handle make_device() {
  ellm_handle out = ELLM_HANDLE_INVALID;
  auto desc = make_desc<ellm_open_device_desc>();
  desc.device_out = &out;
  CHECK(api_ref<I>().open_device(&desc) == ELLM_STATUS_OK);
  return out;
}

template <std::size_t I> ellm_handle make_model(ellm_handle device) {
  ellm_handle out = ELLM_HANDLE_INVALID;
  ellm_model_source source = make_desc<ellm_model_source>();
  auto desc = make_desc<ellm_load_model_desc>();
  desc.device = device;
  desc.source = &source;
  desc.model_out = &out;
  CHECK(api_ref<I>().load_model(&desc) == ELLM_STATUS_OK);
  return out;
}

template <std::size_t I> ellm_handle make_sequence(ellm_handle model) {
  ellm_handle out = ELLM_HANDLE_INVALID;
  auto desc = make_desc<ellm_create_sequence_desc>();
  desc.model = model;
  desc.sequence_out = &out;
  CHECK(api_ref<I>().create_sequence(&desc) == ELLM_STATUS_OK);
  return out;
}

template <std::size_t I> ellm_handle make_reservation(ellm_handle model) {
  ellm_handle out = ELLM_HANDLE_INVALID;
  auto desc = make_desc<ellm_reserve_desc>();
  desc.model = model;
  desc.reservation_out = &out;
  CHECK(api_ref<I>().reserve(&desc) == ELLM_STATUS_OK);
  return out;
}

template <std::size_t I>
ellm_handle make_plan(ellm_handle model, ellm_handle reservation,
                      ellm_handle sequence) {
  ellm_handle out = ELLM_HANDLE_INVALID;
  ellm_batch_item item{};
  item.sequence_state = sequence;
  item.query_count = 1;
  auto batch = make_desc<ellm_batch_desc>();
  batch.model = model;
  batch.items = &item;
  batch.item_count = 1;
  auto desc = make_desc<ellm_prepare_desc>();
  desc.model = model;
  desc.reservation = reservation;
  desc.batch = &batch;
  desc.epoch = 1;
  desc.plan_out = &out;
  CHECK(api_ref<I>().prepare(&desc) == ELLM_STATUS_OK);
  return out;
}

template <std::size_t I> ellm_handle make_event(ellm_handle plan) {
  ellm_handle out = ELLM_HANDLE_INVALID;
  auto desc = make_desc<ellm_submit_desc>();
  desc.plan = plan;
  desc.event_out = &out;
  CHECK(api_ref<I>().submit(&desc) == ELLM_STATUS_OK);
  return out;
}

template <std::size_t I> ellm_handle make_result(ellm_handle event) {
  ellm_completion completion{};
  auto desc = make_desc<ellm_poll_desc>();
  desc.event = event;
  desc.completion_out = &completion;
  CHECK(api_ref<I>().poll(&desc) == ELLM_STATUS_OK);
  return completion.result;
}

ellm_status submit_call(const ellm_backend_api &api, ellm_handle plan,
                        ellm_handle *event_out) {
  auto desc = make_desc<ellm_submit_desc>();
  desc.plan = plan;
  desc.event_out = event_out;
  return api.submit(&desc);
}

std::uint32_t throwing_release_calls = 0;

ellm_status release_throws_runtime(const ellm_release_desc *) {
  ++throwing_release_calls;
  throw std::runtime_error("release boom");
}

ellm_status release_throws_bad_alloc(const ellm_release_desc *) {
  ++throwing_release_calls;
  throw std::bad_alloc();
}

// A C++ backend release thunk may throw. BackendDomain::release is noexcept,
// so the exception must be normalized to a typed error instead of terminating.
void test_release_exception_is_guarded() {
  TestBackend &a = backend<0>();
  const ellm_handle handle =
      ellm_handle_make(ELLM_HANDLE_DEVICE, a.lease.owner, 1, 0);
  CHECK(handle != ELLM_HANDLE_INVALID);

  ellm_backend_api api = api_ref<0>();
  api.release = &release_throws_runtime;
  auto created = BackendDomain::create(api, a.lease.owner);
  CHECK(created.has_value());
  if (!created.has_value()) {
    return;
  }
  const std::uint32_t before = throwing_release_calls;
  const auto runtime = created.value()->release(handle, HandleKind::device);
  CHECK(!runtime.has_value());
  if (!runtime.has_value()) {
    CHECK(runtime.error().code() == StatusCode::internal_invariant);
  }
  CHECK(throwing_release_calls == before + 1);

  api.release = &release_throws_bad_alloc;
  auto bad_created = BackendDomain::create(api, a.lease.owner);
  CHECK(bad_created.has_value());
  if (!bad_created.has_value()) {
    return;
  }
  const auto exhausted =
      bad_created.value()->release(handle, HandleKind::device);
  CHECK(!exhausted.has_value());
  if (!exhausted.has_value()) {
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(throwing_release_calls == before + 2);
}

void test_domain_owner_range() {
  auto zero_owner = BackendDomain::create(api_ref<0>(), 0);
  CHECK(!zero_owner.has_value());
  if (!zero_owner.has_value()) {
    CHECK(zero_owner.error().code() == StatusCode::invalid_argument);
  }

  auto high_owner = BackendDomain::create(api_ref<0>(), 256);
  CHECK(!high_owner.has_value());
  if (!high_owner.has_value()) {
    CHECK(high_owner.error().code() == StatusCode::invalid_argument);
  }
}

// A released owner is reused only above its recorded high water, and an owner
// whose next base would not fit the generation field is retired.
void test_owner_id_reuse_and_retirement() {
  auto &allocator = OwnerIdAllocator::process();
  auto first = allocator.acquire();
  CHECK(first.has_value());
  if (!first.has_value()) {
    return;
  }
  const std::uint32_t owner = first.value().owner;
  const std::uint32_t base = first.value().generation_base;

  allocator.release(owner, base + 3);
  auto second = allocator.acquire();
  CHECK(second.has_value());
  if (second.has_value()) {
    CHECK(second.value().owner == owner);
    CHECK(second.value().generation_base == base + 4);
  }

  allocator.release(owner, kGenerationLimit - 1u);
  auto third = allocator.acquire();
  CHECK(third.has_value());
  if (third.has_value()) {
    CHECK(third.value().owner != owner);
    allocator.release(third.value().owner, third.value().generation_base);
  }
}

// A slot whose next generation would enter the retired range is never reused;
// the table fails closed with resource_exhausted.
void test_generation_wrap_and_exhaustion() {
  const std::uint32_t base = kGenerationLimit - 1u;
  HandleTable wrapping(200, base, 1);
  auto first = wrapping.allocate(HandleKind::plan);
  CHECK(first.has_value());
  if (first.has_value()) {
    CHECK(ellm_handle_generation(first.value()) == base);
    CHECK(wrapping.generation_high_water() == base);
    CHECK(wrapping.release(first.value()).has_value());
    CHECK(wrapping.generation_high_water() == base);
  }
  auto exhausted = wrapping.allocate(HandleKind::plan);
  CHECK(!exhausted.has_value());
  if (!exhausted.has_value()) {
    CHECK(exhausted.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(wrapping.live_count() == 0);

  HandleTable bounded(201, 1, 2);
  auto one = bounded.allocate(HandleKind::sequence);
  auto two = bounded.allocate(HandleKind::sequence);
  auto three = bounded.allocate(HandleKind::sequence);
  CHECK(one.has_value());
  CHECK(two.has_value());
  CHECK(!three.has_value());
  if (!three.has_value()) {
    CHECK(three.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(bounded.live_count() == 2);
}

void test_cross_scope_forwarding_rejected() {
  TestBackend &a = backend<0>();
  TestBackend &b = backend<1>();
  auto dom_a = domain<0>();
  auto dom_b = domain<1>();
  CHECK(dom_a != nullptr);
  CHECK(dom_b != nullptr);
  if (!dom_a || !dom_b) {
    return;
  }

  const ellm_handle device = make_device<0>();
  const ellm_handle model = make_model<0>(device);
  const ellm_handle sequence = make_sequence<0>(model);
  const ellm_handle reservation = make_reservation<0>(model);
  const ellm_handle plan = make_plan<0>(model, reservation, sequence);
  CHECK(plan != ELLM_HANDLE_INVALID);

  ellm_handle sink = ELLM_HANDLE_INVALID;

  // A's sequence presented as B's plan: wrong owner and wrong kind.
  {
    const std::uint32_t before = b.dispatches;
    const auto rejected =
        edgellm::forward(*dom_b, HandleKind::plan, sequence, [&] {
          return submit_call(api_ref<1>(), sequence, &sink);
        });
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
    CHECK(b.dispatches == before);
    CHECK(sink == ELLM_HANDLE_INVALID);
  }

  // A's sequence presented as A's plan: wrong kind on the right owner.
  {
    const std::uint32_t before = a.dispatches;
    const auto rejected =
        edgellm::forward(*dom_a, HandleKind::plan, sequence, [&] {
          return submit_call(api_ref<0>(), sequence, &sink);
        });
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
    CHECK(a.dispatches == before);
    CHECK(sink == ELLM_HANDLE_INVALID);
  }

  // A's valid plan presented to B: right kind, wrong owner.
  {
    const std::uint32_t before = b.dispatches;
    const auto rejected = edgellm::forward(*dom_b, HandleKind::plan, plan, [&] {
      return submit_call(api_ref<1>(), plan, &sink);
    });
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
    CHECK(b.dispatches == before);
    CHECK(sink == ELLM_HANDLE_INVALID);
  }

  // Positive control: the same plan on its own backend does dispatch.
  ellm_handle event = ELLM_HANDLE_INVALID;
  {
    const std::uint32_t before = a.dispatches;
    const auto accepted = edgellm::forward(*dom_a, HandleKind::plan, plan, [&] {
      return submit_call(api_ref<0>(), plan, &event);
    });
    CHECK(accepted.has_value());
    CHECK(a.dispatches == before + 1);
    CHECK(event != ELLM_HANDLE_INVALID);
  }
  CHECK(a.release_handle(event).has_value());

  CHECK(a.release_handle(plan).has_value());
  CHECK(a.release_handle(reservation).has_value());
  CHECK(a.release_handle(sequence).has_value());
  CHECK(a.release_handle(model).has_value());
  CHECK(a.release_handle(device).has_value());
}

// A sequence belongs to the model that created it. A sibling model on the same
// backend cannot use it, even though owner, kind and generation all match.
void test_sibling_models() {
  TestBackend &a = backend<0>();
  const ellm_handle device = make_device<0>();
  const ellm_handle model_one = make_model<0>(device);
  const ellm_handle model_two = make_model<0>(device);
  const ellm_handle sequence = make_sequence<0>(model_one);
  const ellm_handle reservation_one = make_reservation<0>(model_one);
  const ellm_handle reservation_two = make_reservation<0>(model_two);

  auto prepare_with = [&](ellm_handle model, ellm_handle reservation,
                          ellm_handle seq) -> ellm_status {
    ellm_handle out = ELLM_HANDLE_INVALID;
    ellm_batch_item item{};
    item.sequence_state = seq;
    item.query_count = 1;
    auto batch = make_desc<ellm_batch_desc>();
    batch.model = model;
    batch.items = &item;
    batch.item_count = 1;
    auto desc = make_desc<ellm_prepare_desc>();
    desc.model = model;
    desc.reservation = reservation;
    desc.batch = &batch;
    desc.epoch = 1;
    desc.plan_out = &out;
    const ellm_status status = api_ref<0>().prepare(&desc);
    if (status == ELLM_STATUS_OK) {
      CHECK(out != ELLM_HANDLE_INVALID);
      CHECK(a.release_handle(out).has_value());
    } else {
      CHECK(out == ELLM_HANDLE_INVALID);
    }
    return status;
  };

  CHECK(prepare_with(model_two, reservation_two, sequence) ==
        ELLM_STATUS_INVALID_ARGUMENT);
  CHECK(prepare_with(model_one, reservation_one, sequence) == ELLM_STATUS_OK);

  CHECK(a.release_handle(reservation_two).has_value());
  CHECK(a.release_handle(reservation_one).has_value());
  CHECK(a.release_handle(sequence).has_value());
  CHECK(a.release_handle(model_two).has_value());
  CHECK(a.release_handle(model_one).has_value());
  CHECK(a.release_handle(device).has_value());
}

void test_table_rejects_raw_handles() {
  TestBackend &a = backend<0>();
  const ellm_handle device = make_device<0>();
  const ellm_handle model = make_model<0>(device);
  const ellm_handle sequence = make_sequence<0>(model);
  const ellm_handle reservation = make_reservation<0>(model);
  const ellm_handle plan = make_plan<0>(model, reservation, sequence);

  const std::uint32_t owner = a.lease.owner;
  const std::uint32_t generation = ellm_handle_generation(plan);
  const std::uint32_t index = ellm_handle_index(plan);

  auto zero = a.table.validate(ELLM_HANDLE_INVALID, HandleKind::plan);
  CHECK(!zero.has_value());
  if (!zero.has_value()) {
    CHECK(zero.error().code() == StatusCode::invalid_argument);
  }

  const ellm_handle forged = ellm_handle_make(
      ELLM_HANDLE_PLAN, owner, generation, static_cast<std::uint32_t>(kSlots));
  auto forged_result = a.table.validate(forged, HandleKind::plan);
  CHECK(!forged_result.has_value());
  if (!forged_result.has_value()) {
    CHECK(forged_result.error().code() == StatusCode::invalid_argument);
  }

  const ellm_handle wrong_kind = sequence;
  CHECK(!a.table.validate(wrong_kind, HandleKind::plan).has_value());

  const ellm_handle wrong_owner =
      ellm_handle_make(ELLM_HANDLE_PLAN, owner + 1u, generation, index);
  CHECK(!a.table.validate(wrong_owner, HandleKind::plan).has_value());

  const ellm_handle stale =
      ellm_handle_make(ELLM_HANDLE_PLAN, owner, generation + 1u, index);
  CHECK(!a.table.validate(stale, HandleKind::plan).has_value());

  // Forged kind bits must not alias the live plan through raw release.
  const ellm_handle kind_forged =
      ellm_handle_make(ELLM_HANDLE_EVENT, owner, generation, index);
  auto confused = a.table.release(kind_forged);
  CHECK(!confused.has_value());
  if (!confused.has_value()) {
    CHECK(confused.error().code() == StatusCode::invalid_argument);
  }

  CHECK(a.table.validate(plan, HandleKind::plan).has_value());
  CHECK(a.table.validate(plan, HandleKind::plan, sequence).has_value());
  CHECK(!a.table.validate(plan, HandleKind::plan, ELLM_HANDLE_INVALID)
             .has_value());

  // A raw double release is invalid_argument the second time.
  CHECK(a.release_handle(plan).has_value());
  auto again = a.table.release(plan);
  CHECK(!again.has_value());
  if (!again.has_value()) {
    CHECK(again.error().code() == StatusCode::invalid_argument);
  }

  CHECK(a.release_handle(reservation).has_value());
  CHECK(a.release_handle(sequence).has_value());
  CHECK(a.release_handle(model).has_value());
  CHECK(a.release_handle(device).has_value());
}

void test_adopt_cleanup_and_close() {
  TestBackend &a = backend<0>();
  auto dom = domain<0>();
  CHECK(dom != nullptr);
  if (!dom) {
    return;
  }

  const ellm_handle device = make_device<0>();
  const ellm_handle model = make_model<0>(device);
  const ellm_handle sequence = make_sequence<0>(model);
  const std::uint32_t sequence_live = a.live_kind(HandleKind::sequence);

  // Wrong kind on the same owner: adopt cleans up the allocating side once.
  const std::uint32_t release_before = a.release_calls;
  auto wrong = edgellm::Device::adopt(dom, sequence);
  CHECK(!wrong.has_value());
  if (!wrong.has_value()) {
    CHECK(wrong.error().code() == StatusCode::invalid_argument);
  }
  CHECK(a.release_calls == release_before + 1);
  CHECK(a.live_kind(HandleKind::sequence) + 1 == sequence_live);
  CHECK(!a.table.validate(sequence, HandleKind::sequence).has_value());

  // A foreign-owner handle is rejected without any release through this domain.
  const std::uint32_t foreign_release_before = backend<1>().release_calls;
  const ellm_handle foreign_handle = make_device<1>();
  auto foreign = edgellm::Device::adopt(dom, foreign_handle);
  CHECK(!foreign.has_value());
  if (!foreign.has_value()) {
    CHECK(foreign.error().code() == StatusCode::invalid_argument);
  }
  CHECK(backend<1>().release_calls == foreign_release_before);
  CHECK(backend<1>()
            .table.validate(foreign_handle, HandleKind::device)
            .has_value());
  CHECK(backend<1>().release_handle(foreign_handle).has_value());

  // Zero is invalid and releases nothing.
  const std::uint32_t zero_release_before = a.release_calls;
  auto zero = edgellm::Device::adopt(dom, ELLM_HANDLE_INVALID);
  CHECK(!zero.has_value());
  CHECK(a.release_calls == zero_release_before);

  const ellm_handle owned_handle = make_device<0>();
  auto owned = edgellm::Device::adopt(dom, owned_handle);
  CHECK(owned.has_value());
  if (owned.has_value()) {
    CHECK(owned.value().get() == owned_handle);
    CHECK(static_cast<bool>(owned.value()));
    CHECK(owned.value().close().has_value());
    CHECK(!static_cast<bool>(owned.value()));
    CHECK(owned.value().close().has_value());
  }

  // A release behind the adapter leaves a stale owner that cannot release.
  const ellm_handle raw_released = make_device<0>();
  auto stale_owner = edgellm::Device::adopt(dom, raw_released);
  CHECK(stale_owner.has_value());
  CHECK(a.release_handle(raw_released).has_value());
  if (stale_owner.has_value()) {
    auto stale = stale_owner.value().close();
    CHECK(!stale.has_value());
    if (!stale.has_value()) {
      CHECK(stale.error().code() == StatusCode::invalid_argument);
    }
    CHECK(!static_cast<bool>(stale_owner.value()));
    CHECK(stale_owner.value().close().has_value());
  }

  CHECK(a.release_handle(model).has_value());
  CHECK(a.release_handle(device).has_value());
}

void test_move_semantics() {
  TestBackend &a = backend<0>();
  auto dom = domain<0>();
  CHECK(dom != nullptr);
  if (!dom) {
    return;
  }
  const ellm_handle first = make_device<0>();
  const ellm_handle second = make_device<0>();
  auto first_result = edgellm::Device::adopt(dom, first);
  auto second_result = edgellm::Device::adopt(dom, second);
  CHECK(first_result.has_value());
  CHECK(second_result.has_value());
  if (!first_result || !second_result) {
    return;
  }

  // Move construction empties the source.
  edgellm::Device target = std::move(first_result.value());
  CHECK(target.get() == first);
  CHECK(!first_result.value());
  CHECK(first_result.value().get() == ELLM_HANDLE_INVALID);
  CHECK(first_result.value().close().has_value());

  edgellm::Device source = std::move(second_result.value());
  CHECK(source.get() == second);

  // Move assignment releases the previous ownership exactly once.
  const std::uint32_t release_before = a.release_calls;
  target = std::move(source);
  CHECK(a.release_calls == release_before + 1);
  CHECK(target.get() == second);
  CHECK(!source);
  CHECK(!a.table.validate(first, HandleKind::device).has_value());
  CHECK(a.table.validate(second, HandleKind::device).has_value());

  CHECK(target.close().has_value());
}

void test_reverse_destruction() {
  auto dom = domain<0>();
  TestBackend &a = backend<0>();
  CHECK(dom != nullptr);
  if (!dom) {
    return;
  }
  const ellm_handle device = make_device<0>();
  const ellm_handle model = make_model<0>(device);
  const ellm_handle sequence = make_sequence<0>(model);
  const ellm_handle reservation = make_reservation<0>(model);
  const ellm_handle plan = make_plan<0>(model, reservation, sequence);
  const ellm_handle event = make_event<0>(plan);
  const ellm_handle result = make_result<0>(event);

  const std::uint32_t release_before = a.release_calls;
  const std::uint32_t live_before =
      static_cast<std::uint32_t>(a.table.live_count());
  {
    auto dev = adopt<edgellm::Device>(dom, device);
    auto mdl = adopt<edgellm::Model>(dom, model);
    auto seq = adopt<edgellm::SequenceHandle>(dom, sequence);
    auto res = adopt<edgellm::Reservation>(dom, reservation);
    auto pln = adopt<edgellm::Plan>(dom, plan);
    auto evt = adopt<edgellm::EventHandle>(dom, event);
    auto rsl = adopt<edgellm::ResultHandle>(dom, result);
    CHECK(dev && mdl && seq && res && pln && evt && rsl);
  }
  CHECK(a.release_calls == release_before + 7);
  CHECK(static_cast<std::uint32_t>(a.table.live_count()) + 7u == live_before);
}

void test_pending_event_pins_plan() {
  auto dom = domain<0>();
  TestBackend &a = backend<0>();
  CHECK(dom != nullptr);
  if (!dom) {
    return;
  }
  const ellm_handle device = make_device<0>();
  const ellm_handle model = make_model<0>(device);
  const ellm_handle sequence = make_sequence<0>(model);
  const ellm_handle reservation = make_reservation<0>(model);
  const ellm_handle plan_handle = make_plan<0>(model, reservation, sequence);
  const ellm_handle event_handle = make_event<0>(plan_handle);

  const std::uint32_t live_before =
      static_cast<std::uint32_t>(a.table.live_count());
  {
    auto plan = adopt<edgellm::Plan>(dom, plan_handle);
    auto event = adopt<edgellm::EventHandle>(dom, event_handle);
    CHECK(plan && event);

    // Early plan destruction is refused while the event pins it.
    auto refused = plan.close();
    CHECK(!refused.has_value());
    if (!refused.has_value()) {
      CHECK(refused.error().code() == StatusCode::resource_exhausted);
    }
    CHECK(static_cast<bool>(plan));

    // The client Plan owner disappears; the record stays for drain.
    {
      edgellm::Plan scoped = std::move(plan);
    }
    CHECK(!plan);
    CHECK(a.table.validate(plan_handle, HandleKind::plan).has_value());
    CHECK(static_cast<std::uint32_t>(a.table.live_count()) == live_before);

    CHECK(event.close().has_value());
    CHECK(a.release_handle(plan_handle).has_value());
  }
  CHECK(static_cast<std::uint32_t>(a.table.live_count()) + 2u == live_before);

  CHECK(a.release_handle(reservation).has_value());
  CHECK(a.release_handle(sequence).has_value());
  CHECK(a.release_handle(model).has_value());
  CHECK(a.release_handle(device).has_value());
}

void test_partial_construction_cleanup() {
  TestBackend &a = backend<0>();
  const ellm_handle device = make_device<0>();
  const ellm_handle model = make_model<0>(device);
  const std::uint32_t live_after_model =
      static_cast<std::uint32_t>(a.table.live_count());
  const std::uint32_t sequence_live = a.live_kind(HandleKind::sequence);

  // Injected failure after allocation: the backend unwinds its own record.
  a.fail = FailStage::create_sequence;
  ellm_handle out = ELLM_HANDLE_INVALID;
  auto create = make_desc<ellm_create_sequence_desc>();
  create.model = model;
  create.sequence_out = &out;
  CHECK(api_ref<0>().create_sequence(&create) == ELLM_STATUS_IO_ERROR);
  CHECK(out == ELLM_HANDLE_INVALID);
  CHECK(a.live_kind(HandleKind::sequence) == sequence_live);
  CHECK(static_cast<std::uint32_t>(a.table.live_count()) == live_after_model);

  // A missing output pointer also releases the just-allocated record.
  auto missing_out = make_desc<ellm_create_sequence_desc>();
  missing_out.model = model;
  missing_out.sequence_out = nullptr;
  CHECK(api_ref<0>().create_sequence(&missing_out) == ELLM_STATUS_IO_ERROR);
  CHECK(a.live_kind(HandleKind::sequence) == sequence_live);
  CHECK(static_cast<std::uint32_t>(a.table.live_count()) == live_after_model);

  const ellm_handle sequence = make_sequence<0>(model);
  const ellm_handle reservation = make_reservation<0>(model);
  const std::uint32_t plan_live = a.live_kind(HandleKind::plan);

  a.fail = FailStage::prepare;
  ellm_handle plan_out = ELLM_HANDLE_INVALID;
  ellm_batch_item item{};
  item.sequence_state = sequence;
  item.query_count = 1;
  auto batch = make_desc<ellm_batch_desc>();
  batch.model = model;
  batch.items = &item;
  batch.item_count = 1;
  auto prepare = make_desc<ellm_prepare_desc>();
  prepare.model = model;
  prepare.reservation = reservation;
  prepare.batch = &batch;
  prepare.epoch = 1;
  prepare.plan_out = &plan_out;
  CHECK(api_ref<0>().prepare(&prepare) == ELLM_STATUS_IO_ERROR);
  CHECK(plan_out == ELLM_HANDLE_INVALID);
  CHECK(a.live_kind(HandleKind::plan) == plan_live);

  CHECK(a.release_handle(reservation).has_value());
  CHECK(a.release_handle(sequence).has_value());
  CHECK(a.release_handle(model).has_value());
  CHECK(a.release_handle(device).has_value());
}

void check_backend_empty(TestBackend &b) {
  CHECK(b.table.live_count() == 0);
  for (std::size_t index = 1; index < b.live.size(); ++index) {
    CHECK(b.live[index] == 0);
  }
}

void test_no_leaks() {
  check_backend_empty(backend<0>());
  check_backend_empty(backend<1>());
}

// Last test: permanently retire every owner this process has not leased, so a
// final acquire must fail closed. The two live test backends are never
// touched, and no later test can rely on a fresh owner.
void test_owner_exhaustion() {
  auto &allocator = OwnerIdAllocator::process();
  std::uint32_t retired = 0;
  while (true) {
    auto lease = allocator.acquire();
    if (!lease) {
      CHECK(lease.error().code() == StatusCode::resource_exhausted);
      break;
    }
    allocator.release(lease.value().owner, kGenerationLimit - 1u);
    ++retired;
    CHECK(retired < kGenerationLimit);
  }
  CHECK(retired > 0);
}

} // namespace

int main() {
  test_domain_owner_range();
  test_release_exception_is_guarded();
  test_owner_id_reuse_and_retirement();
  test_generation_wrap_and_exhaustion();
  test_cross_scope_forwarding_rejected();
  test_sibling_models();
  test_table_rejects_raw_handles();
  test_adopt_cleanup_and_close();
  test_move_semantics();
  test_reverse_destruction();
  test_pending_event_pins_plan();
  test_partial_construction_cleanup();
  test_no_leaks();
  test_owner_exhaustion();
  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  return 0;
}

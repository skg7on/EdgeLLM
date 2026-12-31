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

// T-M2-04.load: the bootstrap owner constructs the reservation ledger before
// opening the worker, reserves the bounded host baseline, lets the worker
// probe and quote the load without materializing weights, and approves the
// load grant before any weight payload is read. B is independently computed as
// host allowance H + fixture weights W + simultaneous staging + margin: at
// B-1 the load is refused before weight I/O, at B it succeeds and releases the
// temporary balance. Failed load and failed negotiation release cleanly, a
// backend that grows past its quote is rejected, and a completed shutdown
// reclaims the model-weight charge while keeping only the host baseline.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "execution/device_worker.hpp"
#include "execution/memory_report.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"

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
using edgellm::BackendRegistry;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::EngineLimits;
using edgellm::LedgerSnapshot;
using edgellm::MemoryEstimate;
using edgellm::MemoryReport;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::RawLimits;
using edgellm::StatusCode;
using edgellm::execution::BackendConfig;

constexpr std::uint32_t kQueryLimit = 8;
constexpr std::uint64_t kLoadMargin = 256;

RawLimits test_limits() {
  RawLimits raw;
  raw.slots = 2;
  raw.ingress_count = 2;
  raw.ingress_bytes = 64;
  raw.mailbox_tokens = 2;
  raw.max_prompt_tokens = 4;
  raw.max_prompt_bytes = 16;
  raw.max_new_tokens = 2;
  raw.context = 8;
  raw.vocab_size = 260;
  raw.seed = 7;
  return raw;
}

ProfileRequest dense_request() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 8;
  request.context = 8;
  request.required_features = ELLM_FEATURE_DENSE;
  return request;
}

ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

// Independent host allowance H: the same documented components computed
// literally from the validated limits and query limit.
std::uint64_t host_baseline(const RawLimits &raw, std::uint32_t query_limit) {
  const std::uint64_t ingress =
      static_cast<std::uint64_t>(raw.ingress_count) * raw.max_prompt_bytes;
  const std::uint64_t history =
      static_cast<std::uint64_t>(raw.slots) *
      (static_cast<std::uint64_t>(raw.max_prompt_tokens) + raw.max_new_tokens) *
      sizeof(edgellm::TokenId);
  const std::uint64_t mailbox =
      static_cast<std::uint64_t>(raw.slots) *
      (static_cast<std::uint64_t>(raw.mailbox_tokens) *
           sizeof(edgellm::TokenEvent) +
       sizeof(edgellm::TerminalEvent));
  const std::uint64_t controls = static_cast<std::uint64_t>(raw.slots) * 256u;
  const std::uint64_t plan =
      static_cast<std::uint64_t>(query_limit) *
          (sizeof(edgellm::TokenId) + sizeof(std::uint32_t)) +
      256u;
  const std::uint64_t slots = static_cast<std::uint64_t>(raw.slots);
  const std::uint64_t ledger_rows = (slots + 4u) + 3u * (slots * 2u + 8u);
  const std::uint64_t tables = ledger_rows * 128u + 256u * 88u + 96u + 4096u;
  return ingress + history + mailbox + controls + plan + tables;
}

BackendRegistry builtins() {
  BackendRegistry registry;
  if (!edgellm::register_builtins(registry)) {
    std::terminate();
  }
  return registry;
}

std::optional<MemoryEstimate> query_quote(const BackendRegistry &registry,
                                          const std::string &id,
                                          const ModelSource &source) {
  auto probed = registry.open_device(id);
  if (!probed) {
    return std::nullopt;
  }
  ellm_model_source abi_source = source.to_abi();
  ellm_memory_estimate estimate{};
  estimate.header.abi_version = ELLM_ABI_VERSION;
  estimate.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  ellm_memory_report_desc report{};
  report.base.header.abi_version = ELLM_ABI_VERSION;
  report.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  report.base.device = probed.value().device();
  report.base.telemetry_out = nullptr;
  report.tag = ELLM_MEMORY_REPORT_QUOTE_LOAD;
  report.reserved = 0;
  report.source = &abi_source;
  report.estimate_out = &estimate;
  if (probed.value().api().telemetry(&report.base) != ELLM_STATUS_OK) {
    return std::nullopt;
  }
  auto parsed = MemoryReport::from(report);
  if (!parsed) {
    return std::nullopt;
  }
  return parsed.value().quote();
}

// Test-only wrappers over a registered table. They count model payload loads
// and inject deterministic failures at each startup phase.
enum class Fault {
  none,
  load_error,
  negotiation_error,
  shrunk_quote,
  empty_load_changes,
  misattributed_load_subject
};
Fault g_fault = Fault::none;
std::atomic<int> g_load_calls{0};
ellm_backend_api g_base{};

ellm_status wrap_load_model(const ellm_load_model_desc *desc) noexcept {
  g_load_calls.fetch_add(1);
  if (g_fault == Fault::load_error) {
    return ELLM_STATUS_INVALID_ARGUMENT;
  }
  return g_base.load_model(desc);
}

ellm_status wrap_model_caps(const ellm_model_caps_desc *desc) noexcept {
  const ellm_status status = g_base.model_caps(desc);
  if (status == ELLM_STATUS_OK && g_fault == Fault::negotiation_error &&
      desc->profiles != nullptr && desc->count_out != nullptr) {
    for (std::uint64_t index = 0;
         index < desc->capacity && index < *desc->count_out; ++index) {
      desc->profiles[index].caps.dtype = ELLM_DTYPE_F16;
    }
  }
  return status;
}

ellm_status wrap_telemetry(const ellm_telemetry_desc *desc) noexcept {
  const ellm_status status = g_base.telemetry(desc);
  if (status == ELLM_STATUS_OK && g_fault != Fault::none && desc != nullptr &&
      desc->header.struct_size >=
          static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc))) {
    const auto *report =
        reinterpret_cast<const ellm_memory_report_desc *>(desc);
    if (g_fault == Fault::shrunk_quote &&
        report->tag == ELLM_MEMORY_REPORT_QUOTE_LOAD &&
        report->estimate_out != nullptr) {
      report->estimate_out->resident_delta /= 2;
    }
    if (report->tag == ELLM_MEMORY_REPORT_CHANGES &&
        report->change_count_out != nullptr && report->changes != nullptr) {
      if (g_fault == Fault::empty_load_changes) {
        *report->change_count_out = 0;
      } else if (g_fault == Fault::misattributed_load_subject &&
                 *report->change_count_out > 0) {
        for (std::uint64_t index = 0; index < *report->change_count_out;
             ++index) {
          report->changes[index].subject = report->base.device;
        }
      }
    }
  }
  return status;
}

void install_wrapped(BackendRegistry &registry, const std::string &base_id,
                     const std::string &id) {
  auto found = registry.find(base_id);
  if (!found) {
    std::terminate();
  }
  g_base = found.value().api;
  g_load_calls.store(0);
  g_fault = Fault::none;
  ellm_backend_api api = g_base;
  api.load_model = &wrap_load_model;
  api.model_caps = &wrap_model_caps;
  api.telemetry = &wrap_telemetry;
  if (!registry.add(BackendDescriptor{
          .id = id, .device = found.value().device, .api = api})) {
    std::terminate();
  }
}

edgellm::Result<std::unique_ptr<Engine>>
start_engine(BackendRegistry registry, const std::string &id,
             const ModelSource &source, const RawLimits &raw,
             std::uint64_t application_bytes) {
  auto limits = EngineLimits::from(raw);
  if (!limits) {
    return edgellm::fail<std::unique_ptr<Engine>>(limits.error());
  }
  auto config =
      BackendConfig::make(std::move(registry), id, source, dense_request(),
                          application_bytes, kQueryLimit, std::nullopt);
  if (!config) {
    return edgellm::fail<std::unique_ptr<Engine>>(config.error());
  }
  return EngineAccess::start_backend(std::move(limits).value(),
                                     std::make_shared<edgellm::ManualClock>(),
                                     std::move(config).value());
}

// B = independently calculated H + fixture weights W + simultaneous staging +
// margin. B-1 is refused before any weight payload; B succeeds and settles the
// temporary balance.
void test_load_boundary(const std::string &base_id) {
  const RawLimits raw = test_limits();
  const ModelSource source = make_source();
  BackendRegistry probe_registry = builtins();
  const auto quote_opt = query_quote(probe_registry, base_id, source);
  CHECK(quote_opt.has_value());
  if (!quote_opt) {
    return;
  }
  const MemoryEstimate quote = *quote_opt;
  const std::uint64_t host = host_baseline(raw, kQueryLimit);
  const std::uint64_t boundary = host + quote.extra_resident_bytes +
                                 quote.extra_peak_temp_bytes + kLoadMargin;
  CHECK(quote.extra_resident_bytes > 0);

  const std::string wrapped = base_id + "_load";
  {
    BackendRegistry registry = builtins();
    install_wrapped(registry, base_id, wrapped);
    auto refused =
        start_engine(std::move(registry), wrapped, source, raw, boundary - 1);
    CHECK(!refused.has_value());
    if (!refused) {
      CHECK(refused.error().code() == StatusCode::resource_exhausted);
    }
    // The quote was rejected by the bootstrap owner before any weight load.
    CHECK(g_load_calls.load() == 0);
  }
  {
    BackendRegistry registry = builtins();
    install_wrapped(registry, base_id, wrapped);
    auto opened =
        start_engine(std::move(registry), wrapped, source, raw, boundary);
    CHECK(opened.has_value());
    if (!opened) {
      return;
    }
    std::unique_ptr<Engine> engine = std::move(opened).value();
    CHECK(g_load_calls.load() == 1);
    LedgerSnapshot snapshot = EngineAccess::ledger_snapshot(*engine);
    // The host baseline plus the materialized weight allocation; the temporary
    // staging balance was settled at publication.
    CHECK(snapshot.resident == host + quote.extra_resident_bytes);
    CHECK(snapshot.pending == 0 && snapshot.retiring == 0);
    CHECK(snapshot.active_grants == 0);
    CHECK(EngineAccess::budget_resident_bytes(*engine) == 0);
    CHECK(engine->shutdown(std::chrono::seconds(5)).has_value());
    // Completed shutdown reclaimed the model-weight charge through verified
    // context destruction; only the host baseline remains while the engine
    // retains its pools.
    snapshot = EngineAccess::ledger_snapshot(*engine);
    CHECK(snapshot.resident == host);
    CHECK(snapshot.pending == 0 && snapshot.retiring == 0);
    CHECK(snapshot.active_grants == 0);
  }
}

void test_load_failure_paths(const std::string &base_id) {
  const RawLimits raw = test_limits();
  const ModelSource source = make_source();
  BackendRegistry probe_registry = builtins();
  const auto quote_opt = query_quote(probe_registry, base_id, source);
  CHECK(quote_opt.has_value());
  if (!quote_opt) {
    return;
  }
  const std::uint64_t boundary = host_baseline(raw, kQueryLimit) +
                                 quote_opt->extra_resident_bytes +
                                 quote_opt->extra_peak_temp_bytes + kLoadMargin;
  const std::string wrapped = base_id + "_load";

  // A backend load failure releases the probed device cleanly.
  {
    BackendRegistry registry = builtins();
    install_wrapped(registry, base_id, wrapped);
    g_fault = Fault::load_error;
    auto failed = start_engine(std::move(registry), wrapped, source, raw,
                               boundary + 4096);
    CHECK(!failed.has_value());
    if (!failed) {
      CHECK(failed.error().code() == StatusCode::invalid_argument);
    }
    CHECK(g_load_calls.load() == 1);
  }

  // A failed model negotiation after load releases the loaded model on the
  // worker thread and fails closed.
  {
    BackendRegistry registry = builtins();
    install_wrapped(registry, base_id, wrapped);
    g_fault = Fault::negotiation_error;
    auto failed = start_engine(std::move(registry), wrapped, source, raw,
                               boundary + 4096);
    CHECK(!failed.has_value());
    if (!failed) {
      CHECK(failed.error().code() == StatusCode::unsupported_capability);
    }
    CHECK(g_load_calls.load() == 1);
  }

  // A backend that materializes more than its quote is rejected at
  // reconciliation instead of exceeding the approved grant.
  {
    BackendRegistry registry = builtins();
    install_wrapped(registry, base_id, wrapped);
    g_fault = Fault::shrunk_quote;
    auto failed = start_engine(std::move(registry), wrapped, source, raw,
                               boundary + 4096);
    CHECK(!failed.has_value());
    if (!failed) {
      CHECK(failed.error().code() == StatusCode::resource_exhausted);
    }
    CHECK(g_load_calls.load() == 1);
    g_fault = Fault::none;
  }

  // A load report without any model allocation fact, or with its allocation
  // attributed to the device instead of the loaded model, fails reconciliation.
  for (const Fault fault :
       {Fault::empty_load_changes, Fault::misattributed_load_subject}) {
    BackendRegistry registry = builtins();
    install_wrapped(registry, base_id, wrapped);
    g_fault = fault;
    auto failed = start_engine(std::move(registry), wrapped, source, raw,
                               boundary + 4096);
    CHECK(!failed.has_value());
    if (!failed) {
      CHECK(failed.error().code() == StatusCode::internal_invariant);
    }
    CHECK(g_load_calls.load() == 1);
    g_fault = Fault::none;
  }
}

// Destroying a started worker whose load handshake was never approved or
// rejected must resolve the pending decision and stop cleanly.
void test_pending_decision_destroy() {
  BackendRegistry registry = builtins();
  auto config =
      BackendConfig::make(registry, "mock", make_source(), dense_request(),
                          1ull << 26, kQueryLimit, std::nullopt);
  CHECK(config.has_value());
  if (!config) {
    return;
  }
  auto started =
      edgellm::execution::DeviceWorker::start(std::move(config).value());
  CHECK(started.has_value());
  if (!started) {
    return;
  }
  started.value().reset();
  CHECK(true);
}

} // namespace

int main() {
  test_load_boundary("mock");
  test_load_boundary("cpu_ref");
  test_load_failure_paths("mock");
  test_load_failure_paths("cpu_ref");
  test_pending_decision_destroy();
  return failures == 0 ? 0 : 1;
}

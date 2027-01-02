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

// T-M2-06.mlx_load: live MLX snapshot resolution and load-only negotiation.
//
// Consumes an unchanged read-only Qwen2.5-1.5B-Instruct or Qwen3-4B snapshot
// supplied through QWEN25_MODEL_ROOT / QWEN3_MODEL_ROOT. The source names
// <root>/config.json and <root>; the backend resolves the embedded lock by
// content, quotes packed weights + metadata + staged materialized embedding,
// rejects a mismatched identity and a production transaction request with
// unsupported_capability, then succeeds on load-only negotiation (dense plus
// memory reporting, no transactions). The negotiated context is the verified
// 2,048 serving claim, never the 16,384 device envelope. The model root is
// hashed before and after to prove it stayed byte-identical.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include "execution/memory_report.hpp"
#include "model/sha256.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/events.hpp"

namespace {

using namespace edgellm;
using namespace std::chrono_literals;

int failures = 0;

void check(bool condition, const char *expression, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
    ++failures;
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

struct ModelCase {
  const char *name;
  const char *env;
  std::uint32_t dtype;
  std::uint32_t hidden_size;
};

constexpr std::uint32_t kVocabSize = 151936;
constexpr std::uint32_t kServingContext = 2048;
constexpr std::uint64_t kMetadataBytes = 64;

constexpr std::array<ModelCase, 2> kCases{{
    {"qwen25", "QWEN25_MODEL_ROOT", ELLM_DTYPE_F16, 1536},
    {"qwen3", "QWEN3_MODEL_ROOT", ELLM_DTYPE_BF16, 2560},
}};

Result<std::string> hash_tree(const std::string &root) {
  namespace fs = std::filesystem;
  std::error_code error;
  if (!fs::is_directory(root, error) || error) {
    return fail<std::string>(
        Error(StatusCode::io_error, "model root is not a directory"));
  }
  std::vector<fs::path> files;
  fs::recursive_directory_iterator iterator(root, error);
  const fs::recursive_directory_iterator end;
  for (; !error && iterator != end; iterator.increment(error)) {
    if (iterator->is_regular_file(error)) {
      files.push_back(iterator->path());
    }
  }
  if (error) {
    return fail<std::string>(
        Error(StatusCode::io_error, "cannot enumerate model root"));
  }
  std::sort(files.begin(), files.end());
  Sha256 hasher;
  for (const fs::path &path : files) {
    const std::string relative = fs::relative(path, root).generic_string();
    hasher.update(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t *>(relative.data()),
        relative.size()));
    std::ifstream input(path, std::ios::binary);
    if (!input) {
      return fail<std::string>(
          Error(StatusCode::io_error, "cannot open snapshot file"));
    }
    std::array<std::uint8_t, 64 * 1024> buffer{};
    while (input) {
      input.read(reinterpret_cast<char *>(buffer.data()),
                 static_cast<std::streamsize>(buffer.size()));
      const std::streamsize count = input.gcount();
      if (count > 0) {
        hasher.update(std::span<const std::uint8_t>(
            buffer.data(), static_cast<std::size_t>(count)));
      }
    }
  }
  return ok(hex_encode(hasher.finish()));
}

Result<MemoryEstimate> quote_model(const ProbedDevice &probed,
                                   const ModelSource &source) {
  ellm_model_source abi_source = source.to_abi();
  ellm_memory_estimate estimate{};
  estimate.header.abi_version = ELLM_ABI_VERSION;
  estimate.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_estimate));
  ellm_memory_report_desc report{};
  report.base.header.abi_version = ELLM_ABI_VERSION;
  report.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  report.base.device = probed.device();
  report.base.telemetry_out = nullptr;
  report.tag = ELLM_MEMORY_REPORT_QUOTE_LOAD;
  report.reserved = 0;
  report.source = &abi_source;
  report.estimate_out = &estimate;
  const ellm_status status = probed.api().telemetry(&report.base);
  if (status != ELLM_STATUS_OK) {
    return fail<MemoryEstimate>(
        Error(to_status_code(status), "load quote telemetry failed"));
  }
  auto parsed = MemoryReport::from(report);
  if (!parsed) {
    return fail<MemoryEstimate>(parsed.error());
  }
  return ok(parsed.value().quote());
}

Result<std::vector<MemoryReport::Change>>
load_changes(const BackendSession &session) {
  ellm_handle device = session.device();
  std::uint64_t count = 0;
  ellm_memory_report_desc report{};
  report.base.header.abi_version = ELLM_ABI_VERSION;
  report.base.header.struct_size =
      static_cast<std::uint32_t>(sizeof(ellm_memory_report_desc));
  report.base.device = device;
  report.base.telemetry_out = nullptr;
  report.tag = ELLM_MEMORY_REPORT_CHANGES;
  report.reserved = 0;
  report.acknowledged_serial = 0;
  report.changes = nullptr;
  report.change_capacity = 0;
  report.change_count_out = &count;
  const ellm_status preflight = session.domain().api().telemetry(&report.base);
  CHECK(preflight == ELLM_STATUS_RESOURCE_EXHAUSTED);
  CHECK(count > 0 && count <= MemoryReport::kMaxChanges);
  if (count == 0 || count > MemoryReport::kMaxChanges) {
    return fail<std::vector<MemoryReport::Change>>(
        Error(StatusCode::internal_invariant, "invalid change count"));
  }
  std::vector<ellm_memory_change> raw(count);
  report.changes = raw.data();
  report.change_capacity = raw.size();
  report.change_count_out = &count;
  const ellm_status status = session.domain().api().telemetry(&report.base);
  if (status != ELLM_STATUS_OK) {
    return fail<std::vector<MemoryReport::Change>>(
        Error(to_status_code(status), "changes telemetry failed"));
  }
  if (count > raw.size()) {
    return fail<std::vector<MemoryReport::Change>>(
        Error(StatusCode::internal_invariant, "change count grew"));
  }
  auto parsed = MemoryReport::from(report);
  if (!parsed) {
    return fail<std::vector<MemoryReport::Change>>(parsed.error());
  }
  std::vector<MemoryReport::Change> changes;
  changes.reserve(parsed.value().changes().size());
  for (const MemoryReport::Change &change : parsed.value().changes()) {
    changes.push_back(change);
  }
  return ok(std::move(changes));
}

ProfileRequest load_only_request(std::uint32_t dtype) {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = dtype;
  request.page_span = 0;
  request.batch = 1;
  request.query = kServingContext;
  request.context = kServingContext;
  request.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_MEMORY_REPORT;
  return request;
}

void verify_model(const ModelCase &model, const std::string &root) {
  std::fprintf(stderr, "T-M2-06.mlx_load: checking %s\n", model.name);
  const auto before = hash_tree(root);
  CHECK(before.has_value());

  BackendRegistry registry;
  CHECK(register_builtins(registry).has_value());
  const auto mlx = registry.find("mlx");
  CHECK(mlx.has_value());
  if (!mlx.has_value()) {
    return;
  }

  auto source = ModelSource::from_paths(root + "/config.json", root);
  CHECK(source.has_value());
  if (!source.has_value()) {
    return;
  }
  auto mismatched =
      ModelSource::from_paths(root + "/config.json", root + "/weights");
  CHECK(mismatched.has_value());

  // A mismatched quote identity fails closed before quoting any bytes.
  if (mismatched.has_value()) {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (probed.has_value()) {
      auto rejected = quote_model(probed.value(), mismatched.value());
      CHECK(!rejected.has_value());
    }
  }

  // Quote the verified snapshot: packed weights + metadata + retained
  // materialized embedding, with a bounded staging peak.
  MemoryEstimate quote{};
  {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (!probed.has_value()) {
      return;
    }
    auto quoted = quote_model(probed.value(), source.value());
    CHECK(quoted.has_value());
    if (!quoted.has_value()) {
      return;
    }
    quote = quoted.value();
    CHECK(quote.extra_resident_bytes > 0);
    CHECK(quote.extra_peak_temp_bytes > 0);
    CHECK(quote.required_free_slots == 0 && quote.confidence_margin == 0);
  }

  const ProfileRequest load_only = load_only_request(model.dtype);
  const std::array<ProfileRequest, 1> load_choices{load_only};

  // A mismatched load identity fails closed with no published handle.
  if (mismatched.has_value()) {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (probed.has_value()) {
      auto rejected = std::move(probed.value())
                          .load(mismatched.value(),
                                std::span<const ProfileRequest>(
                                    load_choices.data(), load_choices.size()));
      CHECK(!rejected.has_value());
    }
  }

  // Production generation still requires the transaction capability, which the
  // Task 5 Qwen row deliberately withholds.
  {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (probed.has_value()) {
      ProfileRequest production = load_only;
      production.required_features = ELLM_FEATURE_DENSE |
                                     ELLM_FEATURE_TRANSACTION |
                                     ELLM_FEATURE_MEMORY_REPORT;
      const std::array<ProfileRequest, 1> production_choices{production};
      auto rejected =
          std::move(probed.value())
              .load(source.value(),
                    std::span<const ProfileRequest>(production_choices.data(),
                                                    production_choices.size()));
      CHECK(!rejected.has_value());
      if (!rejected.has_value()) {
        CHECK(rejected.error().code() == StatusCode::unsupported_capability);
      }
    }
  }

  // Fresh successful load-only negotiation after the rejected attempts.
  {
    auto probed = registry.open_device("mlx");
    CHECK(probed.has_value());
    if (!probed.has_value()) {
      return;
    }
    auto loaded = std::move(probed.value())
                      .load(source.value(),
                            std::span<const ProfileRequest>(
                                load_choices.data(), load_choices.size()));
    CHECK(loaded.has_value());
    if (!loaded.has_value()) {
      return;
    }
    BackendSession session = std::move(loaded).value();
    const ellm_profile_row &actual = session.profile().actual;
    CHECK(actual.caps.max_context == kServingContext);
    CHECK(actual.caps.max_query == kServingContext);
    CHECK(actual.caps.max_context != 16384);
    CHECK(actual.caps.max_batch == 1);
    CHECK(actual.caps.dtype == model.dtype);
    CHECK(actual.vocab_size == kVocabSize);
    CHECK((actual.caps.feature_flags & ELLM_FEATURE_DENSE) != 0);
    CHECK((actual.caps.feature_flags & ELLM_FEATURE_MEMORY_REPORT) != 0);
    CHECK((actual.caps.feature_flags & ELLM_FEATURE_TRANSACTION) == 0);

    auto changes = load_changes(session);
    CHECK(changes.has_value());
    if (changes.has_value()) {
      const std::uint64_t expected_embedding =
          static_cast<std::uint64_t>(kVocabSize) * model.hidden_size * 2u;
      std::uint64_t total = 0;
      std::uint64_t weights_bytes = 0;
      std::uint64_t host_bytes = 0;
      int weights_count = 0;
      int host_count = 0;
      bool saw_embedding = false;
      for (const MemoryReport::Change &change : changes.value()) {
        if (change.kind != ELLM_MEMORY_CHANGE_ALLOCATION) {
          continue;
        }
        total += change.capacity_bytes;
        if (change.cls == AllocationClass::weights) {
          ++weights_count;
          weights_bytes += change.capacity_bytes;
          if (change.capacity_bytes == expected_embedding) {
            saw_embedding = true;
          }
        } else if (change.cls == AllocationClass::host) {
          ++host_count;
          host_bytes += change.capacity_bytes;
        }
      }
      CHECK(total == quote.extra_resident_bytes);
      CHECK(weights_count == 2);
      CHECK(saw_embedding);
      CHECK(weights_bytes == total - host_bytes);
      CHECK(host_count == 1 && host_bytes == kMetadataBytes);
    }
    CHECK(session.close().has_value());
  }

  const auto after = hash_tree(root);
  CHECK(after.has_value());
  CHECK(before.has_value() && after.has_value() &&
        before.value() == after.value());
}

// ---------------------------------------------------------------------------
// T-M2-06.mlx_dense: physical Qwen dense transaction, growth, fences and
// cancellation on the verified snapshots.
// ---------------------------------------------------------------------------

class RecordingFenceObserver final
    : public edgellm::mlx_backend::FenceObserver {
public:
  bool wants_kv_readback() const noexcept override { return false; }

  void on_fence(const edgellm::mlx_backend::FenceObservation
                    &observation) noexcept override {
    std::lock_guard<std::mutex> lock(mutex_);
    retired_.push_back(observation);
  }

  void
  on_fence_stage(const edgellm::mlx_backend::FenceObservation &observation,
                 edgellm::mlx_backend::FenceStage stage) noexcept override {
    if (stage != edgellm::mlx_backend::FenceStage::fenced) {
      return;
    }
    std::function<void(std::size_t)> callback;
    std::size_t count = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      fenced_.push_back(observation);
      count = fenced_.size();
      callback = on_fenced_;
    }
    if (callback) {
      callback(count);
    }
  }

  std::vector<edgellm::mlx_backend::FenceObservation> fenced() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return fenced_;
  }

  void set_on_fenced(std::function<void(std::size_t)> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    on_fenced_ = std::move(callback);
  }

private:
  mutable std::mutex mutex_;
  std::vector<edgellm::mlx_backend::FenceObservation> fenced_;
  std::vector<edgellm::mlx_backend::FenceObservation> retired_;
  std::function<void(std::size_t)> on_fenced_;
};

class ObserverScope {
public:
  explicit ObserverScope(RecordingFenceObserver &observer)
      : previous_(
            edgellm::mlx_backend::set_fence_observer_for_test(&observer)) {}
  ObserverScope(const ObserverScope &) = delete;
  ObserverScope &operator=(const ObserverScope &) = delete;
  ~ObserverScope() {
    edgellm::mlx_backend::set_fence_observer_for_test(previous_);
    edgellm::mlx_backend::fence_test_controls().disarm();
  }

private:
  edgellm::mlx_backend::FenceObserver *previous_;
};

std::unique_ptr<Engine> start_qwen_public_engine(const std::string &root,
                                                 KvPrecision kv,
                                                 std::uint64_t budget) {
  auto config = EngineConfig::from("mlx", budget);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return nullptr;
  }
  auto created = Engine::create(std::move(config).value());
  CHECK(created.has_value());
  if (!created.has_value()) {
    return nullptr;
  }
  std::unique_ptr<Engine> engine = std::move(created).value();
  auto model = ModelConfig::from(root, kv);
  CHECK(model.has_value());
  if (!model.has_value()) {
    return nullptr;
  }
  auto loaded = engine->load_model(std::move(model).value());
  CHECK(loaded.has_value());
  if (!loaded.has_value()) {
    return nullptr;
  }
  return engine;
}

struct PolledRun {
  std::vector<TokenId> ids;
  std::vector<std::uint32_t> positions;
  int terminals = 0;
  EndReason reason = EndReason::failed;
  StatusCode status = StatusCode::internal_invariant;
};

PolledRun run_prompt(Engine &engine, std::vector<TokenId> prompt,
                     std::uint32_t max_new) {
  PolledRun run;
  auto spec =
      RequestSpec::from(std::move(prompt), max_new, SamplingOptions::greedy(),
                        0, Deadline::max(), 2306);
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return run;
  }
  auto submitted = engine.submit(std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    return run;
  }
  RequestHandle handle = std::move(submitted).value();
  const auto deadline = std::chrono::steady_clock::now() + 120s;
  while (run.terminals == 0 && std::chrono::steady_clock::now() < deadline) {
    auto event = engine.poll(handle, 1s);
    if (!event.has_value()) {
      if (event.error().code() == StatusCode::timeout) {
        continue;
      }
      run.status = event.error().code();
      break;
    }
    if (std::holds_alternative<TokenEvent>(event.value())) {
      const TokenEvent &token = std::get<TokenEvent>(event.value());
      run.ids.push_back(token.token);
      run.positions.push_back(token.position);
      continue;
    }
    const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
    run.terminals += 1;
    run.reason = terminal.reason();
    run.status = terminal.status();
  }
  handle.reset();
  return run;
}

void verify_dense_model(const ModelCase &model, const std::string &root) {
  std::fprintf(stderr, "T-M2-06.mlx_dense: checking %s\n", model.name);
  const auto before = hash_tree(root);
  CHECK(before.has_value());
  const KvPrecision kv =
      model.dtype == ELLM_DTYPE_F16 ? KvPrecision::fp16 : KvPrecision::bf16;
  const std::uint32_t expected_layers = model.hidden_size == 1536 ? 28 : 36;
  const std::vector<TokenId> long_prompt(128, 100);

  bool budget_boundary_ok = true;
  bool growth_ok = false;
  bool cancel_after_prefill = false;
  bool cancel_during_decode = false;
  int fenced_layers = 0;
  std::uint32_t dtype_mismatches = 0;

  // 1. Full 128-token prefill plus one decode: capacity 128 -> 256.
  std::uint64_t growth_peak = 0;
  {
    RecordingFenceObserver observer;
    ObserverScope scope(observer);
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      return;
    }
    const PolledRun run = run_prompt(*engine, long_prompt, 2);
    const auto fenced = observer.fenced();
    CHECK(run.terminals == 1 && run.reason == EndReason::max_tokens &&
          run.status == StatusCode::ok);
    CHECK(run.ids.size() == 2);
    CHECK(run.positions.size() == 2 && run.positions[0] == 128 &&
          run.positions[1] == 129);
    CHECK(fenced.size() == 2);
    growth_ok = fenced.size() == 2;
    if (fenced.size() == 2) {
      CHECK(fenced[0].prior_kv == 0 && fenced[0].q_len == 128);
      CHECK(fenced[0].root_capacity == 128);
      CHECK(fenced[1].prior_kv == 128 && fenced[1].q_len == 1);
      CHECK(fenced[1].root_capacity == 256);
      for (const auto &observation : fenced) {
        CHECK(observation.root_geometry_ok);
        dtype_mismatches += static_cast<int>(observation.kv_dtype_mismatches);
        if (observation.layers != expected_layers ||
            observation.kv_dtype_mismatches != 0) {
          growth_ok = false;
        }
      }
      fenced_layers = static_cast<int>(fenced[0].layers);
    }
    growth_peak = EngineAccess::ledger_snapshot(*engine).peak;
    CHECK(engine->shutdown(10s).has_value());
  }

  // 2. Prefill phase budget boundary: B accepts, B-1 rejects with no change.
  std::uint64_t prefill_peak = 0;
  {
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      return;
    }
    (void)run_prompt(*engine, long_prompt, 1);
    prefill_peak = EngineAccess::ledger_snapshot(*engine).peak;
    CHECK(engine->shutdown(10s).has_value());
  }
  {
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      return;
    }
    (void)EngineAccess::wait_owner_idle(*engine, 10s);
    EngineAccess::set_application_limit_for_test(*engine, prefill_peak);
    const PolledRun accepted = run_prompt(*engine, long_prompt, 1);
    const std::uint64_t modeled_peak =
        EngineAccess::ledger_snapshot(*engine).peak;
    CHECK(accepted.terminals == 1 && accepted.reason == EndReason::max_tokens);
    CHECK(accepted.ids.size() == 1 && modeled_peak <= prefill_peak);
    if (accepted.terminals != 1 || accepted.ids.size() != 1 ||
        modeled_peak > prefill_peak) {
      budget_boundary_ok = false;
    }
    CHECK(engine->shutdown(10s).has_value());
  }
  if (prefill_peak > 0) {
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      return;
    }
    (void)EngineAccess::wait_owner_idle(*engine, 10s);
    EngineAccess::set_application_limit_for_test(*engine, prefill_peak - 1);
    const LedgerSnapshot prior = EngineAccess::ledger_snapshot(*engine);
    const PolledRun rejected = run_prompt(*engine, long_prompt, 1);
    const LedgerSnapshot after = EngineAccess::ledger_snapshot(*engine);
    CHECK(rejected.terminals == 1 && rejected.reason == EndReason::failed);
    CHECK(rejected.status == StatusCode::resource_exhausted);
    CHECK(rejected.ids.empty());
    CHECK(prior == after && after.active_grants == 0);
    if (rejected.terminals != 1 ||
        rejected.status != StatusCode::resource_exhausted ||
        !rejected.ids.empty() || prior != after || after.active_grants != 0) {
      budget_boundary_ok = false;
    }
    CHECK(engine->shutdown(10s).has_value());
  } else {
    budget_boundary_ok = false;
  }

  // 3. Growth phase budget boundary: the full peak accepts; one byte below
  //    rejects the growth reservation after the prefill token.
  if (growth_peak > 0) {
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      return;
    }
    (void)EngineAccess::wait_owner_idle(*engine, 10s);
    EngineAccess::set_application_limit_for_test(*engine, growth_peak);
    const PolledRun accepted = run_prompt(*engine, long_prompt, 2);
    CHECK(accepted.terminals == 1 && accepted.reason == EndReason::max_tokens &&
          accepted.ids.size() == 2);
    CHECK(EngineAccess::ledger_snapshot(*engine).peak <= growth_peak);
    if (accepted.terminals != 1 || accepted.ids.size() != 2) {
      budget_boundary_ok = false;
    }
    CHECK(engine->shutdown(10s).has_value());
  } else {
    budget_boundary_ok = false;
  }
  if (growth_peak > 0 && prefill_peak > 0 && growth_peak > prefill_peak) {
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      return;
    }
    (void)EngineAccess::wait_owner_idle(*engine, 10s);
    EngineAccess::set_application_limit_for_test(*engine, growth_peak - 1);
    const PolledRun rejected = run_prompt(*engine, long_prompt, 2);
    CHECK(rejected.terminals == 1 && rejected.reason == EndReason::failed);
    CHECK(rejected.status == StatusCode::resource_exhausted);
    CHECK(rejected.ids.size() <= 1);
    CHECK(EngineAccess::ledger_snapshot(*engine).active_grants == 0);
    if (rejected.terminals != 1 ||
        rejected.status != StatusCode::resource_exhausted ||
        rejected.ids.size() > 1) {
      budget_boundary_ok = false;
    }
    CHECK(engine->shutdown(10s).has_value());
  }

  // 4. Negative controls: no control may publish a token or prove a fence.
  for (const auto fault :
       {edgellm::mlx_backend::FenceTestControls::Fault::missing_last_v,
        edgellm::mlx_backend::FenceTestControls::Fault::wrong_kv_dtype,
        edgellm::mlx_backend::FenceTestControls::Fault::skip_synchronize}) {
    RecordingFenceObserver observer;
    ObserverScope scope(observer);
    edgellm::mlx_backend::fence_test_controls().arm(fault);
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (!engine) {
      continue;
    }
    auto spec = RequestSpec::from(long_prompt, 1, SamplingOptions::greedy(), 0,
                                  Deadline::max(), 2306);
    CHECK(spec.has_value());
    if (spec.has_value()) {
      auto submitted = engine->submit(std::move(spec).value());
      CHECK(submitted.has_value());
      if (submitted.has_value()) {
        RequestHandle handle = std::move(submitted).value();
        int terminals = 0;
        int tokens = 0;
        const auto deadline = std::chrono::steady_clock::now() + 30s;
        while (terminals == 0 && std::chrono::steady_clock::now() < deadline) {
          auto event = engine->poll(handle, 1s);
          if (!event.has_value()) {
            if (event.error().code() == StatusCode::timeout) {
              continue;
            }
            break;
          }
          if (std::holds_alternative<TokenEvent>(event.value())) {
            tokens += 1;
            continue;
          }
          terminals += 1;
        }
        CHECK(tokens == 0);
        CHECK(terminals <= 1);
        CHECK(observer.fenced().empty());
      }
    }
    engine.reset();
    edgellm::mlx_backend::fence_test_controls().disarm();
  }

  // 5. Cancellation after accepted prefill with completion held.
  {
    RecordingFenceObserver observer;
    ObserverScope scope(observer);
    edgellm::mlx_backend::fence_test_controls().arm(
        edgellm::mlx_backend::FenceTestControls::Fault::post_enqueue_barrier);
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (engine) {
      auto spec = RequestSpec::from(long_prompt, 1, SamplingOptions::greedy(),
                                    0, Deadline::max(), 2306);
      CHECK(spec.has_value());
      if (spec.has_value()) {
        auto submitted = engine->submit(std::move(spec).value());
        CHECK(submitted.has_value());
        if (submitted.has_value()) {
          RequestHandle handle = std::move(submitted).value();
          CHECK(
              edgellm::mlx_backend::fence_test_controls().wait_barrier_entered(
                  std::chrono::milliseconds(30000)));
          engine->cancel(handle.id());
          edgellm::mlx_backend::fence_test_controls().release_barrier();
          int terminals = 0;
          int tokens = 0;
          EndReason reason = EndReason::failed;
          const auto deadline = std::chrono::steady_clock::now() + 120s;
          while (terminals == 0 &&
                 std::chrono::steady_clock::now() < deadline) {
            auto event = engine->poll(handle, 1s);
            if (!event.has_value()) {
              if (event.error().code() == StatusCode::timeout) {
                continue;
              }
              break;
            }
            if (std::holds_alternative<TokenEvent>(event.value())) {
              tokens += 1;
              continue;
            }
            terminals += 1;
            reason = std::get<TerminalEvent>(event.value()).reason();
          }
          CHECK(terminals == 1 && reason == EndReason::cancelled);
          CHECK(tokens == 0);
          cancel_after_prefill =
              terminals == 1 && reason == EndReason::cancelled && tokens == 0;
          handle.reset();
        }
      }
      CHECK(engine->shutdown(10s).has_value());
    }
  }

  // 6. Cancellation during decode with completion held.
  {
    RecordingFenceObserver observer;
    observer.set_on_fenced([&](std::size_t count) {
      if (count == 1) {
        edgellm::mlx_backend::fence_test_controls().arm(
            edgellm::mlx_backend::FenceTestControls::Fault::
                post_enqueue_barrier);
      }
    });
    ObserverScope scope(observer);
    auto engine = start_qwen_public_engine(root, kv, std::uint64_t{12} << 30);
    if (engine) {
      auto spec = RequestSpec::from(long_prompt, 2, SamplingOptions::greedy(),
                                    0, Deadline::max(), 2306);
      CHECK(spec.has_value());
      if (spec.has_value()) {
        auto submitted = engine->submit(std::move(spec).value());
        CHECK(submitted.has_value());
        if (submitted.has_value()) {
          RequestHandle handle = std::move(submitted).value();
          int terminals = 0;
          int tokens = 0;
          int post_terminal_tokens = 0;
          EndReason reason = EndReason::failed;
          bool cancelled_sent = false;
          const auto deadline = std::chrono::steady_clock::now() + 120s;
          while (terminals == 0 &&
                 std::chrono::steady_clock::now() < deadline) {
            if (!cancelled_sent &&
                edgellm::mlx_backend::fence_test_controls()
                    .wait_barrier_entered(std::chrono::milliseconds(100))) {
              engine->cancel(handle.id());
              edgellm::mlx_backend::fence_test_controls().release_barrier();
              cancelled_sent = true;
            }
            auto event = engine->poll(handle, 50ms);
            if (!event.has_value()) {
              if (event.error().code() == StatusCode::timeout) {
                continue;
              }
              break;
            }
            if (std::holds_alternative<TokenEvent>(event.value())) {
              if (terminals > 0) {
                post_terminal_tokens += 1;
              }
              tokens += 1;
              continue;
            }
            terminals += 1;
            reason = std::get<TerminalEvent>(event.value()).reason();
          }
          if (!cancelled_sent) {
            edgellm::mlx_backend::fence_test_controls().release_barrier();
          }
          CHECK(terminals == 1 && reason == EndReason::cancelled);
          CHECK(tokens == 1 && post_terminal_tokens == 0);
          cancel_during_decode = terminals == 1 &&
                                 reason == EndReason::cancelled &&
                                 tokens == 1 && post_terminal_tokens == 0;
          handle.reset();
        }
      }
      CHECK(engine->shutdown(10s).has_value());
    }
  }

  CHECK(dtype_mismatches == 0);
  CHECK(fenced_layers == static_cast<int>(expected_layers));
  const auto after = hash_tree(root);
  CHECK(before.has_value() && after.has_value() &&
        before.value() == after.value());

  std::printf("{\"case\":\"T-M2-06.mlx_dense\",\"model\":\"%s\","
              "\"lock\":\"%s\",\"kv\":\"%s\",\"fenced_layers\":%d,"
              "\"expected_layers\":%u,\"dtype_mismatches\":%d,"
              "\"growth_ok\":%s,\"budget_boundary_ok\":%s,"
              "\"cancel_after_prefill\":%s,\"cancel_during_decode\":%s}\n",
              model.name,
              model.dtype == ELLM_DTYPE_F16 ? "qwen2.5-1.5b-instruct-4bit"
                                            : "qwen3-4b",
              model.dtype == ELLM_DTYPE_F16 ? "fp16" : "bf16", fenced_layers,
              expected_layers, dtype_mismatches, growth_ok ? "true" : "false",
              budget_boundary_ok ? "true" : "false",
              cancel_after_prefill ? "true" : "false",
              cancel_during_decode ? "true" : "false");
}

} // namespace

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "load";
  bool any = false;
  for (const ModelCase &model : kCases) {
    const char *root = std::getenv(model.env);
    if (root == nullptr || *root == '\0') {
      std::fprintf(stderr, "T-M2-06.%s: %s=%s NOT_RUN (env unset)\n",
                   mode == "dense" ? "mlx_dense" : "mlx_load", model.name,
                   model.env);
      continue;
    }
    any = true;
    if (mode == "dense") {
      verify_dense_model(model, root);
    } else {
      verify_model(model, root);
    }
  }
  if (!any) {
    std::fprintf(stderr,
                 "T-M2-06.%s: NOT_RUN (no verified Qwen snapshot env)\n",
                 mode == "dense" ? "mlx_dense" : "mlx_load");
    return 77;
  }
  if (failures != 0) {
    std::fprintf(stderr, "T-M2-06.%s: %d failures\n",
                 mode == "dense" ? "mlx_dense" : "mlx_load", failures);
    return 1;
  }
  std::printf("T-M2-06.%s: pass\n", mode == "dense" ? "mlx_dense" : "mlx_load");
  return 0;
}

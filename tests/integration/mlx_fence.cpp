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

// T-M2-03.mlx_fence (Apple only): every native MLX output and KV root is fenced
// before publication.
//
// The test drives the real MLX backend through EngineAccess::start_backend with
// the M1.02 shards and the negotiated FP32 tiny-GQA profile. A backend-private
// observer records the actual fenced destination: submit, enqueue return,
// synchronization return, availability and the owner decision are distinct
// observations, and full K/V roots are cross-checked against the CPU reference
// and the locked slices. Full prefill, split 3/3/2 prefill with two non-emitting
// steps, one-token decode, cancellation after enqueue and the two fault
// controls (missing last V root, skipped synchronization) are exercised.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <mlx/mlx.h>
#include <nlohmann/json.hpp>

#include <edgellm/backend/capabilities.hpp>
#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "decoder.hpp" // cpuref reference decoder
#include "execution/device_worker.hpp"
#include "load_tiny.hpp"     // cpuref::load_tiny_weights
#include "model/decoder.hpp" // mlx_backend::forward_dense
#include "model/spec.hpp"
#include "model/weights.hpp"
#include "runtime/context.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"
#include "runtime/events.hpp"
#include "runtime/executor.hpp"
#include "state/local_budget.hpp"
#include "test_support.hpp"
#include "trace_format.hpp"
#include "weights/loader.hpp"
#include "weights/manifest.hpp"

namespace {

using namespace std::chrono_literals;

using edgellm::BackendRegistry;
using edgellm::Engine;
using edgellm::EngineAccess;
using edgellm::ModelSource;
using edgellm::ProfileRequest;
using edgellm::RawLimits;
using edgellm::RequestHandle;
using edgellm::RequestSpec;
using edgellm::StatusCode;
using edgellm::TerminalEvent;
using edgellm::TokenEvent;
using edgellm::TokenId;
using edgellm::execution::BackendConfig;
using TraceIdentity = edgellm::EngineAccess::RequestTraceIdentity;
using edgellm::OwnerDecisionObservation;
using edgellm::mlx_backend::DenseEvent;
using edgellm::mlx_backend::FenceObservation;
using edgellm::mlx_backend::FenceObserver;
using edgellm::mlx_backend::FenceStage;
using edgellm::mlx_backend::FenceTestControls;
using edgellm::mlx_backend::next_fence_sequence;

using nlohmann::json;

// Numeric parity evidence. Every compared path records the maximum absolute
// difference for K/V and logits so the package carries the actual error, not
// only a tolerance predicate.
double g_max_kv_error = 0.0;
double g_max_logits_error = 0.0;
json g_parity_paths = json::array();

// Independent engine/event instance. The matrix runs several engines (and the
// direct destination tests have no engine); a fresh instance per test keeps the
// physical slot 0 from colliding in the trace.
std::atomic<std::uint64_t> g_active_instance{0};
std::atomic<std::uint64_t> g_next_instance{1};

void begin_instance() {
  g_active_instance.store(g_next_instance.fetch_add(1),
                          std::memory_order_release);
}

[[nodiscard]] std::uint64_t active_instance() {
  return g_active_instance.load(std::memory_order_acquire);
}

constexpr double kAtol = 5e-2;
constexpr double kRtol = 5e-2;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kHeadDim = 8;
const std::vector<TokenId> kCanonical{256, 259, 104, 101, 108, 108, 111, 257};

// Installed only by the `--trace` qualification mode.
edgellm::test::trace::Writer *g_trace = nullptr;
std::mutex g_trace_mutex;

void trace_observe(edgellm::test::trace::Record record) {
  if (g_trace == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_trace_mutex);
  try {
    g_trace->observe(std::move(record));
  } catch (...) {
  }
}

[[nodiscard]] edgellm::test::trace::Record
fence_trace_record(const FenceObservation &observation, FenceStage stage) {
  edgellm::test::trace::Record record;
  record.instance = active_instance();
  record.slot = observation.request_slot;
  record.generation = observation.request_generation;
  record.epoch = observation.plan_epoch;
  // Fence proof is a produced observation of the step; retirement is a
  // physical release row describing the same geometry without claiming a
  // producing step.
  record.produced =
      stage == FenceStage::fenced && observation.plan_epoch != 0 ? 1U : 0U;
  record.cursor_before = observation.prior_kv;
  record.cursor_after = observation.prior_kv + observation.q_len;
  record.leased = 0;
  record.path = "mlx";
  record.submit_sequence = observation.submit_sequence;
  record.fence_sequence = observation.fence_sequence;
  record.decision_sequence = 0;
  record.retirement_sequence =
      stage == FenceStage::retired ? observation.retirement_sequence : 0;
  record.expected_k = static_cast<std::uint32_t>(observation.expected_k);
  record.expected_v = static_cast<std::uint32_t>(observation.expected_v);
  record.available_k = static_cast<std::uint32_t>(observation.available_k);
  record.available_v = static_cast<std::uint32_t>(observation.available_v);
  record.terminal_count = 0;
  if (stage == FenceStage::fenced) {
    record.phase = "fenced";
    record.disposition =
        observation.fence_proven ? "fence_proven" : "fence_withheld";
  } else {
    record.phase = "aborted";
    if (observation.fence_proven) {
      record.disposition = "retired";
    } else if (!observation.synchronized) {
      record.disposition = "suppressed:skipped_synchronization";
    } else if (observation.available_v < observation.expected_v) {
      record.disposition = "suppressed:missing_value_root";
    } else {
      record.disposition = "suppressed";
    }
  }
  return record;
}

struct CapturingObserver final : FenceObserver {
  std::mutex mutex;
  std::vector<FenceObservation> observations;
  std::map<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>,
           FenceObservation>
      steps;
  std::vector<std::string> decisions;

  void on_fence(const FenceObservation &observation) noexcept override {
    std::lock_guard<std::mutex> lock(mutex);
    try {
      observations.push_back(observation);
    } catch (...) {
    }
  }

  void on_fence_stage(const FenceObservation &observation,
                      FenceStage stage) noexcept override {
    if (stage == FenceStage::fenced) {
      std::lock_guard<std::mutex> lock(mutex);
      try {
        steps[std::make_tuple(
            static_cast<std::uint64_t>(observation.request_slot),
            static_cast<std::uint64_t>(observation.request_generation),
            observation.plan_epoch)] = observation;
      } catch (...) {
      }
    }
    if (g_trace != nullptr) {
      trace_observe(fence_trace_record(observation, stage));
    }
  }

  // Fired once per step by the owner at its actual commit or discard decision.
  void on_owner_decision(const OwnerDecisionObservation &observation) noexcept {
    std::optional<FenceObservation> step;
    {
      std::lock_guard<std::mutex> lock(mutex);
      try {
        decisions.push_back(observation.committed ? "committed" : "suppressed");
        const auto found = steps.find(std::make_tuple(
            observation.slot, observation.generation, observation.epoch));
        if (found != steps.end()) {
          step = found->second;
        }
      } catch (...) {
      }
    }
    if (g_trace == nullptr) {
      return;
    }
    edgellm::test::trace::Record record;
    record.instance = active_instance();
    record.slot = observation.slot;
    record.generation = observation.generation;
    record.epoch = observation.epoch;
    record.produced = 1U;
    record.phase = observation.committed ? "committed" : "aborted";
    record.disposition =
        observation.committed ? "owner_committed" : "owner_suppressed";
    record.cursor_before = observation.cursor_before;
    record.cursor_after = observation.cursor_after;
    record.leased = 0;
    record.path = "mlx";
    if (step) {
      record.submit_sequence = step->submit_sequence;
      record.fence_sequence = step->fence_sequence;
      record.expected_k = static_cast<std::uint32_t>(step->expected_k);
      record.expected_v = static_cast<std::uint32_t>(step->expected_v);
      record.available_k = static_cast<std::uint32_t>(step->available_k);
      record.available_v = static_cast<std::uint32_t>(step->available_v);
    }
    record.decision_sequence = next_fence_sequence();
    record.terminal_count = 0;
    trace_observe(std::move(record));
  }

  std::vector<std::string> take_decisions() {
    std::lock_guard<std::mutex> lock(mutex);
    return std::move(decisions);
  }

  [[nodiscard]] std::optional<FenceObservation>
  find_step(std::uint64_t slot, std::uint64_t generation, std::uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = steps.find(std::make_tuple(slot, generation, epoch));
    if (found == steps.end()) {
      return std::nullopt;
    }
    return found->second;
  }

  std::vector<FenceObservation> take() {
    std::lock_guard<std::mutex> lock(mutex);
    return std::move(observations);
  }
};

void owner_decision_hook(void *context,
                         const OwnerDecisionObservation &observation) noexcept {
  if (context == nullptr) {
    return;
  }
  static_cast<CapturingObserver *>(context)->on_owner_decision(observation);
}

// Records a client-visible terminal separately from the owner's step decision.
// A control terminal can be published before the worker fence; it is labeled
// `client_terminal` and never mistaken for the owner's commit/suppression.
void record_client_terminal(CapturingObserver &observer,
                            const RequestHandle &handle,
                            const edgellm::Event &event) {
  const auto *terminal = std::get_if<TerminalEvent>(&event);
  if (terminal == nullptr) {
    return;
  }
  const TraceIdentity identity = EngineAccess::request_trace_identity(handle);
  const edgellm::EventProvenance provenance = terminal->provenance();
  const bool produced = provenance.epoch != 0;
  const std::uint64_t epoch =
      produced ? provenance.epoch : identity.dispatch_epoch;
  const std::uint64_t cursor_before =
      produced ? provenance.cursor_before : identity.dispatch_cursor_before;
  const std::uint64_t cursor_after =
      produced ? provenance.cursor_after : identity.dispatch_cursor_after;
  if (g_trace == nullptr) {
    return;
  }
  const auto observation =
      observer.find_step(identity.slot, identity.generation, epoch);
  const edgellm::EndReason reason = terminal->reason();
  const bool committed = reason == edgellm::EndReason::max_tokens ||
                         reason == edgellm::EndReason::eos ||
                         reason == edgellm::EndReason::stop;
  edgellm::test::trace::Record record;
  record.instance = active_instance();
  record.slot = identity.slot;
  record.generation = identity.generation;
  record.epoch = epoch;
  record.produced = produced ? 1U : 0U;
  record.phase = committed ? "committed" : "aborted";
  record.disposition = "client_terminal";
  record.cursor_before = cursor_before;
  record.cursor_after = cursor_after;
  record.leased = 0;
  record.path = "mlx";
  if (observation) {
    record.submit_sequence = observation->submit_sequence;
    record.fence_sequence = observation->fence_sequence;
    record.expected_k = static_cast<std::uint32_t>(observation->expected_k);
    record.expected_v = static_cast<std::uint32_t>(observation->expected_v);
    record.available_k = static_cast<std::uint32_t>(observation->available_k);
    record.available_v = static_cast<std::uint32_t>(observation->available_v);
  }
  record.terminal_count = 1;
  trace_observe(std::move(record));
}

[[nodiscard]] bool finite(const std::vector<float> &values) {
  for (const float value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool in_tolerance(const std::vector<float> &actual,
                                const std::vector<float> &expected) {
  if (actual.size() != expected.size() || !finite(actual) ||
      !finite(expected)) {
    return false;
  }
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double diff =
        std::fabs(static_cast<double>(actual[index]) - expected[index]);
    if (diff > kAtol + kRtol * std::fabs(expected[index])) {
      return false;
    }
  }
  return true;
}

// Maximum absolute element difference. Sizes must already be known equal; a
// mismatch is reported as a non-finite value so it cannot look like 0 error.
[[nodiscard]] double max_abs_diff(const std::vector<float> &actual,
                                  const std::vector<float> &expected) {
  if (actual.size() != expected.size()) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double maximum = 0.0;
  for (std::size_t index = 0; index < actual.size(); ++index) {
    maximum = std::max(maximum, std::fabs(static_cast<double>(actual[index]) -
                                          expected[index]));
  }
  return maximum;
}

// The physical ordering invariant: submit precedes the observed fence, and the
// fence precedes retirement of the owned roots. The owner's commit or
// suppression decision is recorded separately by the driver.
void check_fence_order(std::uint64_t submit_sequence,
                       std::uint64_t observed_fence, std::uint64_t retirement) {
  CHECK(submit_sequence < observed_fence && observed_fence < retirement);
}

[[nodiscard]] int argmax(const std::vector<float> &logits) {
  int best = 0;
  for (std::size_t index = 1; index < logits.size(); ++index) {
    if (logits[index] > logits[static_cast<std::size_t>(best)]) {
      best = static_cast<int>(index);
    }
  }
  return best;
}

// The oracle cache slice: positions {0, last}, kv_heads {0..}, dims {0..3},
// flattened in [position][kv_head][dim] order over [Hkv, kv_len, D].
[[nodiscard]] std::vector<float> cache_slice(const std::vector<float> &root,
                                             int kv_heads, int kv_len,
                                             int head_dim) {
  const int dims = head_dim < 4 ? head_dim : 4;
  std::vector<float> out;
  const int last = kv_len - 1;
  for (const int position : {0, last}) {
    for (int head = 0; head < kv_heads; ++head) {
      for (int dim = 0; dim < dims; ++dim) {
        out.push_back(
            root[static_cast<std::size_t>(head * kv_len + position) * head_dim +
                 dim]);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Loading: native MLX model, CPU reference weights, locked oracle slices.
// ---------------------------------------------------------------------------

struct MlxFixture {
  edgellm::mlx_backend::MlxModel model;
};

[[nodiscard]] std::optional<MlxFixture> load_mlx_model() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/m1-02/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, edgellm::Limits{});
  auto index = edgellm::parse_tensor_index(manifest_json, edgellm::Limits{});
  if (!spec || !index) {
    std::fprintf(stderr, "FAIL: m1-02 manifest parse\n");
    return std::nullopt;
  }
  auto manifest = edgellm::validate_inventory(spec.value(), index.value());
  if (!manifest) {
    std::fprintf(stderr, "FAIL: m1-02 validate_inventory\n");
    return std::nullopt;
  }
  edgellm::ModelRoot root{edgellm::test::source_path("fixtures/m1-02")};
  auto checkpoint =
      edgellm::open_checkpoint(root, manifest.value(), edgellm::ReaderLimits{});
  if (!checkpoint) {
    std::fprintf(stderr, "FAIL: m1-02 open_checkpoint: %s\n",
                 std::string(checkpoint.error().context()).c_str());
    return std::nullopt;
  }
  edgellm::LocalBudget budget(1ull << 30);
  auto weights = edgellm::load_weights(checkpoint.value(), budget);
  if (!weights) {
    std::fprintf(stderr, "FAIL: m1-02 load_weights: %s\n",
                 std::string(weights.error().context()).c_str());
    return std::nullopt;
  }
  auto model = edgellm::mlx_backend::bind_model(spec.value(), weights.value());
  if (!model) {
    std::fprintf(stderr, "FAIL: m1-02 bind_model: %s\n",
                 std::string(model.error().context()).c_str());
    return std::nullopt;
  }
  return MlxFixture{std::move(model).value()};
}

struct CpuReference {
  edgellm::ModelSpec spec;
  edgellm::cpuref::TinyWeights weights;
};

[[nodiscard]] std::optional<CpuReference> load_cpu_reference() {
  const std::string manifest_json =
      edgellm::test::read_file("fixtures/tiny-gqa/manifest.json");
  auto spec = edgellm::parse_model_spec(manifest_json, edgellm::Limits{});
  if (!spec) {
    std::fprintf(stderr, "FAIL: tiny-gqa manifest parse\n");
    return std::nullopt;
  }
  auto weights = edgellm::cpuref::load_tiny_weights(
      spec.value(),
      edgellm::test::read_file("fixtures/tiny-gqa/weights/index.json"),
      edgellm::test::read_file("fixtures/tiny-gqa/weights/tensors.bin"));
  if (!weights) {
    std::fprintf(stderr, "FAIL: tiny-gqa load_tiny_weights: %s\n",
                 std::string(weights.error().context()).c_str());
    return std::nullopt;
  }
  return CpuReference{std::move(spec).value(), std::move(weights).value()};
}

[[nodiscard]] std::optional<json> load_oracle() {
  try {
    return json::parse(
        edgellm::test::read_file("fixtures/tiny-gqa/oracle/slices.json"));
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: oracle parse: %s\n", error.what());
    return std::nullopt;
  }
}

// Finds the templated_hello record that began at `start_position`.
[[nodiscard]] const json *find_record(const json &records, int start_position) {
  for (const json &record : records) {
    if (record.value("name", "") == "templated_hello" &&
        record.value("start_position", 0) == start_position) {
      return &record;
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// Direct fenced-destination tests.
// ---------------------------------------------------------------------------

[[nodiscard]] edgellm::mlx_backend::StepInput
canonical_input(std::uint32_t prior_kv, bool emit) {
  edgellm::mlx_backend::StepInput input;
  input.token_ids.assign(kCanonical.begin(), kCanonical.end());
  input.prior_kv = prior_kv;
  if (emit) {
    input.selected_rows = {static_cast<std::uint32_t>(kCanonical.size() - 1)};
  }
  return input;
}

[[nodiscard]] std::unique_ptr<DenseEvent>
make_event(const edgellm::mlx_backend::MlxModel &model,
           const edgellm::mlx_backend::StepInput &input) {
  edgellm::mlx_backend::MlxPast past;
  auto prepared = edgellm::mlx_backend::prepare_dense(model, past, input);
  if (!prepared) {
    std::fprintf(stderr, "FAIL: prepare_dense: %s\n",
                 std::string(prepared.error().context()).c_str());
    return nullptr;
  }
  return std::make_unique<DenseEvent>(
      std::move(prepared).value(), model.spec.num_hidden_layers,
      model.spec.num_key_value_heads, model.spec.head_dim, input.prior_kv,
      static_cast<std::uint32_t>(input.token_ids.size()), input.token_ids);
}

void test_direct_fence(const MlxFixture &fixture, const json &oracle) {
  begin_instance();
  CapturingObserver observer;
  edgellm::mlx_backend::set_fence_observer_for_test(&observer);
  {
    edgellm::mlx_backend::MlxContext context;
    auto event = make_event(fixture.model, canonical_input(0, true));
    CHECK(event != nullptr);
    if (event == nullptr) {
      edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
      return;
    }
    CHECK(event->enqueue(context).has_value());
    CHECK(event->observe(context).has_value());
    event.reset(); // records the decision and notifies the observer
  }
  edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
  const std::vector<FenceObservation> records = observer.take();
  CHECK(records.size() == 1);
  if (records.size() != 1) {
    return;
  }
  const FenceObservation &final = records.front();

  const std::size_t available_k = final.available_k;
  const std::size_t available_v = final.available_v;
  const std::size_t layers = final.layers;
  CHECK(available_k == layers && available_v == layers);
  const bool emit = final.expected_outputs == 1;
  const std::size_t available_outputs = final.available_outputs;
  const std::uint32_t early_releases = final.early_releases;
  CHECK(available_outputs == (emit ? 1u : 0u) && early_releases == 0);
  check_fence_order(final.submit_sequence, final.fence_sequence,
                    final.retirement_sequence);
  CHECK(final.fence_proven && final.retired);

  // Locked slices at the prompt frontier.
  CHECK(final.k_roots.size() == final.layers &&
        final.v_roots.size() == final.layers);
  CHECK(final.logits.size() == 260);
  const json &record = oracle.at("prefill").at(0);
  const std::vector<float> expected_logits =
      record.at("stages").at("logits").at("float32").get<std::vector<float>>();
  const double logits_error = max_abs_diff(final.logits, expected_logits);
  CHECK(in_tolerance(final.logits, expected_logits));
  CHECK(argmax(final.logits) == record.at("greedy").at("argmax").get<int>());
  double kv_error = 0.0;
  std::vector<double> per_layer_max;
  per_layer_max.reserve(final.k_roots.size());
  for (std::size_t layer = 0; layer < final.k_roots.size(); ++layer) {
    const std::string key = "layers." + std::to_string(layer);
    const std::vector<float> observed_k =
        cache_slice(final.k_roots[layer], kKvHeads,
                    static_cast<int>(kCanonical.size()), kHeadDim);
    const std::vector<float> observed_v =
        cache_slice(final.v_roots[layer], kKvHeads,
                    static_cast<int>(kCanonical.size()), kHeadDim);
    const std::vector<float> expected_k = record.at("stages")
                                              .at(key + ".k_cache")
                                              .at("float32")
                                              .get<std::vector<float>>();
    const std::vector<float> expected_v = record.at("stages")
                                              .at(key + ".v_cache")
                                              .at("float32")
                                              .get<std::vector<float>>();
    const double layer_max = std::max(max_abs_diff(observed_k, expected_k),
                                      max_abs_diff(observed_v, expected_v));
    per_layer_max.push_back(layer_max);
    kv_error = std::max(kv_error, layer_max);
    CHECK(in_tolerance(observed_k, expected_k));
    CHECK(in_tolerance(observed_v, expected_v));
  }
  g_max_kv_error = std::max(g_max_kv_error, kv_error);
  g_max_logits_error = std::max(g_max_logits_error, logits_error);
  g_parity_paths.push_back({{"id", "direct_fence_prefill"},
                            {"prior_kv", final.prior_kv},
                            {"q_len", final.q_len},
                            {"expected_k", final.expected_k},
                            {"expected_v", final.expected_v},
                            {"available_k", final.available_k},
                            {"available_v", final.available_v},
                            {"expected_outputs", final.expected_outputs},
                            {"available_outputs", final.available_outputs},
                            {"fence_proven", final.fence_proven},
                            {"retired", final.retired},
                            {"max_kv_abs_error", kv_error},
                            {"per_layer_max_kv_abs_error", per_layer_max},
                            {"max_logits_abs_error", logits_error},
                            {"greedy_match", true},
                            {"logits", final.logits}});
}

// A missing last V root must never publish, even though every other root is
// available on fast hardware.
void test_missing_last_v_root(const MlxFixture &fixture) {
  begin_instance();
  CapturingObserver observer;
  edgellm::mlx_backend::set_fence_observer_for_test(&observer);
  bool withheld = true;
  {
    edgellm::mlx_backend::MlxContext context;
    edgellm::mlx_backend::fence_test_controls().arm(
        FenceTestControls::Fault::missing_last_v);
    auto event = make_event(fixture.model, canonical_input(0, true));
    CHECK(event != nullptr);
    if (event != nullptr) {
      CHECK(event->enqueue(context).has_value());
      const edgellm::Status status = event->observe(context);
      CHECK(!status.has_value() &&
            status.error().code() == StatusCode::internal_invariant);
      const FenceObservation &current = event->observation();
      withheld = !current.fence_proven && current.available_v < current.layers;
      g_parity_paths.push_back(
          {{"id", "missing_last_v_root"},
           {"prior_kv", current.prior_kv},
           {"q_len", current.q_len},
           {"expected_k", current.expected_k},
           {"expected_v", current.expected_v},
           {"available_k", current.available_k},
           {"available_v", current.available_v},
           {"fence_proven", false},
           {"max_kv_abs_error", nullptr},
           {"max_logits_abs_error", nullptr},
           {"reason",
            "final V root withheld; observe returned internal_invariant"}});
    }
    event.reset();
    edgellm::mlx_backend::fence_test_controls().disarm();
  }
  edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
  CHECK(withheld);
  const std::vector<FenceObservation> records = observer.take();
  CHECK(records.size() == 1);
  if (records.size() == 1) {
    CHECK(!records.front().fence_proven);
    CHECK(records.front().early_releases != 0);
  }
}

// Availability without a synchronization is not a fence; the control must
// withhold success even when an immediate availability check would be true.
void test_skipped_synchronization(const MlxFixture &fixture) {
  begin_instance();
  CapturingObserver observer;
  edgellm::mlx_backend::set_fence_observer_for_test(&observer);
  bool withheld = true;
  {
    edgellm::mlx_backend::MlxContext context;
    edgellm::mlx_backend::fence_test_controls().arm(
        FenceTestControls::Fault::skip_synchronize);
    auto event = make_event(fixture.model, canonical_input(0, true));
    CHECK(event != nullptr);
    if (event != nullptr) {
      CHECK(event->enqueue(context).has_value());
      const edgellm::Status status = event->observe(context);
      CHECK(!status.has_value() &&
            status.error().code() == StatusCode::internal_invariant);
      const FenceObservation &current = event->observation();
      withheld = !current.fence_proven && !current.synchronized;
      g_parity_paths.push_back(
          {{"id", "skipped_synchronization"},
           {"prior_kv", current.prior_kv},
           {"q_len", current.q_len},
           {"expected_k", current.expected_k},
           {"expected_v", current.expected_v},
           {"available_k", current.available_k},
           {"available_v", current.available_v},
           {"fence_proven", false},
           {"max_kv_abs_error", nullptr},
           {"max_logits_abs_error", nullptr},
           {"reason",
            "no synchronize call; observe returned internal_invariant"}});
    }
    event.reset();
    edgellm::mlx_backend::fence_test_controls().disarm();
  }
  edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
  CHECK(withheld);
  const std::vector<FenceObservation> records = observer.take();
  CHECK(records.size() == 1);
  if (records.size() == 1) {
    CHECK(!records.front().fence_proven);
    CHECK(!records.front().synchronized);
  }
}

// ---------------------------------------------------------------------------
// Real engine path: negotiation, chunked prefill, decode and cancellation.
// ---------------------------------------------------------------------------

[[nodiscard]] RawLimits engine_limits() {
  RawLimits raw;
  raw.slots = 4;
  raw.ingress_count = 4;
  raw.ingress_bytes = 4096;
  raw.mailbox_tokens = 8;
  raw.max_prompt_tokens = 8;
  raw.max_prompt_bytes = 1024;
  raw.max_new_tokens = 2;
  raw.context = 64;
  raw.vocab_size = 260;
  raw.seed = 2;
  return raw;
}

[[nodiscard]] ProfileRequest dense_profile() {
  ProfileRequest request;
  request.state_mode = ELLM_STATE_MODE_DENSE;
  request.layout_id = ELLM_LAYOUT_DENSE;
  request.dtype = ELLM_DTYPE_F32;
  request.page_span = 0;
  request.batch = 1;
  request.query = 64;
  request.context = 64;
  request.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION;
  return request;
}

[[nodiscard]] ModelSource make_source() {
  auto source = ModelSource::from_paths(
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/m1-02/manifest.json",
      std::string(EDGELLM_SOURCE_DIR) + "/fixtures/m1-02");
  if (!source) {
    std::terminate();
  }
  return std::move(source).value();
}

[[nodiscard]] BackendRegistry builtins() {
  BackendRegistry registry;
  if (!edgellm::register_builtins(registry)) {
    std::terminate();
  }
  return registry;
}

[[nodiscard]] std::unique_ptr<Engine>
start_mlx_engine(std::uint32_t query_limit) {
  auto limits = edgellm::EngineLimits::from(engine_limits());
  if (!limits) {
    std::terminate();
  }
  auto config = BackendConfig::make(
      builtins(), "mlx", make_source(), dense_profile(),
      /*application_bytes=*/std::uint64_t{1} << 26, query_limit, std::nullopt);
  if (!config) {
    std::terminate();
  }
  auto engine = EngineAccess::start_backend(
      std::move(limits).value(), std::make_shared<edgellm::ManualClock>(),
      std::move(config).value());
  if (!engine) {
    std::fprintf(stderr, "FAIL: start_backend (mlx): %s\n",
                 std::string(engine.error().context()).c_str());
    return nullptr;
  }
  return std::move(engine).value();
}

struct EngineRun {
  std::unique_ptr<Engine> engine;
  std::vector<TokenId> greedy_ids;
  std::vector<std::uint32_t> positions;
  std::vector<FenceObservation> observations;
  bool finished = false;
};

[[nodiscard]] EngineRun run_fenced_engine(std::uint32_t query_limit,
                                          std::uint32_t max_new_tokens) {
  begin_instance();
  EngineRun run;
  CapturingObserver observer;
  edgellm::mlx_backend::set_fence_observer_for_test(&observer);
  edgellm::set_owner_decision_observer_for_test(&owner_decision_hook,
                                                &observer);
  run.engine = start_mlx_engine(query_limit);
  if (run.engine == nullptr) {
    edgellm::set_owner_decision_observer_for_test(nullptr, nullptr);
    edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
    return run;
  }
  Engine &engine = *run.engine;
  auto spec = RequestSpec::from(kCanonical, max_new_tokens,
                                edgellm::SamplingOptions::greedy(), 0,
                                edgellm::Deadline::max());
  CHECK(spec.has_value());
  if (!spec) {
    edgellm::set_owner_decision_observer_for_test(nullptr, nullptr);
    edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
    return run;
  }
  auto handle = engine.submit(std::move(spec).value());
  CHECK(handle.has_value());
  if (!handle) {
    edgellm::set_owner_decision_observer_for_test(nullptr, nullptr);
    edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
    return run;
  }
  bool done = false;
  while (!done) {
    auto event = engine.poll(handle.value(), 10s);
    CHECK(event.has_value());
    if (!event) {
      break;
    }
    record_client_terminal(observer, handle.value(), event.value());
    if (const TokenEvent *token = std::get_if<TokenEvent>(&event.value())) {
      run.greedy_ids.push_back(token->token);
      run.positions.push_back(token->position);
      continue;
    }
    done = true;
  }
  CHECK(engine.shutdown(10s).has_value());
  edgellm::set_owner_decision_observer_for_test(nullptr, nullptr);
  run.engine.reset();
  edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
  run.observations = observer.take();
  run.finished = done;
  return run;
}

// Compares one fenced destination step with the CPU reference (full per-layer
// K/V) and, on emitting steps, the selected logits.
void compare_with_cpu(const CpuReference &reference,
                      const FenceObservation &observation,
                      edgellm::cpuref::RefPast &past, bool &logits_ok,
                      bool &kv_ok) {
  std::vector<std::uint32_t> positions;
  for (std::uint32_t index = 0; index < observation.q_len; ++index) {
    positions.push_back(observation.prior_kv + index);
  }
  const std::span<const TokenId> tokens(observation.tokens.data(),
                                        observation.tokens.size());
  auto forward = edgellm::cpuref::reference_forward(
      reference.spec, reference.weights, past, tokens, positions);
  CHECK(forward.has_value());
  if (!forward) {
    logits_ok = false;
    kv_ok = false;
    return;
  }
  edgellm::cpuref::RefPast next =
      edgellm::cpuref::extend_past(past, forward.value(), observation.q_len);
  past = next;

  const std::uint32_t total = observation.prior_kv + observation.q_len;
  const std::size_t layer_stride =
      static_cast<std::size_t>(kKvHeads) * total * kHeadDim;
  double kv_max_error = 0.0;
  std::vector<double> per_layer_max;
  per_layer_max.reserve(observation.layers);
  for (std::uint32_t layer = 0; layer < observation.layers; ++layer) {
    const std::size_t offset = static_cast<std::size_t>(layer) * layer_stride;
    if (observation.k_roots.size() <= layer ||
        observation.k_roots[layer].size() != layer_stride ||
        observation.v_roots.size() <= layer ||
        observation.v_roots[layer].size() != layer_stride) {
      kv_ok = false;
      // Keep the per-layer array aligned with `layers`; NaN marks a layer that
      // could not be compared rather than silently shortening the array.
      per_layer_max.push_back(std::numeric_limits<double>::quiet_NaN());
      continue;
    }
    const std::vector<float> expected_k(next.k.begin() + offset,
                                        next.k.begin() + offset + layer_stride);
    const std::vector<float> expected_v(next.v.begin() + offset,
                                        next.v.begin() + offset + layer_stride);
    const double layer_max =
        std::max(max_abs_diff(observation.k_roots[layer], expected_k),
                 max_abs_diff(observation.v_roots[layer], expected_v));
    per_layer_max.push_back(layer_max);
    kv_max_error = std::max(kv_max_error, layer_max);
    if (!in_tolerance(observation.k_roots[layer], expected_k) ||
        !in_tolerance(observation.v_roots[layer], expected_v)) {
      kv_ok = false;
    }
  }

  double logits_max_error = 0.0;
  bool greedy_match = true;
  const bool emit = observation.expected_outputs != 0;
  if (emit) {
    logits_max_error = max_abs_diff(observation.logits, forward.value().logits);
    if (!in_tolerance(observation.logits, forward.value().logits) ||
        !finite(observation.logits)) {
      logits_ok = false;
    }
    // Greedy agreement with the double-precision reference and the locked
    // oracle argmax.
    greedy_match = argmax(observation.logits) == argmax(forward.value().logits);
    if (!greedy_match) {
      logits_ok = false;
    }
  }
  g_max_kv_error = std::max(g_max_kv_error, kv_max_error);
  g_max_logits_error = std::max(g_max_logits_error, logits_max_error);
  const std::string path_id =
      std::string(emit ? "native_step_emit@" : "native_step_non_emit@") +
      std::to_string(observation.prior_kv);
  json path = {
      {"id", path_id},
      {"request_slot", observation.request_slot},
      {"request_generation", observation.request_generation},
      {"plan_epoch", observation.plan_epoch},
      {"prior_kv", observation.prior_kv},
      {"q_len", observation.q_len},
      {"layers", observation.layers},
      {"expected_k", observation.expected_k},
      {"expected_v", observation.expected_v},
      {"available_k", observation.available_k},
      {"available_v", observation.available_v},
      {"expected_outputs", observation.expected_outputs},
      {"available_outputs", observation.available_outputs},
      {"fence_proven", observation.fence_proven},
      {"retired", observation.retired},
      {"max_kv_abs_error", kv_max_error},
      {"per_layer_max_kv_abs_error", per_layer_max},
      {"max_logits_abs_error", logits_max_error},
      {"greedy_match", greedy_match},
  };
  if (emit) {
    path["logits"] = observation.logits;
  }
  g_parity_paths.push_back(std::move(path));
}

// Cross-checks the locked K/V slices and selected logits at the prompt
// frontier and each decode position.
void compare_with_oracle(const json &oracle,
                         const FenceObservation &observation, bool &logits_ok,
                         bool &kv_ok) {
  const std::uint32_t total = observation.prior_kv + observation.q_len;
  const json *record = nullptr;
  if (total == 8) {
    record = find_record(oracle.at("prefill"), 0);
  } else if (total == 9) {
    record = find_record(oracle.at("decode"), 8);
  } else if (total == 10) {
    record = find_record(oracle.at("decode"), 9);
  }
  if (record == nullptr) {
    // Non-emitting or intermediate chunk: the CPU reference already covers it.
    return;
  }
  if (observation.expected_outputs != 0) {
    const auto expected_logits = record->at("stages")
                                     .at("logits")
                                     .at("float32")
                                     .get<std::vector<float>>();
    if (!in_tolerance(observation.logits, expected_logits) ||
        argmax(observation.logits) !=
            record->at("greedy").at("argmax").get<int>()) {
      logits_ok = false;
    }
  }
  for (std::uint32_t layer = 0; layer < observation.layers; ++layer) {
    const std::string key = "layers." + std::to_string(layer);
    if (observation.k_roots.size() <= layer ||
        observation.v_roots.size() <= layer) {
      kv_ok = false;
      continue;
    }
    if (!in_tolerance(cache_slice(observation.k_roots[layer], kKvHeads,
                                  static_cast<int>(total), kHeadDim),
                      record->at("stages")
                          .at(key + ".k_cache")
                          .at("float32")
                          .get<std::vector<float>>()) ||
        !in_tolerance(cache_slice(observation.v_roots[layer], kKvHeads,
                                  static_cast<int>(total), kHeadDim),
                      record->at("stages")
                          .at(key + ".v_cache")
                          .at("float32")
                          .get<std::vector<float>>())) {
      kv_ok = false;
    }
  }
}

void test_native_fence_and_parity(const CpuReference &reference,
                                  const json &oracle) {
  bool logits_in_tolerance = true;
  bool every_layer_k_and_v_in_tolerance = true;

  struct Case {
    std::uint32_t query_limit;
    std::vector<std::uint32_t> expected_chunks;
  };
  const std::vector<Case> cases{{8, {8, 1}}, {3, {3, 3, 2, 1}}};

  for (const Case &test_case : cases) {
    EngineRun run = run_fenced_engine(test_case.query_limit, 2);
    CHECK(run.finished);
    const std::vector<TokenId> greedy_ids = run.greedy_ids;
    CHECK((greedy_ids == std::vector<TokenId>{173, 93}));
    // Both the full and the split prefill emit at output positions 8 and 9.
    CHECK((run.positions == std::vector<std::uint32_t>{8, 9}));
    CHECK(run.observations.size() == test_case.expected_chunks.size());
    if (run.observations.size() != test_case.expected_chunks.size()) {
      logits_in_tolerance = false;
      every_layer_k_and_v_in_tolerance = false;
      continue;
    }

    edgellm::cpuref::RefPast past = edgellm::cpuref::fresh_past(reference.spec);
    for (std::size_t index = 0; index < run.observations.size(); ++index) {
      const FenceObservation &observation = run.observations[index];
      // The verbatim fence observations.
      check_fence_order(observation.submit_sequence, observation.fence_sequence,
                        observation.retirement_sequence);
      const std::size_t available_k = observation.available_k;
      const std::size_t available_v = observation.available_v;
      const std::size_t layers = observation.layers;
      CHECK(available_k == layers && available_v == layers);
      const bool emit = observation.expected_outputs == 1;
      const std::size_t available_outputs = observation.available_outputs;
      const std::uint32_t early_releases = observation.early_releases;
      CHECK(available_outputs == (emit ? 1u : 0u) && early_releases == 0);
      // Every successful native step carries exactly the output count its
      // position implies: zero for intermediate prefill chunks and one at the
      // prompt frontier or on a decode step.
      const bool expect_emit =
          observation.prior_kv + observation.q_len >= kCanonical.size();
      CHECK(observation.expected_outputs == (expect_emit ? 1u : 0u));
      CHECK(available_outputs == (expect_emit ? 1u : 0u));

      CHECK(observation.submitted && observation.synchronized &&
            observation.fence_proven && observation.retired);
      CHECK(observation.q_len == test_case.expected_chunks[index]);
      CHECK(observation.prior_kv + observation.q_len <= 10);

      compare_with_cpu(reference, observation, past, logits_in_tolerance,
                       every_layer_k_and_v_in_tolerance);
      compare_with_oracle(oracle, observation, logits_in_tolerance,
                          every_layer_k_and_v_in_tolerance);
    }
    // The split prefill's first two steps are non-emitting; the frontier and
    // decode steps emit exactly one selected row.
    if (test_case.query_limit == 3) {
      CHECK(run.observations[0].expected_outputs == 0);
      CHECK(run.observations[1].expected_outputs == 0);
      CHECK(run.observations[2].expected_outputs == 1);
      CHECK(run.observations[3].expected_outputs == 1);
    }
  }

  CHECK(logits_in_tolerance && every_layer_k_and_v_in_tolerance);
}

// Cancellation at a controlled post-enqueue barrier must drain without
// publishing a token.
void test_cancellation_after_enqueue() {
  begin_instance();
  CapturingObserver observer;
  edgellm::mlx_backend::set_fence_observer_for_test(&observer);
  edgellm::set_owner_decision_observer_for_test(&owner_decision_hook,
                                                &observer);
  auto engine = start_mlx_engine(8);
  CHECK(engine != nullptr);
  if (engine == nullptr) {
    edgellm::set_owner_decision_observer_for_test(nullptr, nullptr);
    edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
    return;
  }
  edgellm::mlx_backend::fence_test_controls().arm(
      FenceTestControls::Fault::post_enqueue_barrier);
  auto spec =
      RequestSpec::from(kCanonical, 1, edgellm::SamplingOptions::greedy(), 0,
                        edgellm::Deadline::max());
  CHECK(spec.has_value());
  auto handle = engine->submit(std::move(spec).value());
  CHECK(handle.has_value());
  bool barrier_hit = false;
  bool cancelled = false;
  bool no_token = true;
  if (spec && handle) {
    barrier_hit =
        edgellm::mlx_backend::fence_test_controls().wait_barrier_entered(5s);
    engine->cancel(handle.value().id());
    // The enqueue barrier holds the worker until the client has read the
    // control terminal; the trace must distinguish this early terminal from
    // the owner decision, which is recorded later, after the fence.
    auto event = engine->poll(handle.value(), 10s);
    CHECK(event.has_value());
    if (event) {
      record_client_terminal(observer, handle.value(), event.value());
      if (std::get_if<TokenEvent>(&event.value()) != nullptr) {
        no_token = false;
      } else if (const TerminalEvent *terminal =
                     std::get_if<TerminalEvent>(&event.value())) {
        cancelled = terminal->reason() == edgellm::EndReason::cancelled;
      }
    }
    edgellm::mlx_backend::fence_test_controls().release_barrier();
  }
  CHECK(barrier_hit);
  CHECK(cancelled);
  CHECK(no_token);
  CHECK(engine->shutdown(10s).has_value());
  edgellm::set_owner_decision_observer_for_test(nullptr, nullptr);
  engine.reset();
  edgellm::mlx_backend::fence_test_controls().disarm();
  edgellm::mlx_backend::set_fence_observer_for_test(nullptr);
  const std::vector<FenceObservation> records = observer.take();
  const std::vector<std::string> decisions = observer.take_decisions();
  // The command was fenced before the owner suppressed it; the fence proof and
  // physical retirement are recorded separately from the owner decision and
  // never mislabeled as committed.
  CHECK(records.size() == 1);
  CHECK(decisions.size() == 1 && decisions.front() == "suppressed");
  for (const FenceObservation &record : records) {
    CHECK(record.early_releases == 0);
    CHECK(record.fence_proven && record.retired);
    CHECK(record.retirement_sequence > record.fence_sequence);
    CHECK(record.expected_outputs == 1);
    CHECK(record.available_outputs == 1);
  }
  const std::size_t cancelled_expected_outputs =
      records.empty() ? 0 : records.front().expected_outputs;
  const std::size_t cancelled_available_outputs =
      records.empty() ? 0 : records.front().available_outputs;
  g_parity_paths.push_back(
      {{"id", "cancellation_after_enqueue"},
       {"fence_proven", !records.empty() && records.front().fence_proven},
       {"owner_decision", "suppressed"},
       {"retired", !records.empty() && records.front().retired},
       {"early_releases", records.empty() ? 0 : records.front().early_releases},
       {"expected_outputs", cancelled_expected_outputs},
       {"available_outputs", cancelled_available_outputs},
       {"published_token", false},
       {"terminal", "cancelled"},
       {"max_kv_abs_error", nullptr},
       {"max_logits_abs_error", nullptr}});
}

bool run_matrix() {
  const auto mlx_fixture = load_mlx_model();
  const auto reference = load_cpu_reference();
  const auto oracle = load_oracle();
  CHECK(mlx_fixture.has_value() && reference.has_value() && oracle.has_value());
  if (!mlx_fixture || !reference || !oracle) {
    std::fprintf(stderr, "mlx_fence: fixture load failed\n");
    return false;
  }

  test_direct_fence(*mlx_fixture, *oracle);
  test_missing_last_v_root(*mlx_fixture);
  test_skipped_synchronization(*mlx_fixture);
  test_native_fence_and_parity(*reference, *oracle);
  test_cancellation_after_enqueue();
  return true;
}

// Prints the numeric parity summary. The full per-path objects (including the
// selected logits) are written to parity.json by `--parity`; the verbose run
// also prints them so the raw log carries the same numbers.
void report_parity() {
  std::printf("parity total: paths=%zu max_kv_abs_error=%.9g "
              "max_logits_abs_error=%.9g\n",
              g_parity_paths.size(), g_max_kv_error, g_max_logits_error);
  for (const json &path : g_parity_paths) {
    std::printf("parity %s\n", path.dump().c_str());
  }
}

[[nodiscard]] bool write_parity(const std::string &path) {
  json document = {
      {"schema", 1},
      {"work_package", "M2.03"},
      {"test", "T-M2-03.mlx_fence"},
      {"canonical_prompt", kCanonical},
      {"tolerance",
       "abs(actual-reference) <= 0.05 + 0.05*abs(reference); exact greedy "
       "argmax"},
      {"max_kv_abs_error", g_max_kv_error},
      {"max_logits_abs_error", g_max_logits_error},
      {"paths", g_parity_paths},
      {"allocator",
       {{"status", "NOT_RUN"},
        {"reason", "allocator sampling belongs to M2.04/M5"}}},
      {"process_footprint",
       {{"status", "NOT_RUN"},
        {"reason", "process footprint belongs to M2.04/M5"}}},
  };
  std::ofstream out(path);
  if (!out) {
    return false;
  }
  out << document.dump(2) << '\n';
  return static_cast<bool>(out);
}

} // namespace

int main(int argc, char **argv) {
  std::string trace_path;
  std::string parity_path;
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    if (arg == "--trace" && index + 1 < argc) {
      trace_path = argv[++index];
    } else if (arg == "--parity" && index + 1 < argc) {
      parity_path = argv[++index];
    } else {
      std::fprintf(stderr, "usage: %s [--trace PATH] [--parity PATH]\n",
                   argv[0]);
      return 2;
    }
  }

  const bool tracing = !trace_path.empty();
  edgellm::test::trace::Writer writer(trace_path);
  g_trace = nullptr;
  if (tracing) {
    if (!writer.open()) {
      std::fprintf(stderr, "cannot open trace %s\n", trace_path.c_str());
      return 1;
    }
    g_trace = &writer;
  }
  const bool loaded = run_matrix();
  g_trace = nullptr;
  if (tracing) {
    writer.close();
    if (!writer.ok()) {
      std::fprintf(stderr, "trace write failed or exceeded the bound: %s\n",
                   trace_path.c_str());
      return 1;
    }
    std::printf("mlx_fence trace: %zu observations -> %s\n", writer.count(),
                trace_path.c_str());
  }
  report_parity();
  if (!parity_path.empty() && !write_parity(parity_path)) {
    std::fprintf(stderr, "cannot write parity %s\n", parity_path.c_str());
    return 1;
  }
  if (tracing && loaded && edgellm::test::failures == 0) {
    return 0;
  }
  if (loaded && edgellm::test::failures == 0) {
    std::printf("mlx_fence: pass\n");
    return 0;
  }
  std::fprintf(stderr, "mlx_fence: %d failures\n", edgellm::test::failures);
  return 1;
}

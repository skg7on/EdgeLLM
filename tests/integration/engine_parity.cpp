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

// T-M2-06.api: the public embedding API binds one verified model to the
// owner, device worker and ledger. The public header alone drives tiny CPU
// generation to the fixed M1 transcript and exercises ordered rejection of
// invalid configuration, failed load retries, unknown backends, wrong KV
// precision, insufficient grants and shutdown before load.

#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include "test_support.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace edgellm;

constexpr std::uint64_t kBudget = std::uint64_t{64} << 20;

std::string tiny_root() { return test::source_path("fixtures/tiny-gqa"); }

struct Transcript {
  std::vector<TokenId> ids;
  std::vector<std::uint32_t> positions;
  int terminal_count = 0;
  EndReason reason = EndReason::failed;
  StatusCode terminal_status = StatusCode::ok;
};

Transcript drain_transcript(Engine &engine, RequestHandle &handle) {
  Transcript transcript;
  while (true) {
    auto event = engine.poll(handle, std::chrono::seconds(10));
    if (!event) {
      CHECK(event.error().code() != StatusCode::timeout);
      break;
    }
    if (auto *token = std::get_if<TokenEvent>(&event.value())) {
      transcript.ids.push_back(token->token);
      transcript.positions.push_back(token->position);
      continue;
    }
    const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
    transcript.terminal_count += 1;
    transcript.reason = terminal.reason();
    transcript.terminal_status = terminal.status();
    break;
  }
  return transcript;
}

std::unique_ptr<Engine> create_engine(const char *backend,
                                      std::uint64_t budget = kBudget) {
  auto config = EngineConfig::from(backend, budget);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return nullptr;
  }
  auto created = Engine::create(std::move(config).value());
  CHECK(created.has_value());
  if (!created.has_value()) {
    return nullptr;
  }
  return std::move(created).value();
}

bool load_tiny(Engine &engine, KvPrecision kv = KvPrecision::fp32,
               std::optional<ModelHandle> *out = nullptr) {
  auto config = ModelConfig::from(tiny_root(), kv);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return false;
  }
  auto loaded = engine.load_model(std::move(config).value());
  if (!loaded.has_value()) {
    return false;
  }
  if (out != nullptr) {
    *out = std::move(loaded).value();
  }
  return true;
}

void test_tiny_public_engine() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  std::optional<ModelHandle> loaded_binding;
  CHECK(load_tiny(*engine, KvPrecision::fp32, &loaded_binding));
  CHECK(loaded_binding.has_value());
  if (!loaded_binding.has_value()) {
    return;
  }
  const ModelHandle &binding = *loaded_binding;
  CHECK(binding.backend_id() == "cpu_ref" && binding.max_context() == 64);
  CHECK(binding.lock_id() == "tiny-gqa");
  CHECK(binding.kv() == KvPrecision::fp32 && binding.max_batch() == 1);
  CHECK(binding.max_query() == 64);

  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max());
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return;
  }
  auto submitted = engine->submit(std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  const Transcript transcript = drain_transcript(*engine, handle);
  const std::vector<TokenId> ids = transcript.ids;
  const std::vector<std::uint32_t> positions = transcript.positions;
  const int terminal_count = transcript.terminal_count;
  const EndReason reason = transcript.reason;

  CHECK((ids == std::vector<TokenId>{153, 237}));
  CHECK((positions == std::vector<std::uint32_t>{3, 4}));
  CHECK(terminal_count == 1 && reason == EndReason::max_tokens);
  CHECK(transcript.terminal_status == StatusCode::ok);

  // The stream is exhausted after its terminal; a further poll is rejected
  // rather than replaying the terminal.
  auto exhausted = engine->poll(handle, std::chrono::milliseconds(0));
  CHECK(!exhausted.has_value());
  if (!exhausted.has_value()) {
    CHECK(exhausted.error().code() == StatusCode::invalid_argument);
  }

  CHECK(engine->shutdown(std::chrono::seconds(10)).has_value());
}

void test_zero_budget_and_empty_inputs() {
  auto zero = EngineConfig::from("cpu_ref", 0);
  CHECK(!zero.has_value());
  if (!zero.has_value()) {
    CHECK(zero.error().code() == StatusCode::invalid_argument);
  }
  auto empty_backend = EngineConfig::from("", kBudget);
  CHECK(!empty_backend.has_value());
  if (!empty_backend.has_value()) {
    CHECK(empty_backend.error().code() == StatusCode::invalid_argument);
  }
  auto empty_root = ModelConfig::from("", KvPrecision::fp32);
  CHECK(!empty_root.has_value());
  if (!empty_root.has_value()) {
    CHECK(empty_root.error().code() == StatusCode::invalid_argument);
  }
}

void test_submit_before_load() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max());
  CHECK(spec.has_value());
  if (spec.has_value()) {
    auto rejected = engine->submit(std::move(spec).value());
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
  }
  CHECK(engine->shutdown(std::chrono::seconds(5)).has_value());
}

void test_failed_load_then_valid_retry() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  auto missing = ModelConfig::from(test::source_path("fixtures/does-not-exist"),
                                   KvPrecision::fp32);
  CHECK(missing.has_value());
  if (!missing.has_value()) {
    return;
  }
  auto failed = engine->load_model(std::move(missing).value());
  CHECK(!failed.has_value());
  if (!failed.has_value()) {
    CHECK(failed.error().code() == StatusCode::io_error);
  }

  // A failed load leaves the engine unloaded and retryable.
  CHECK(load_tiny(*engine));
  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max());
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return;
  }
  auto submitted = engine->submit(std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  const Transcript transcript = drain_transcript(*engine, handle);
  CHECK((transcript.ids == std::vector<TokenId>{153, 237}));
  CHECK(transcript.terminal_count == 1 &&
        transcript.reason == EndReason::max_tokens);
  CHECK(engine->shutdown(std::chrono::seconds(10)).has_value());
}

void test_second_load_rejected() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  CHECK(load_tiny(*engine));
  auto config = ModelConfig::from(tiny_root(), KvPrecision::fp32);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return;
  }
  auto second = engine->load_model(std::move(config).value());
  CHECK(!second.has_value());
  if (!second.has_value()) {
    CHECK(second.error().code() == StatusCode::invalid_argument);
  }
  CHECK(engine->shutdown(std::chrono::seconds(10)).has_value());
}

void test_out_of_range_ids() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  CHECK(load_tiny(*engine));
  auto negative =
      RequestSpec::from({-1}, 1, SamplingOptions::greedy(), 0, Deadline::max());
  CHECK(!negative.has_value());
  if (!negative.has_value()) {
    CHECK(negative.error().code() == StatusCode::invalid_argument);
  }
  auto spec = RequestSpec::from({260}, 1, SamplingOptions::greedy(), 0,
                                Deadline::max());
  CHECK(spec.has_value());
  if (spec.has_value()) {
    auto rejected = engine->submit(std::move(spec).value());
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
  }
  CHECK(engine->shutdown(std::chrono::seconds(10)).has_value());
}

void test_unknown_backend() {
  auto config = EngineConfig::from("no_such_backend", kBudget);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return;
  }
  auto engine = Engine::create(std::move(config).value());
  CHECK(!engine.has_value());
  if (!engine.has_value()) {
    CHECK(engine.error().code() == StatusCode::unsupported_capability);
  }
}

void test_wrong_dtype() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  auto fp16 = ModelConfig::from(tiny_root(), KvPrecision::fp16);
  CHECK(fp16.has_value());
  if (fp16.has_value()) {
    auto rejected = engine->load_model(std::move(fp16).value());
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::unsupported_capability);
    }
  }
  auto bf16 = ModelConfig::from(tiny_root(), KvPrecision::bf16);
  CHECK(bf16.has_value());
  if (bf16.has_value()) {
    auto rejected = engine->load_model(std::move(bf16).value());
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::unsupported_capability);
    }
  }
  // The rejected tuple leaves the engine unloaded; the verified one succeeds.
  std::optional<ModelHandle> binding;
  CHECK(load_tiny(*engine, KvPrecision::fp32, &binding));
  CHECK(binding.has_value() && binding->kv() == KvPrecision::fp32);
  CHECK(engine->shutdown(std::chrono::seconds(10)).has_value());
}

void test_insufficient_grant() {
  auto engine = create_engine("cpu_ref", 1);
  if (!engine) {
    return;
  }
  auto config = ModelConfig::from(tiny_root(), KvPrecision::fp32);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return;
  }
  auto failed = engine->load_model(std::move(config).value());
  CHECK(!failed.has_value());
  if (!failed.has_value()) {
    CHECK(failed.error().code() == StatusCode::resource_exhausted);
  }
  CHECK(engine->shutdown(std::chrono::seconds(5)).has_value());
}

void test_shutdown_before_load() {
  auto engine = create_engine("cpu_ref");
  if (!engine) {
    return;
  }
  CHECK(engine->shutdown(std::chrono::milliseconds(0)).has_value());
  auto config = ModelConfig::from(tiny_root(), KvPrecision::fp32);
  CHECK(config.has_value());
  if (config.has_value()) {
    auto rejected = engine->load_model(std::move(config).value());
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
  }
  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max());
  CHECK(spec.has_value());
  if (spec.has_value()) {
    auto rejected = engine->submit(std::move(spec).value());
    CHECK(!rejected.has_value());
    if (!rejected.has_value()) {
      CHECK(rejected.error().code() == StatusCode::invalid_argument);
    }
  }
}

void test_explicit_mock() {
  auto engine = create_engine("mock");
  if (!engine) {
    return;
  }
  std::optional<ModelHandle> loaded_binding;
  CHECK(load_tiny(*engine, KvPrecision::fp32, &loaded_binding));
  CHECK(loaded_binding.has_value());
  if (!loaded_binding.has_value()) {
    return;
  }
  const ModelHandle &binding = *loaded_binding;
  CHECK(binding.backend_id() == "mock");
  CHECK(binding.lock_id() == "tiny-gqa");
  CHECK(binding.max_context() == 64);
  CHECK(binding.kv() == KvPrecision::fp32 && binding.max_batch() == 1);
  auto spec = RequestSpec::from({1, 2, 3}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max());
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return;
  }
  auto submitted = engine->submit(std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  const Transcript transcript = drain_transcript(*engine, handle);
  CHECK((transcript.ids == std::vector<TokenId>{4, 5}));
  CHECK((transcript.positions == std::vector<std::uint32_t>{3, 4}));
  CHECK(transcript.terminal_count == 1 &&
        transcript.reason == EndReason::max_tokens);
  CHECK(engine->shutdown(std::chrono::seconds(10)).has_value());
}

} // namespace

int main() {
  test_tiny_public_engine();
  test_zero_budget_and_empty_inputs();
  test_submit_before_load();
  test_failed_load_then_valid_retry();
  test_second_load_rejected();
  test_out_of_range_ids();
  test_unknown_backend();
  test_wrong_dtype();
  test_insufficient_grant();
  test_shutdown_before_load();
  test_explicit_mock();
  if (test::failures != 0) {
    return 1;
  }
  return 0;
}

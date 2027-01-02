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

#include <edgellm/backend/registry.hpp>
#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include "engine_generation.hpp"
#include "generation.hpp"
#include "runtime/engine_internal.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace edgellm;
using namespace edgellm::cli;
using namespace std::chrono_literals;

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

// ---------------------------------------------------------------------------
// T-M2-06.stream: engine-backed streaming, stop-decision handoff and EOS.
// ---------------------------------------------------------------------------

using namespace std::chrono_literals;

struct TokenScriptState {
  std::mutex mutex;
  std::vector<TokenId> tokens;
  std::size_t index = 0;

  void reset(std::vector<TokenId> values) {
    std::lock_guard<std::mutex> lock(mutex);
    tokens = std::move(values);
    index = 0;
  }
};

TokenScriptState g_token_script;
ellm_backend_api g_script_original_api{};

ellm_status
scripted_read_selection(const ellm_read_selection_desc *desc) noexcept {
  const ellm_status status = g_script_original_api.read_selection(desc);
  if (status != ELLM_STATUS_OK || desc == nullptr ||
      desc->selection_mode != ELLM_SELECTION_LOGITS ||
      desc->logits == nullptr || desc->written_out == nullptr ||
      *desc->written_out == 0) {
    return status;
  }
  std::lock_guard<std::mutex> lock(g_token_script.mutex);
  if (g_token_script.tokens.empty()) {
    return status;
  }
  const std::size_t pick =
      std::min(g_token_script.index, g_token_script.tokens.size() - 1);
  const TokenId token = g_token_script.tokens[pick];
  g_token_script.index += 1;
  for (std::uint64_t index = 0; index < *desc->written_out; ++index) {
    desc->logits[index] = 0.0f;
  }
  if (token >= 0 && static_cast<std::uint64_t>(token) < *desc->written_out) {
    desc->logits[token] = 1.0f;
  }
  return status;
}

Result<void> register_token_scripted_builtins(BackendRegistry &registry) {
  BackendRegistry base;
  if (auto registered = register_builtins(base); !registered) {
    return registered;
  }
  auto found = base.find("mock");
  if (!found) {
    return fail<void>(found.error());
  }
  g_script_original_api = found.value().api;
  ellm_backend_api api = g_script_original_api;
  api.read_selection = &scripted_read_selection;
  BackendDescriptor descriptor;
  descriptor.id = "mock";
  descriptor.device = found.value().device;
  descriptor.api = api;
  return registry.add(std::move(descriptor));
}

class TokenScriptScope {
public:
  explicit TokenScriptScope(std::vector<TokenId> tokens) {
    g_token_script.reset(std::move(tokens));
    EngineAccess::set_builtin_registrar_for_test(
        &register_token_scripted_builtins);
  }
  TokenScriptScope(const TokenScriptScope &) = delete;
  TokenScriptScope &operator=(const TokenScriptScope &) = delete;
  ~TokenScriptScope() { EngineAccess::set_builtin_registrar_for_test(nullptr); }
};

std::unique_ptr<Engine> make_stream_engine() {
  auto config = EngineConfig::from("mock", kBudget);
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
  auto model = ModelConfig::from(tiny_root(), KvPrecision::fp32);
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

Result<GenerationRun>
run_scripted_generation(std::vector<TokenId> script, std::uint32_t cap,
                        std::vector<std::string> stops,
                        std::map<TokenId, std::string> pieces, bool render_text,
                        RenderPolicy policy, std::ostream &out) {
  TokenScriptScope scope(script);
  std::unique_ptr<Engine> engine = make_stream_engine();
  if (!engine) {
    return fail<GenerationRun>(
        Error(StatusCode::internal_invariant, "stream: engine create"));
  }
  PieceDecoder decode =
      [pieces = std::move(pieces)](TokenId id) -> Result<std::string> {
    const auto found = pieces.find(id);
    if (found == pieces.end()) {
      return fail<std::string>(
          Error(StatusCode::invalid_argument, "stream: no piece"));
    }
    return ok(found->second);
  };
  auto renderer_result = OutputRenderer::create(
      out, render_text, std::move(stops), std::move(decode), policy);
  if (!renderer_result) {
    (void)engine->shutdown(5s);
    return fail<GenerationRun>(renderer_result.error());
  }
  auto spec = RequestSpec::from({1, 2, 3}, cap, SamplingOptions::greedy(), 0,
                                Deadline::max(), 2306);
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    (void)engine->shutdown(5s);
    return fail<GenerationRun>(spec.error());
  }
  auto run =
      run_engine_generation(*engine, std::move(spec).value(),
                            renderer_result.value(), [] { return false; });
  CHECK(engine->shutdown(5s).has_value());
  return run;
}

void test_stream_reader_stop_at_cap() {
  TokenScriptScope scope({4, 4, 5, 6, 7, 8});
  std::unique_ptr<Engine> engine = make_stream_engine();
  if (!engine) {
    return;
  }
  auto spec = RequestSpec::from({1, 2, 3}, 5, SamplingOptions::greedy(), 0,
                                Deadline::max(), 2306);
  CHECK(spec.has_value());
  if (!spec.has_value()) {
    return;
  }
  auto submitted =
      EngineAccess::submit_stream(*engine, std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    return;
  }
  RequestHandle handle = std::move(submitted).value();

  std::vector<TokenId> ids;
  std::vector<std::uint32_t> positions;
  bool stale_ack_accepted = false;
  bool duplicate_ack_accepted = false;
  for (int index = 0; index < 5; ++index) {
    auto event = engine->poll(handle, 5s);
    CHECK(event.has_value());
    if (!event.has_value() ||
        !std::holds_alternative<TokenEvent>(event.value())) {
      return;
    }
    const TokenEvent &token = std::get<TokenEvent>(event.value());
    ids.push_back(token.token);
    positions.push_back(token.position);

    // Hold the acknowledgment across several owner turns: no further forward
    // may be dispatched and no terminal may be published.
    for (int turn = 0; turn < 3; ++turn) {
      (void)EngineAccess::wait_owner_idle(*engine, 5s);
      std::this_thread::sleep_for(10ms);
      const EngineAccess::ExecutionSummary summary =
          EngineAccess::execution_summary(*engine);
      CHECK(summary.dispatches == static_cast<std::uint64_t>(index + 1));
      CHECK(summary.dispatches_while_unacknowledged == 0);
      auto extra = engine->poll(handle, 1ms);
      CHECK(!extra.has_value());
      if (!extra.has_value()) {
        CHECK(extra.error().code() == StatusCode::timeout);
      }
    }

    if (index == 1) {
      auto stale = EngineAccess::acknowledge(
          *engine, handle, token.provenance.epoch + 100, false);
      CHECK(!stale.has_value());
      stale_ack_accepted = stale.has_value();
      CHECK(stale_ack_accepted == false);
    }

    if (index < 4) {
      auto ack = EngineAccess::acknowledge(*engine, handle,
                                           token.provenance.epoch, false);
      CHECK(ack.has_value());
    } else {
      // Output cap: the max_tokens terminal is deferred until the matching
      // acknowledgment decides the stop.
      auto held = engine->poll(handle, 50ms);
      CHECK(!held.has_value());
      if (!held.has_value()) {
        CHECK(held.error().code() == StatusCode::timeout);
      }
      auto ack = EngineAccess::acknowledge(*engine, handle,
                                           token.provenance.epoch, true);
      CHECK(ack.has_value());
      auto duplicate = EngineAccess::acknowledge(*engine, handle,
                                                 token.provenance.epoch, true);
      CHECK(!duplicate.has_value());
      duplicate_ack_accepted = duplicate.has_value();
      CHECK(duplicate_ack_accepted == false);
    }
  }

  int terminal_count = 0;
  int post_terminal_token = 0;
  EndReason reason = EndReason::failed;
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (terminal_count == 0 && std::chrono::steady_clock::now() < deadline) {
    auto event = engine->poll(handle, 1s);
    if (!event.has_value()) {
      if (event.error().code() == StatusCode::timeout) {
        continue;
      }
      break;
    }
    if (std::holds_alternative<TokenEvent>(event.value())) {
      post_terminal_token += 1;
      continue;
    }
    terminal_count += 1;
    reason = std::get<TerminalEvent>(event.value()).reason();
  }
  auto after = engine->poll(handle, 0ms);
  if (after.has_value()) {
    if (std::holds_alternative<TokenEvent>(after.value())) {
      post_terminal_token += 1;
    } else {
      terminal_count += 1;
    }
  } else {
    CHECK(after.error().code() == StatusCode::invalid_argument);
  }
  handle.reset();

  const EngineAccess::ExecutionSummary summary =
      EngineAccess::execution_summary(*engine);
  const int forward_calls = static_cast<int>(summary.dispatches);
  const int emitted = static_cast<int>(ids.size());
  const std::uint32_t next_position =
      positions.empty() ? 3 : positions.back() + 1;
  const std::set<std::uint32_t> unique_positions(positions.begin(),
                                                 positions.end());

  CHECK((ids == std::vector<TokenId>{4, 4, 5, 6, 7}));
  CHECK((positions == std::vector<std::uint32_t>{3, 4, 5, 6, 7}));
  CHECK(unique_positions.size() == positions.size());
  CHECK(summary.dispatches_while_unacknowledged == 0);
  CHECK(terminal_count == 1 && reason == EndReason::stop);
  CHECK(forward_calls == 5 && emitted == 5 && next_position == 3 + 5);
  CHECK(!duplicate_ack_accepted && !stale_ack_accepted &&
        post_terminal_token == 0);
  CHECK(summary.fenced_epochs == 5 && summary.committed_epochs == 5);
  CHECK(summary.terminal_count == 1 &&
        summary.terminal_reason == EndReason::stop);
  CHECK(engine->shutdown(5s).has_value());
}

void test_stream_stop_rendering() {
  {
    // Split stop across two token pieces: the stop completes before the
    // third token is ever forwarded.
    std::ostringstream out;
    auto run = run_scripted_generation({4, 5, 6}, 5, {"bc"},
                                       {{4, "ab"}, {5, "c"}, {6, "d"}}, true,
                                       RenderPolicy::raw_token_bytes, out);
    CHECK(run.has_value());
    if (run.has_value()) {
      CHECK(run.value().reason == FinishReason::stop);
      CHECK(run.value().generated_ids.size() == 2);
      CHECK(run.value().forward_calls == 2);
      CHECK(out.str() == "a");
    }
  }
  {
    // A stop prefix at EOF is flushed by finalization and is not a stop.
    std::ostringstream out;
    auto run =
        run_scripted_generation({4, 5}, 2, {"abc"}, {{4, "a"}, {5, "b"}}, true,
                                RenderPolicy::raw_token_bytes, out);
    CHECK(run.has_value());
    if (run.has_value()) {
      CHECK(run.value().reason == FinishReason::max_tokens);
      CHECK(run.value().generated_ids.size() == 2);
      CHECK(run.value().forward_calls == 2);
      CHECK(out.str() == "ab");
    }
  }
  {
    // Finalization-only stop: the pending incomplete UTF-8 byte completes as
    // U+FFFD during finish() at the cap, completing the stop string. The
    // completed stop beats the output length.
    std::ostringstream out;
    const std::string replacement = "\xEF\xBF\xBD";
    auto run = run_scripted_generation(
        {4}, 1, {replacement}, {{4, std::string("\xE2")}}, true,
        RenderPolicy::qwen_locked_detokenizer, out);
    CHECK(run.has_value());
    if (run.has_value()) {
      CHECK(run.value().reason == FinishReason::stop);
      CHECK(run.value().generated_ids.size() == 1);
      CHECK(run.value().forward_calls == 1);
      CHECK(out.str().empty());
    }
  }
  {
    // Failed stdout: the renderer error cancels the request, suppresses
    // further output, consumes the single terminal and still drains.
    class FailingBuf : public std::streambuf {
    protected:
      int overflow(int) override { return traits_type::eof(); }
    };
    FailingBuf buffer;
    std::ostream failing(&buffer);
    auto run = run_scripted_generation({4, 5, 6}, 5, {"zz"},
                                       {{4, "a"}, {5, "b"}, {6, "c"}}, true,
                                       RenderPolicy::raw_token_bytes, failing);
    CHECK(!run.has_value());
    if (!run.has_value()) {
      CHECK(run.error().code() == StatusCode::io_error);
    }
  }
  {
    // Zero output: one max_tokens terminal, zero forwards, no output.
    TokenScriptScope scope({4, 5});
    std::unique_ptr<Engine> engine = make_stream_engine();
    if (!engine) {
      return;
    }
    std::ostringstream out;
    auto renderer = OutputRenderer::create(
        out, true, {"x"}, [](TokenId) { return ok(std::string("a")); });
    CHECK(renderer.has_value());
    if (!renderer.has_value()) {
      return;
    }
    auto spec = RequestSpec::from({1, 2, 3}, 0, SamplingOptions::greedy(), 0,
                                  Deadline::max(), 2306);
    CHECK(spec.has_value());
    auto run = run_engine_generation(*engine, std::move(spec).value(),
                                     renderer.value(), [] { return false; });
    CHECK(run.has_value());
    if (run.has_value()) {
      CHECK(run.value().reason == FinishReason::max_tokens);
      CHECK(run.value().generated_ids.empty());
      CHECK(run.value().forward_calls == 0);
    }
    CHECK(out.str().empty());
    const EngineAccess::ExecutionSummary summary =
        EngineAccess::execution_summary(*engine);
    CHECK(summary.dispatches == 0 && summary.terminal_count == 1 &&
          summary.terminal_reason == EndReason::max_tokens);
    CHECK(engine->shutdown(5s).has_value());
  }
  {
    // Cancelled reader: cancellation while a stream token awaits its decision
    // publishes exactly the cancelled terminal and leaves no later token.
    TokenScriptScope scope({4, 5, 6, 7, 8});
    std::unique_ptr<Engine> engine = make_stream_engine();
    if (!engine) {
      return;
    }
    auto spec = RequestSpec::from({1, 2, 3}, 5, SamplingOptions::greedy(), 0,
                                  Deadline::max(), 2306);
    CHECK(spec.has_value());
    auto submitted =
        EngineAccess::submit_stream(*engine, std::move(spec).value());
    CHECK(submitted.has_value());
    if (!submitted.has_value()) {
      return;
    }
    RequestHandle handle = std::move(submitted).value();
    auto first = engine->poll(handle, 5s);
    CHECK(first.has_value() &&
          std::holds_alternative<TokenEvent>(first.value()));
    if (!first.has_value() ||
        !std::holds_alternative<TokenEvent>(first.value())) {
      return;
    }
    const std::uint64_t epoch =
        std::get<TokenEvent>(first.value()).provenance.epoch;
    engine->cancel(handle.id());
    int terminal_count = 0;
    int tokens = 1;
    int post_terminal_tokens = 0;
    EndReason reason = EndReason::failed;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (terminal_count == 0 && std::chrono::steady_clock::now() < deadline) {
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
      terminal_count += 1;
      reason = std::get<TerminalEvent>(event.value()).reason();
    }
    auto after = engine->poll(handle, 0ms);
    if (after.has_value() &&
        std::holds_alternative<TokenEvent>(after.value())) {
      post_terminal_tokens += 1;
    }
    auto stale = EngineAccess::acknowledge(*engine, handle, epoch, false);
    CHECK(!stale.has_value());
    handle.reset();
    CHECK(terminal_count == 1 && reason == EndReason::cancelled);
    CHECK(tokens == 1 && post_terminal_tokens == 0);
    CHECK(engine->shutdown(5s).has_value());
  }
}

void test_stream_eos_policies() {
  const TokenId tiny_eos = 257;
  {
    // Original tiny policy: EOS is terminal without emitting its ID or text.
    TokenScriptScope scope({tiny_eos});
    std::unique_ptr<Engine> engine = make_stream_engine();
    if (!engine) {
      return;
    }
    std::ostringstream out;
    auto renderer = OutputRenderer::create(
        out, true, {}, [](TokenId) { return ok(std::string("HIDDEN")); });
    CHECK(renderer.has_value());
    auto spec = RequestSpec::from({1, 2, 3}, 4, SamplingOptions::greedy(), 0,
                                  Deadline::max(), 2306);
    auto run = run_engine_generation(*engine, std::move(spec).value(),
                                     renderer.value(), [] { return false; });
    CHECK(run.has_value());
    if (run.has_value()) {
      CHECK(run.value().reason == FinishReason::eos);
      CHECK(run.value().generated_ids.empty());
      CHECK(run.value().forward_calls == 1);
    }
    CHECK(out.str().empty());
    CHECK(engine->shutdown(5s).has_value());
  }
  {
    // Retained EOS policy: the sampled ID is published once through the
    // token-then-terminal path, retained in history, hidden from text and
    // followed by exactly one eos terminal with no second forward.
    TokenScriptScope scope({tiny_eos});
    std::unique_ptr<Engine> engine = make_stream_engine();
    if (!engine) {
      return;
    }
    EngineAccess::set_eos_policy_for_test(*engine, true);
    std::ostringstream out;
    auto renderer = OutputRenderer::create(
        out, true, {}, [](TokenId) { return ok(std::string("HIDDEN")); });
    CHECK(renderer.has_value());
    auto spec = RequestSpec::from({1, 2, 3}, 4, SamplingOptions::greedy(), 0,
                                  Deadline::max(), 2306);
    auto submitted = engine->submit(std::move(spec).value());
    CHECK(submitted.has_value());
    if (!submitted.has_value()) {
      return;
    }
    RequestHandle handle = std::move(submitted).value();
    std::vector<TokenId> ids;
    int tokens_after_terminal = 0;
    int terminal_count = 0;
    EndReason reason = EndReason::failed;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (terminal_count == 0 && std::chrono::steady_clock::now() < deadline) {
      auto event = engine->poll(handle, 1s);
      if (!event.has_value()) {
        if (event.error().code() == StatusCode::timeout) {
          continue;
        }
        break;
      }
      if (std::holds_alternative<TokenEvent>(event.value())) {
        const TokenEvent &token = std::get<TokenEvent>(event.value());
        ids.push_back(token.token);
        if (terminal_count > 0) {
          tokens_after_terminal += 1;
        }
        CHECK(token.token == tiny_eos && token.position == 3);
        continue;
      }
      terminal_count += 1;
      reason = std::get<TerminalEvent>(event.value()).reason();
    }
    const EngineAccess::ExecutionSummary summary =
        EngineAccess::execution_summary(*engine);
    CHECK((ids == std::vector<TokenId>{tiny_eos}));
    CHECK(terminal_count == 1 && reason == EndReason::eos);
    CHECK(tokens_after_terminal == 0);
    CHECK(summary.dispatches == 1 && summary.terminal_count == 1 &&
          summary.terminal_reason == EndReason::eos);
    handle.reset();
    CHECK(out.str().empty());
    CHECK(engine->shutdown(5s).has_value());
  }
  {
    // Stop-enabled retained EOS: pending bytes left by the previous token are
    // finalized before EOS settles, and the completed stop beats EOS.
    TokenScriptScope scope({4, tiny_eos});
    std::unique_ptr<Engine> engine = make_stream_engine();
    if (!engine) {
      return;
    }
    EngineAccess::set_eos_policy_for_test(*engine, true);
    std::ostringstream out;
    const std::string replacement = "\xEF\xBF\xBD";
    auto renderer = OutputRenderer::create(
        out, true, {replacement},
        [](TokenId id) -> Result<std::string> {
          if (id == 4) {
            return ok(std::string("\xE2"));
          }
          return ok(std::string("X"));
        },
        RenderPolicy::qwen_locked_detokenizer);
    CHECK(renderer.has_value());
    auto spec = RequestSpec::from({1, 2, 3}, 4, SamplingOptions::greedy(), 0,
                                  Deadline::max(), 2306);
    auto run = run_engine_generation(*engine, std::move(spec).value(),
                                     renderer.value(), [] { return false; });
    CHECK(run.has_value());
    if (run.has_value()) {
      CHECK(run.value().reason == FinishReason::stop);
      CHECK((run.value().generated_ids == std::vector<TokenId>{4, tiny_eos}));
      CHECK(run.value().forward_calls == 2);
    }
    CHECK(out.str().empty());
    CHECK(engine->shutdown(5s).has_value());
  }
}

edgellm::PressureSample stream_pressure_sample(std::uint64_t footprint) {
  edgellm::PressureSample sample;
  sample.fresh = true;
  sample.footprint_available = true;
  sample.footprint_bytes = footprint;
  sample.pressure_available = true;
  sample.pressure = edgellm::PressureLevel::normal;
  return sample;
}

bool wait_until(const std::function<bool()> &predicate,
                std::chrono::milliseconds timeout) {
  const auto until = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < until) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(1ms);
  }
  return predicate();
}

void test_stream_preemption_replay_positions() {
  RawLimits raw;
  raw.slots = 2;
  raw.ingress_count = 2;
  raw.ingress_bytes = 64;
  raw.mailbox_tokens = 8;
  raw.max_prompt_tokens = 8;
  raw.max_prompt_bytes = 64;
  raw.max_new_tokens = 4;
  raw.context = 32;
  raw.vocab_size = 260;
  raw.seed = 2306;
  auto limits = EngineLimits::from(raw);
  CHECK(limits.has_value());
  if (!limits.has_value()) {
    return;
  }
  BackendRegistry registry;
  CHECK(register_builtins(registry).has_value());
  auto source =
      ModelSource::from_paths(tiny_root() + "/manifest.json", tiny_root());
  CHECK(source.has_value());
  if (!source.has_value()) {
    return;
  }
  ProfileRequest profile;
  profile.state_mode = ELLM_STATE_MODE_DENSE;
  profile.layout_id = ELLM_LAYOUT_DENSE;
  profile.dtype = ELLM_DTYPE_F32;
  profile.page_span = 0;
  profile.batch = 1;
  profile.query = 16;
  profile.context = 32;
  profile.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION |
                              ELLM_FEATURE_MEMORY_REPORT;
  auto clock = std::make_shared<ManualClock>();
  const edgellm::PressureLimits pressure_limits{90, 70};
  auto config = execution::BackendConfig::make(
      std::move(registry), "mock", std::move(source).value(), profile, kBudget,
      16, std::nullopt, pressure_limits);
  CHECK(config.has_value());
  if (!config.has_value()) {
    return;
  }
  auto started = EngineAccess::start_backend(std::move(limits).value(), clock,
                                             std::move(config).value());
  CHECK(started.has_value());
  if (!started.has_value()) {
    return;
  }
  std::unique_ptr<Engine> engine = std::move(started).value();

  auto spec = RequestSpec::from({1, 2}, 2, SamplingOptions::greedy(), 0,
                                Deadline::max(), 2306);
  CHECK(spec.has_value());
  auto submitted =
      EngineAccess::submit_stream(*engine, std::move(spec).value());
  CHECK(submitted.has_value());
  if (!submitted.has_value()) {
    return;
  }
  RequestHandle handle = std::move(submitted).value();
  auto first = engine->poll(handle, 5s);
  CHECK(first.has_value() && std::holds_alternative<TokenEvent>(first.value()));
  if (!first.has_value() ||
      !std::holds_alternative<TokenEvent>(first.value())) {
    return;
  }
  const TokenEvent token_one = std::get<TokenEvent>(first.value());
  CHECK(EngineAccess::designate_low_priority(*engine, handle.id(), 1)
            .has_value());
  CHECK(
      EngineAccess::inject_pressure_sample(*engine, stream_pressure_sample(95))
          .has_value());
  CHECK(wait_until(
      [&] {
        const auto diagnostics = EngineAccess::pressure_diagnostics(*engine);
        return diagnostics.paused && diagnostics.preempted == 1;
      },
      5s));
  // The parked request emits no second token while pressure persists.
  auto held = engine->poll(handle, 20ms);
  CHECK(!held.has_value());
  if (!held.has_value()) {
    CHECK(held.error().code() == StatusCode::timeout);
  }
  auto acknowledged = EngineAccess::acknowledge(
      *engine, handle, token_one.provenance.epoch, false);
  CHECK(acknowledged.has_value());
  CHECK(
      EngineAccess::inject_pressure_sample(*engine, stream_pressure_sample(50))
          .has_value());
  CHECK(wait_until(
      [&] { return !EngineAccess::pressure_diagnostics(*engine).paused; }, 5s));

  std::vector<TokenId> ids{token_one.token};
  std::vector<std::uint32_t> positions{token_one.position};
  EndReason reason = EndReason::failed;
  int terminal_count = 0;
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (terminal_count == 0 && std::chrono::steady_clock::now() < deadline) {
    auto event = engine->poll(handle, 1s);
    if (!event.has_value()) {
      if (event.error().code() == StatusCode::timeout) {
        continue;
      }
      break;
    }
    if (std::holds_alternative<TokenEvent>(event.value())) {
      const TokenEvent &token = std::get<TokenEvent>(event.value());
      ids.push_back(token.token);
      positions.push_back(token.position);
      auto ack = EngineAccess::acknowledge(*engine, handle,
                                           token.provenance.epoch, false);
      CHECK(ack.has_value());
      continue;
    }
    terminal_count += 1;
    reason = std::get<TerminalEvent>(event.value()).reason();
  }
  const std::set<std::uint32_t> unique_positions(positions.begin(),
                                                 positions.end());
  CHECK((ids == std::vector<TokenId>{3, 4}));
  CHECK((positions == std::vector<std::uint32_t>{2, 3}));
  CHECK(unique_positions.size() == positions.size());
  CHECK(terminal_count == 1 && reason == EndReason::max_tokens);
  CHECK(EngineAccess::pressure_diagnostics(*engine).preempted == 1);
  CHECK(EngineAccess::diagnostics(*engine).duplicate_terminals == 0);
  handle.reset();
  CHECK(engine->shutdown(10s).has_value());
}

} // namespace

int main(int argc, char **argv) {
  const std::string_view mode = argc > 1 ? std::string_view(argv[1]) : "";
  if (mode == "stream") {
    test_stream_reader_stop_at_cap();
    test_stream_stop_rendering();
    test_stream_eos_policies();
    test_stream_preemption_replay_positions();
    if (test::failures != 0) {
      return 1;
    }
    return 0;
  }
  if (argc > 1) {
    return 2;
  }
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

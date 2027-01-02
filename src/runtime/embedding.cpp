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

// Public embedding API: configuration validation, built-in registration and
// binding one verified local model to the engine owner, device worker and
// ledger. This translation unit is compiled into each built-in composition so
// the registration function it references resolves in the same archive, which
// keeps core-only targets linkable.

#include <edgellm/engine.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <edgellm/backend/registry.hpp>

#include "execution/device_worker.hpp"
#include "model/limits.hpp"
#include "model/local_recipe.hpp"
#include "runtime/engine_internal.hpp"
#include "runtime/event_loop.hpp"

namespace edgellm {

namespace {

// The verified serving context for embedded Qwen snapshots. The lock's
// training position ceiling is not a serving claim; the native backend
// intersects this requested ceiling with its device row and the model row.
constexpr std::uint32_t kQwenContextLimit = 2048;

Result<std::uint32_t> profile_dtype(KvPrecision kv) {
  switch (kv) {
  case KvPrecision::fp32:
    return ok(std::uint32_t{ELLM_DTYPE_F32});
  case KvPrecision::fp16:
    return ok(std::uint32_t{ELLM_DTYPE_F16});
  case KvPrecision::bf16:
    return ok(std::uint32_t{ELLM_DTYPE_BF16});
  }
  return fail<std::uint32_t>(Error(StatusCode::invalid_argument,
                                   "model config: unknown KV precision"));
}

Result<std::uint32_t> model_context(const LocalRecipe &recipe) {
  switch (recipe.spec.architecture) {
  case Architecture::tiny_gqa:
    if (recipe.spec.max_position_embeddings == 0) {
      return fail<std::uint32_t>(Error(StatusCode::unsupported_capability,
                                       "model: verified context is zero"));
    }
    return ok(recipe.spec.max_position_embeddings);
  case Architecture::qwen2:
  case Architecture::qwen3:
    return ok(kQwenContextLimit);
  }
  return fail<std::uint32_t>(Error(StatusCode::unsupported_capability,
                                   "model: unsupported architecture"));
}

} // namespace

EngineConfig::EngineConfig(std::string backend_id,
                           std::uint64_t application_bytes)
    : backend_id_(std::move(backend_id)),
      application_bytes_(application_bytes) {}

Result<EngineConfig> EngineConfig::from(std::string backend_id,
                                        std::uint64_t application_bytes) {
  if (backend_id.empty()) {
    return fail<EngineConfig>(
        Error(StatusCode::invalid_argument, "engine config: empty backend id"));
  }
  if (backend_id.find('\0') != std::string::npos) {
    return fail<EngineConfig>(Error(StatusCode::invalid_argument,
                                    "engine config: backend id contains NUL"));
  }
  if (application_bytes == 0) {
    return fail<EngineConfig>(
        Error(StatusCode::invalid_argument, "engine config: zero byte limit"));
  }
  return ok(EngineConfig(std::move(backend_id), application_bytes));
}

ModelConfig::ModelConfig(std::string root, KvPrecision kv)
    : root_(std::move(root)), kv_(kv) {}

Result<ModelConfig> ModelConfig::from(std::string root, KvPrecision kv) {
  if (root.empty()) {
    return fail<ModelConfig>(
        Error(StatusCode::invalid_argument, "model config: empty root"));
  }
  if (root.find('\0') != std::string::npos) {
    return fail<ModelConfig>(
        Error(StatusCode::invalid_argument, "model config: root contains NUL"));
  }
  switch (kv) {
  case KvPrecision::fp32:
  case KvPrecision::fp16:
  case KvPrecision::bf16:
    break;
  default:
    return fail<ModelConfig>(Error(StatusCode::invalid_argument,
                                   "model config: unknown KV precision"));
  }
  return ok(ModelConfig(std::move(root), kv));
}

Result<std::unique_ptr<Engine>> Engine::create(EngineConfig config) {
  BackendRegistry registry;
  const EngineAccess::BuiltinRegistrar registrar =
      EngineAccess::builtin_registrar_for_test();
  const Result<void> registered =
      registrar != nullptr ? registrar(registry) : register_builtins(registry);
  if (!registered) {
    return fail<std::unique_ptr<Engine>>(registered.error());
  }
  // Resolve the explicit backend ID against the built-in registry now; there
  // is no fallback to another backend and an unknown ID fails closed with
  // `unsupported_capability`.
  if (auto found = registry.find(config.backend_id()); !found) {
    return fail<std::unique_ptr<Engine>>(found.error());
  }
  return EngineAccess::create_unloaded(std::move(config), std::move(registry));
}

Result<ModelHandle> Engine::load_model(ModelConfig config) {
  const EngineConfig *const engine_config =
      EngineAccess::embedding_config(*this);
  const BackendRegistry *const registry =
      EngineAccess::embedding_registry(*this);
  if (engine_config == nullptr || registry == nullptr) {
    return fail<ModelHandle>(Error(StatusCode::invalid_argument,
                                   "engine: not created by Engine::create"));
  }
  if (!EngineAccess::is_unloaded(*this)) {
    return fail<ModelHandle>(
        Error(StatusCode::invalid_argument,
              "engine: model already loaded or engine is closing"));
  }

  // Resolve and verify the local snapshot by content before any engine or
  // backend work. The root itself is never modified.
  const std::string root(config.root());
  auto resolved = resolve_local_recipe(ModelRoot{root}, Limits{});
  if (!resolved) {
    return fail<ModelHandle>(resolved.error());
  }
  LocalRecipe recipe = std::move(resolved).value();

  auto context = model_context(recipe);
  if (!context) {
    return fail<ModelHandle>(context.error());
  }
  auto dtype = profile_dtype(config.kv());
  if (!dtype) {
    return fail<ModelHandle>(dtype.error());
  }

  // One slot, one ingress entry, prompt and ingress byte limits of
  // context x sizeof(TokenId), and output and mailbox token limits equal to
  // the verified context with a separate terminal cell.
  const std::uint64_t prompt_bytes =
      static_cast<std::uint64_t>(context.value()) * sizeof(TokenId);
  RawLimits raw;
  raw.slots = 1;
  raw.ingress_count = 1;
  raw.ingress_bytes = prompt_bytes;
  raw.mailbox_tokens = context.value();
  raw.max_prompt_tokens = context.value();
  raw.max_prompt_bytes = prompt_bytes;
  raw.max_new_tokens = context.value();
  raw.context = context.value();
  raw.vocab_size = recipe.spec.vocab_size;
  raw.seed = 0;
  auto limits = EngineLimits::from(raw);
  if (!limits) {
    return fail<ModelHandle>(limits.error());
  }

  // The tiny fixture binds its verified manifest; native snapshots bind their
  // locked config.json through the backend's embedded-lock resolution.
  const std::string manifest_path =
      root + (recipe.tiny ? "/manifest.json" : "/config.json");
  auto source = ModelSource::from_paths(manifest_path, root);
  if (!source) {
    return fail<ModelHandle>(source.error());
  }

  ProfileRequest profile;
  profile.state_mode = ELLM_STATE_MODE_DENSE;
  profile.layout_id = ELLM_LAYOUT_DENSE;
  profile.dtype = dtype.value();
  profile.page_span = 0;
  profile.batch = 1;
  profile.query = context.value();
  profile.context = context.value();
  profile.required_features = ELLM_FEATURE_DENSE | ELLM_FEATURE_TRANSACTION |
                              ELLM_FEATURE_MEMORY_REPORT;

  const std::optional<TokenId> eos = recipe.spec.special_tokens.eos;
  const std::string backend_id(engine_config->backend_id());
  auto backend = execution::BackendConfig::make(
      *registry, backend_id, std::move(source).value(), profile,
      engine_config->application_bytes(), context.value(), eos);
  if (!backend) {
    return fail<ModelHandle>(backend.error());
  }

  const KvPrecision kv = config.kv();
  // Verified Qwen bindings retain the sampled EOS ID in history and publish
  // it once; the tiny CPU recipe keeps its M1 exclusion policy.
  const bool retain_eos = recipe.spec.architecture == Architecture::qwen2 ||
                          recipe.spec.architecture == Architecture::qwen3;
  auto clock = std::make_shared<SteadyClock>();
  const std::uint32_t model_layers = recipe.spec.num_hidden_layers;
  return EngineAccess::start_model(*this, std::move(limits).value(),
                                   std::move(clock), std::move(backend).value(),
                                   std::move(recipe.lock_id), kv, retain_eos,
                                   model_layers);
}

} // namespace edgellm

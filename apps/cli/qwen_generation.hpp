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

#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <span>
#include <string_view>

#include <edgellm/types.hpp>

#include "generation.hpp"
#include "model/local_recipe.hpp"
#include "model/spec.hpp"
#include "tokenizer/qwen.hpp"
#include "weights/loader.hpp"

namespace edgellm::cli {

// The locked 2,048-position qualification cap within the configured maximum
// for both the Qwen2.5-1.5B-Instruct FP16 recipe and the Qwen3-4B BF16 recipe.
inline constexpr std::uint32_t kQwen25QualificationCap = 2048;
inline constexpr std::uint32_t kQwen3QualificationCap = 2048;

// Test-process-only observation hook. The installed CLI never injects one; the
// native integration test uses it to prove a single real MLX load, real
// forwards, committed lengths, actual cache dtype and one terminal event.
struct QwenGenerationObserver {
  std::function<void(std::span<const TokenId>)> on_input_ids;
  std::function<void(const ModelSpec &, std::string_view backend)>
      on_model_loaded;
  std::function<void(std::uint32_t prior_kv, std::uint32_t query_count,
                     bool frontier)>
      on_forward;
  std::function<void(std::uint32_t prior_kv, std::uint32_t query_count)>
      on_before_publish;
  std::function<void(std::uint32_t committed_kv, std::uint32_t capacity,
                     DType kv_dtype, std::size_t layer_count)>
      on_commit;
  std::function<void(std::uint64_t charged_resident,
                     std::uint64_t reserved_peak, std::uint64_t peak_charge,
                     std::uint64_t limit)>
      on_budget;
  std::function<void(std::uint32_t committed_kv, std::uint32_t capacity,
                     std::uint64_t charged_resident,
                     std::uint64_t reserved_peak, std::uint64_t peak_charge,
                     std::string_view k_sha256, std::string_view v_sha256)>
      on_cache_snapshot;
  std::function<void(FinishReason, std::span<const TokenId>)> on_terminal;
};

// Private direct Apple MLX entry point shared by the installed CLI and the
// test-only native helper. MLX types stay out of this header. A verified Qwen
// tokenizer is required only for rendered output or stop-string matching.
Result<GenerationRun>
run_qwen_generation(const ModelRoot &root, const LocalRecipe &recipe,
                    const QwenTokenizer *verified_tokenizer,
                    std::span<const TokenId> prompt, GenerationOptions options,
                    std::ostream &out,
                    const std::function<bool()> &is_cancelled,
                    const QwenGenerationObserver *observer = nullptr);

} // namespace edgellm::cli

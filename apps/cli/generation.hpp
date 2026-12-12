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
#include <string>
#include <vector>

#include "decoder.hpp"
#include "model/spec.hpp"
#include "sampling/reference.hpp"
#include "tokenizer/adapter.hpp"

namespace edgellm::cli {

enum class FinishReason { eos, max_tokens, stop, cancelled };

struct GenerationOptions {
  SamplingOptions sampling;
  std::uint64_t seed = 0;
  std::uint32_t max_new_tokens = 0;
  bool render_text = false;
  std::vector<std::string> stop_strings;
};

struct GenerationRun {
  std::vector<TokenId> generated_ids;
  std::uint32_t forward_calls = 0;
  FinishReason reason = FinishReason::max_tokens;
};

// Runs the portable CPU-reference single-request generation loop. `prompt` is
// immutable and non-empty for nonzero output. The verified tokenizer is
// required when text rendering or stop matching is requested and is nullable
// otherwise. `out` receives newline-delimited token IDs or rendered UTF-8
// chunks, flushed per event. `is_cancelled` is polled before each forward.
Result<GenerationRun>
run_generation(const ModelSpec &spec, const cpuref::TinyWeights &weights,
               const Tokenizer *verified_tokenizer,
               std::span<const TokenId> prompt, GenerationOptions options,
               std::ostream &out, const std::function<bool()> &is_cancelled);

} // namespace edgellm::cli

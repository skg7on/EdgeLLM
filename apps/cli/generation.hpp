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
#include "tokenizer/qwen.hpp"
#include "tokenizer/stream_decoder.hpp"

namespace edgellm::cli {

enum class FinishReason { eos, max_tokens, stop, cancelled };

struct GenerationOptions {
  SamplingOptions sampling;
  std::uint64_t seed = 0;
  std::uint32_t max_new_tokens = 0;
  bool render_text = false;
  std::vector<std::string> stop_strings;
  // Qwen native driver controls; ignored by the tiny CPU reference path.
  std::uint32_t prefill_chunk_size = 0; // 0 = one full-prefill chunk
  std::uint64_t budget_bytes = 8ull << 30;
};

struct GenerationRun {
  std::vector<TokenId> generated_ids;
  std::uint32_t forward_calls = 0;
  FinishReason reason = FinishReason::max_tokens;
  // Native request ledger observations (tiny CPU path leaves these at zero).
  std::uint32_t committed_kv = 0;
  std::uint32_t cache_capacity = 0;
  std::uint64_t peak_ledger_bytes = 0;
  std::uint64_t final_ledger_resident_bytes = 0;
};

using PieceDecoder = std::function<Result<std::string>(TokenId)>;

enum class RenderPolicy {
  raw_token_bytes,         // tiny CPU byte-token path
  qwen_locked_detokenizer, // pinned MLX-LM BPEStreamingDetokenizer semantics
};

// Shared stop matching and output rendering for both the tiny CPU path and the
// Apple Qwen driver. Every emit flushes its event: one decimal ID line or safe
// rendered UTF-8 bytes.
class OutputRenderer {
public:
  static Result<OutputRenderer>
  create(std::ostream &out, bool render_text,
         std::vector<std::string> stop_strings, PieceDecoder decode_piece,
         RenderPolicy policy = RenderPolicy::raw_token_bytes);

  OutputRenderer(OutputRenderer &&) noexcept = default;
  OutputRenderer &operator=(OutputRenderer &&) noexcept = default;
  OutputRenderer(const OutputRenderer &) = delete;
  OutputRenderer &operator=(const OutputRenderer &) = delete;

  // Publishes one retained token. Returns true when a stop string completed.
  Result<bool> emit(TokenId token);

  // Publishes a terminal EOS token: IDs still print in token mode, while its
  // text bytes are hidden in rendered mode.
  Result<void> emit_hidden_text(TokenId token);

  // Flushes finalization bytes that cannot change and applies the remaining
  // stop-prefix flush. Returns true when a stop string has completed,
  // including a stop completed by finalization bytes.
  Result<bool> finish();

  [[nodiscard]] bool matched_stop() const noexcept {
    return decoder_.matched_stop();
  }

  // True when this renderer was created with at least one stop string. The
  // engine-backed CLI uses this to select the stop-decision stream handoff
  // only for stop-enabled runs.
  [[nodiscard]] bool has_stop_strings() const noexcept {
    return has_stop_strings_;
  }

private:
  OutputRenderer(std::ostream &out, bool render_text, StreamDecoder decoder,
                 PieceDecoder decode_piece, bool has_stop_strings,
                 RenderPolicy policy);

  std::ostream *out_ = nullptr;
  bool render_text_ = false;
  StreamDecoder decoder_;
  PieceDecoder decode_piece_;
  bool has_stop_strings_ = false;
  RenderPolicy policy_ = RenderPolicy::raw_token_bytes;
  QwenStreamingDetokenizer qwen_detokenizer_;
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

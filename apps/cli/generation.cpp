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

#include "generation.hpp"

#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer/stream_decoder.hpp"

namespace edgellm::cli {

OutputRenderer::OutputRenderer(std::ostream &out, bool render_text,
                               StreamDecoder decoder, PieceDecoder decode_piece,
                               bool has_stop_strings, RenderPolicy policy)
    : out_(&out), render_text_(render_text), decoder_(std::move(decoder)),
      decode_piece_(std::move(decode_piece)),
      has_stop_strings_(has_stop_strings), policy_(policy) {}

Result<OutputRenderer>
OutputRenderer::create(std::ostream &out, bool render_text,
                       std::vector<std::string> stop_strings,
                       PieceDecoder decode_piece, RenderPolicy policy) {
  const bool has_stops = !stop_strings.empty();
  auto decoder = StreamDecoder::create(std::move(stop_strings));
  if (!decoder) {
    return fail<OutputRenderer>(decoder.error());
  }
  OutputRenderer renderer(out, render_text, std::move(decoder.value()),
                          std::move(decode_piece), has_stops, policy);
  renderer.qwen_detokenizer_.reset();
  return ok(std::move(renderer));
}

Result<bool> OutputRenderer::emit(TokenId token) {
  std::string piece;
  const auto produce_piece = [&]() -> Status {
    if (!decode_piece_) {
      return fail<void>(
          Error(StatusCode::invalid_argument,
                "generation: tokenizer required for text output"));
    }
    auto raw = decode_piece_(token);
    if (!raw) {
      return fail<void>(raw.error());
    }
    if (policy_ == RenderPolicy::qwen_locked_detokenizer) {
      piece = qwen_detokenizer_.add_piece(raw.value());
    } else {
      piece = std::move(raw.value());
    }
    return ok();
  };
  if (render_text_) {
    if (auto status = produce_piece(); !status) {
      return fail<bool>(status.error());
    }
    const std::string chunk = decoder_.feed(piece);
    if (!chunk.empty()) {
      (*out_) << chunk;
    }
  } else {
    (*out_) << token << '\n';
    if (has_stop_strings_ && decode_piece_) {
      if (auto status = produce_piece(); !status) {
        return fail<bool>(status.error());
      }
      (void)decoder_.feed(piece);
    }
  }
  out_->flush();
  if (!*out_) {
    return fail<bool>(
        Error(StatusCode::io_error, "generation: output write failed"));
  }
  return ok(decoder_.matched_stop());
}

Result<void> OutputRenderer::emit_hidden_text(TokenId token) {
  if (!render_text_) {
    (*out_) << token << '\n';
  }
  out_->flush();
  if (!*out_) {
    return fail<void>(
        Error(StatusCode::io_error, "generation: output write failed"));
  }
  return ok();
}

Result<bool> OutputRenderer::finish() {
  bool wrote = false;
  if (policy_ == RenderPolicy::qwen_locked_detokenizer &&
      (render_text_ || has_stop_strings_) && !decoder_.matched_stop()) {
    const std::string finalized = qwen_detokenizer_.finalize();
    if (!finalized.empty()) {
      const std::string chunk = decoder_.feed(finalized);
      if (render_text_ && !chunk.empty()) {
        (*out_) << chunk;
        wrote = true;
      }
    }
  }
  if (render_text_ && !decoder_.matched_stop()) {
    const std::string tail = decoder_.finish();
    if (!tail.empty()) {
      (*out_) << tail;
      wrote = true;
    }
  }
  if (wrote) {
    out_->flush();
    if (!*out_) {
      return fail<bool>(
          Error(StatusCode::io_error, "generation: output write failed"));
    }
  }
  return ok(decoder_.matched_stop());
}

Result<GenerationRun>
run_generation(const ModelSpec &spec, const cpuref::TinyWeights &weights,
               const Tokenizer *verified_tokenizer,
               std::span<const TokenId> prompt, GenerationOptions options,
               std::ostream &out, const std::function<bool()> &is_cancelled) {
  GenerationRun run;

  if (options.max_new_tokens == 0) {
    return ok(std::move(run));
  }

  const bool render_text = options.render_text;
  const bool needs_decoder = render_text || !options.stop_strings.empty();

  PieceDecoder decode;
  if (verified_tokenizer != nullptr) {
    decode = [verified_tokenizer](TokenId token) {
      return verified_tokenizer->decode_piece(token);
    };
  }
  auto renderer_result = OutputRenderer::create(
      out, render_text, options.stop_strings, std::move(decode));
  if (!renderer_result) {
    return fail<GenerationRun>(renderer_result.error());
  }
  OutputRenderer renderer = std::move(renderer_result.value());

  RequestRng rng(options.seed);
  cpuref::RefPast past = cpuref::fresh_past(spec);
  std::vector<std::uint32_t> positions(prompt.size());
  for (std::size_t index = 0; index < prompt.size(); ++index) {
    positions[index] = static_cast<std::uint32_t>(index);
  }

  if (is_cancelled()) {
    run.reason = FinishReason::cancelled;
    return ok(std::move(run));
  }

  auto step_result =
      cpuref::reference_forward(spec, weights, past, prompt, positions);
  if (!step_result) {
    return fail<GenerationRun>(step_result.error());
  }
  ++run.forward_calls;
  cpuref::RefStep step = std::move(step_result.value());
  past = cpuref::extend_past(past, step,
                             static_cast<std::uint32_t>(prompt.size()));

  if (is_cancelled()) {
    run.reason = FinishReason::cancelled;
    return ok(std::move(run));
  }

  auto sampled = sample(step.logits, options.sampling, rng);
  if (!sampled) {
    return fail<GenerationRun>(sampled.error());
  }
  TokenId current = sampled.value();

  while (run.generated_ids.size() < options.max_new_tokens) {
    if (is_cancelled()) {
      run.reason = FinishReason::cancelled;
      break;
    }

    if (spec.special_tokens.eos && current == spec.special_tokens.eos.value()) {
      run.reason = FinishReason::eos;
      break;
    }

    // Retain the token, including a terminal token that completes a stop.
    run.generated_ids.push_back(current);

    auto emitted = renderer.emit(current);
    if (!emitted) {
      return fail<GenerationRun>(emitted.error());
    }

    // A stop completed on this token is reported ahead of the output cap.
    if (needs_decoder && emitted.value()) {
      run.reason = FinishReason::stop;
      break;
    }
    if (run.generated_ids.size() >= options.max_new_tokens) {
      run.reason = FinishReason::max_tokens;
      break;
    }

    if (is_cancelled()) {
      run.reason = FinishReason::cancelled;
      break;
    }

    const std::uint32_t position = static_cast<std::uint32_t>(
        prompt.size() + run.generated_ids.size() - 1);
    auto next_result = cpuref::reference_forward(
        spec, weights, past, std::span<const TokenId>(&current, 1),
        std::span<const std::uint32_t>(&position, 1));
    if (!next_result) {
      return fail<GenerationRun>(next_result.error());
    }
    ++run.forward_calls;
    cpuref::RefStep next_step = std::move(next_result.value());
    past = cpuref::extend_past(past, next_step, 1);

    if (is_cancelled()) {
      run.reason = FinishReason::cancelled;
      break;
    }

    sampled = sample(next_step.logits, options.sampling, rng);
    if (!sampled) {
      return fail<GenerationRun>(sampled.error());
    }
    current = sampled.value();
  }

  auto finished = renderer.finish();
  if (!finished) {
    return fail<GenerationRun>(finished.error());
  }
  if (finished.value() && run.reason != FinishReason::cancelled) {
    run.reason = FinishReason::stop;
  }

  return ok(std::move(run));
}

} // namespace edgellm::cli

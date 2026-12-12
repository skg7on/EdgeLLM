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
#include <vector>

#include "tokenizer/stream_decoder.hpp"

namespace edgellm::cli {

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

  auto decoder_result = StreamDecoder::create(options.stop_strings);
  if (!decoder_result) {
    return fail<GenerationRun>(decoder_result.error());
  }
  StreamDecoder decoder = std::move(decoder_result.value());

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

    if (render_text) {
      if (const auto byte = verified_tokenizer->byte_token(current)) {
        const char value = static_cast<char>(byte.value());
        const std::string chunk = decoder.feed(std::string_view(&value, 1));
        if (!chunk.empty()) {
          out << chunk;
        }
      }
    } else {
      out << current << '\n';
      if (!options.stop_strings.empty() && verified_tokenizer != nullptr) {
        if (const auto byte = verified_tokenizer->byte_token(current)) {
          const char value = static_cast<char>(byte.value());
          decoder.feed(std::string_view(&value, 1));
        }
      }
    }
    out.flush();
    if (!out) {
      return fail<GenerationRun>(
          Error(StatusCode::io_error, "generation: output write failed"));
    }

    // A stop completed on this token is reported ahead of the output cap.
    if (needs_decoder && decoder.matched_stop()) {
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

  if (render_text && verified_tokenizer != nullptr && !decoder.matched_stop()) {
    const std::string tail = decoder.finish();
    if (!tail.empty()) {
      out << tail;
      out.flush();
      if (!out) {
        return fail<GenerationRun>(
            Error(StatusCode::io_error, "generation: output write failed"));
      }
    }
  }

  return ok(std::move(run));
}

} // namespace edgellm::cli

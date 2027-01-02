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

} // namespace edgellm::cli

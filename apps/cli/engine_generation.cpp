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

#include "engine_generation.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

#include "model/sha256.hpp"
#include "runtime/engine_internal.hpp"

namespace edgellm::cli {
namespace {

using namespace std::chrono_literals;

std::string_view reason_name(EndReason reason) {
  switch (reason) {
  case EndReason::max_tokens:
    return "max_tokens";
  case EndReason::eos:
    return "eos";
  case EndReason::stop:
    return "stop";
  case EndReason::cancelled:
    return "cancelled";
  case EndReason::deadline:
    return "deadline";
  case EndReason::slow_reader:
    return "slow_reader";
  case EndReason::shutdown:
    return "shutdown";
  case EndReason::failed:
    return "failed";
  }
  return "unknown";
}

std::string bounded_escape(std::string_view text, std::size_t limit = 128) {
  std::string out;
  const std::size_t size = text.size() < limit ? text.size() : limit;
  out.reserve(size);
  for (std::size_t index = 0; index < size; ++index) {
    const char character = text[index];
    if (character == '"' || character == '\\') {
      out.push_back('\\');
      out.push_back(character);
    } else if (static_cast<unsigned char>(character) < 0x20) {
      out.push_back('?');
    } else {
      out.push_back(character);
    }
  }
  return out;
}

FinishReason finish_reason(EndReason reason) {
  switch (reason) {
  case EndReason::max_tokens:
  case EndReason::slow_reader:
    return FinishReason::max_tokens;
  case EndReason::eos:
    return FinishReason::eos;
  case EndReason::stop:
    return FinishReason::stop;
  default:
    return FinishReason::cancelled;
  }
}

} // namespace

Result<GenerationRun>
run_engine_generation(Engine &engine, RequestSpec request,
                      OutputRenderer &renderer,
                      const std::function<bool()> &is_cancelled) {
  const std::uint32_t cap = request.max_new_tokens();
  const bool has_stops = renderer.has_stop_strings();
  const std::optional<TokenId> eos = EngineAccess::eos_token(engine);

  // A cancellation observed before any work starts produces the cancelled
  // terminal with zero forwards, matching the M1 direct loop.
  if (cap > 0 && is_cancelled()) {
    GenerationRun cancelled_run;
    cancelled_run.reason = FinishReason::cancelled;
    return ok(std::move(cancelled_run));
  }

  auto submitted = has_stops && cap > 0
                       ? EngineAccess::submit_stream(engine, std::move(request))
                       : engine.submit(std::move(request));
  if (!submitted) {
    return fail<GenerationRun>(submitted.error());
  }
  RequestHandle handle = std::move(submitted).value();
  const RequestId id = handle.id();

  GenerationRun run;
  bool cancelled = false;
  bool cancel_sent = false;
  bool finalized = false;
  int terminal_count = 0;
  std::optional<EndReason> reason;
  StatusCode terminal_status = StatusCode::ok;
  std::optional<Error> failure;

  const auto request_cancel = [&]() {
    if (!cancel_sent) {
      cancel_sent = true;
      engine.cancel(id);
    }
  };

  // Consumes exactly one terminal while suppressing all output. A parked
  // stream token is acknowledged without a stop decision only if it can still
  // reach the owner; cancellation already terminates a parked request.
  const auto consume_terminal = [&]() {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!reason.has_value() && std::chrono::steady_clock::now() < deadline) {
      auto event = engine.poll(handle, 100ms);
      if (!event) {
        if (event.error().code() == StatusCode::timeout) {
          continue;
        }
        break;
      }
      if (std::holds_alternative<TokenEvent>(event.value())) {
        continue;
      }
      const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
      ++terminal_count;
      reason = terminal.reason();
      terminal_status = terminal.status();
    }
  };

  while (!reason.has_value() && !failure.has_value()) {
    if (is_cancelled()) {
      cancelled = true;
      request_cancel();
      break;
    }
    auto event = engine.poll(handle, 50ms);
    if (!event) {
      if (event.error().code() == StatusCode::timeout) {
        continue;
      }
      failure = event.error();
      request_cancel();
      break;
    }
    if (auto *token = std::get_if<TokenEvent>(&event.value())) {
      if (cancelled) {
        continue;
      }
      const TokenId token_id = token->token;
      const std::uint64_t epoch = token->provenance.epoch;
      run.generated_ids.push_back(token_id);
      const bool hidden = eos.has_value() && token_id == *eos;
      bool matched = false;
      if (hidden) {
        auto emitted = renderer.emit_hidden_text(token_id);
        if (!emitted) {
          failure = emitted.error();
          break;
        }
      } else {
        auto emitted = renderer.emit(token_id);
        if (!emitted) {
          failure = emitted.error();
          break;
        }
        matched = emitted.value();
      }
      if (has_stops) {
        bool stop_decision = matched;
        const bool at_cap = run.generated_ids.size() >= cap;
        // At the output cap, and before settling a retained EOS terminal,
        // include OutputRenderer::finish() in the stop decision. A completed
        // stop beats the length limit and EOS.
        if (hidden || at_cap) {
          auto finished = renderer.finish();
          if (!finished) {
            failure = finished.error();
            break;
          }
          finalized = true;
          stop_decision = stop_decision || finished.value();
        }
        auto acknowledged =
            EngineAccess::acknowledge(engine, handle, epoch, stop_decision);
        if (!acknowledged) {
          failure = acknowledged.error();
          break;
        }
      }
      continue;
    }
    const TerminalEvent &terminal = std::get<TerminalEvent>(event.value());
    ++terminal_count;
    reason = terminal.reason();
    terminal_status = terminal.status();
  }

  if (failure.has_value()) {
    request_cancel();
    if (!reason.has_value()) {
      consume_terminal();
    }
    return fail<GenerationRun>(*failure);
  }
  if (cancelled) {
    request_cancel();
    if (!reason.has_value()) {
      consume_terminal();
    }
  }
  if (!reason.has_value()) {
    request_cancel();
    consume_terminal();
  }
  if (!reason.has_value()) {
    return fail<GenerationRun>(
        Error(StatusCode::timeout, "generation: no terminal after cancel"));
  }

  // Finalize pending text once. For zero output the direct path returns before
  // creating the renderer or flushing anything.
  if (!finalized && cap > 0) {
    auto finished = renderer.finish();
    if (!finished) {
      return fail<GenerationRun>(finished.error());
    }
    finalized = true;
    if (finished.value() && !cancelled && reason.value() != EndReason::stop &&
        reason.value() != EndReason::cancelled &&
        reason.value() != EndReason::shutdown &&
        reason.value() != EndReason::deadline) {
      reason = EndReason::stop;
    }
  }

  EndReason effective_reason = reason.value();
  if (cancelled) {
    effective_reason = EndReason::cancelled;
  } else if (reason.value() == EndReason::failed ||
             reason.value() == EndReason::slow_reader) {
    return fail<GenerationRun>(Error(terminal_status == StatusCode::ok
                                         ? StatusCode::internal_invariant
                                         : terminal_status,
                                     "generation: terminal failure"));
  }

  run.reason = finish_reason(effective_reason);
  run.forward_calls = static_cast<std::uint32_t>(
      EngineAccess::execution_summary(engine).dispatches);
  (void)terminal_count;
  return ok(std::move(run));
}

std::string token_digest(std::span<const TokenId> tokens) {
  edgellm::Sha256 hasher;
  std::array<std::uint8_t, sizeof(TokenId)> bytes{};
  for (const TokenId token : tokens) {
    const std::uint32_t value = static_cast<std::uint32_t>(token);
    bytes[0] = static_cast<std::uint8_t>(value & 0xffu);
    bytes[1] = static_cast<std::uint8_t>((value >> 8) & 0xffu);
    bytes[2] = static_cast<std::uint8_t>((value >> 16) & 0xffu);
    bytes[3] = static_cast<std::uint8_t>((value >> 24) & 0xffu);
    hasher.update(bytes);
  }
  return edgellm::hex_encode(hasher.finish());
}

std::string_view abi_dtype_kv_name(std::uint32_t dtype) {
  switch (dtype) {
  case ELLM_DTYPE_F32:
    return "fp32";
  case ELLM_DTYPE_F16:
    return "fp16";
  case ELLM_DTYPE_BF16:
    return "bf16";
  default:
    return "unknown";
  }
}

std::string_view abi_dtype_count_name(std::uint32_t dtype) {
  switch (dtype) {
  case ELLM_DTYPE_F32:
    return "float32";
  case ELLM_DTYPE_F16:
    return "float16";
  case ELLM_DTYPE_BF16:
    return "bfloat16";
  default:
    return "unknown";
  }
}

std::uint32_t
observed_kv_dtype(const EngineAccess::ExecutionSummary &summary) noexcept {
  if (summary.negotiated_dtype != ELLM_DTYPE_UNSPECIFIED) {
    return summary.negotiated_dtype;
  }
  switch (summary.kv) {
  case KvPrecision::fp16:
    return static_cast<std::uint32_t>(ELLM_DTYPE_F16);
  case KvPrecision::bf16:
    return static_cast<std::uint32_t>(ELLM_DTYPE_BF16);
  case KvPrecision::fp32:
    break;
  }
  return static_cast<std::uint32_t>(ELLM_DTYPE_F32);
}

void write_execution_receipt(const Engine &engine,
                             std::span<const TokenId> prompt,
                             const GenerationRun &run, std::ostream &out) {
  const EngineAccess::ExecutionSummary summary =
      EngineAccess::execution_summary(engine);
  const std::uint32_t observed_dtype = observed_kv_dtype(summary);
  const std::string_view negotiated_kv = abi_dtype_kv_name(observed_dtype);
  const std::string_view layer_dtype = abi_dtype_count_name(observed_dtype);
  out << "execution_receipt: {"
      << "\"engine\":\"edgellm\","
      << "\"backend\":\"" << bounded_escape(summary.backend_id) << "\","
      << "\"lock\":\"" << bounded_escape(summary.lock_id) << "\","
      << "\"kv\":\"" << negotiated_kv << "\","
      << "\"layers\":" << summary.layers << ","
      << "\"k_dtype_counts\":{\"" << layer_dtype << "\":" << summary.layers
      << "},"
      << "\"v_dtype_counts\":{\"" << layer_dtype << "\":" << summary.layers
      << "},"
      << "\"prompt_tokens\":" << prompt.size() << ","
      << "\"prompt_digest\":\"" << token_digest(prompt) << "\","
      << "\"generated_tokens\":" << run.generated_ids.size() << ","
      << "\"generated_digest\":\"" << token_digest(run.generated_ids) << "\","
      << "\"dispatches\":" << summary.dispatches << ","
      << "\"fenced_epochs\":" << summary.fenced_epochs << ","
      << "\"committed_epochs\":" << summary.committed_epochs << ","
      << "\"materializations\":" << summary.fenced_epochs << ","
      << "\"terminal_reason\":\"" << reason_name(summary.terminal_reason)
      << "\","
      << "\"terminal_count\":" << summary.terminal_count << ","
      << "\"dispatches_while_unacknowledged\":"
      << summary.dispatches_while_unacknowledged << ","
      << "\"live_handles\":"
      << (summary.has_final_telemetry ? std::to_string(summary.live_handles)
                                      : std::string("-1"))
      << "}\n";
  out.flush();
}

} // namespace edgellm::cli

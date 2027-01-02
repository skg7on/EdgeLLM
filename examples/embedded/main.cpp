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

// Standalone embedding example built against the installed EdgeLLM::core
// package. It shows normal polling (distinguishing a poll timeout from a
// terminal event), cancellation by request ID, and a checked drain.
//
//   embedded_example --model <tiny-gqa root> [--backend cpu_ref|mock]
//   embedded_example --model <tiny-gqa root> --cancel

#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>

#include <chrono>
#include <csignal>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

void handle_signal(int) { g_interrupted = 1; }

std::string_view reason_name(edgellm::EndReason reason) {
  switch (reason) {
  case edgellm::EndReason::max_tokens:
    return "max_tokens";
  case edgellm::EndReason::eos:
    return "eos";
  case edgellm::EndReason::stop:
    return "stop";
  case edgellm::EndReason::cancelled:
    return "cancelled";
  case edgellm::EndReason::deadline:
    return "deadline";
  case edgellm::EndReason::slow_reader:
    return "slow_reader";
  case edgellm::EndReason::shutdown:
    return "shutdown";
  case edgellm::EndReason::failed:
    return "failed";
  }
  return "unknown";
}

int report_error(const char *what, const edgellm::Error &error) {
  std::cerr << what << ": " << error.context() << " (code "
            << static_cast<int>(error.code()) << ")\n";
  return 1;
}

void usage(const char *program) {
  std::cerr << "usage: " << program
            << " --model <dir> [--backend ID] [--cancel] [--budget-bytes N]\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string model_root;
  std::string backend = "cpu_ref";
  bool cancel_mode = false;
  std::uint64_t budget = std::uint64_t{64} << 20;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    if (argument == "--model" && index + 1 < argc) {
      model_root = argv[++index];
    } else if (argument == "--backend" && index + 1 < argc) {
      backend = argv[++index];
    } else if (argument == "--budget-bytes" && index + 1 < argc) {
      try {
        budget = std::stoull(argv[++index]);
      } catch (...) {
        usage(argv[0]);
        return 2;
      }
    } else if (argument == "--cancel") {
      cancel_mode = true;
    } else {
      usage(argv[0]);
      return 2;
    }
  }
  if (model_root.empty()) {
    usage(argv[0]);
    return 2;
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  auto engine_config = edgellm::EngineConfig::from(backend, budget);
  if (!engine_config) {
    return report_error("engine config", engine_config.error());
  }
  auto created = edgellm::Engine::create(std::move(engine_config).value());
  if (!created) {
    return report_error("engine create", created.error());
  }
  std::unique_ptr<edgellm::Engine> engine = std::move(created).value();

  auto model_config =
      edgellm::ModelConfig::from(model_root, edgellm::KvPrecision::fp32);
  if (!model_config) {
    return report_error("model config", model_config.error());
  }
  auto loaded = engine->load_model(std::move(model_config).value());
  if (!loaded) {
    return report_error("load model", loaded.error());
  }
  const edgellm::ModelHandle binding = std::move(loaded).value();
  std::cout << "backend=" << binding.backend_id()
            << " lock=" << binding.lock_id()
            << " context=" << binding.max_context() << '\n';

  const std::uint32_t output_cap = cancel_mode ? 16 : 2;
  auto request = edgellm::RequestSpec::from({1, 2, 3}, output_cap,
                                            edgellm::SamplingOptions::greedy(),
                                            0, edgellm::Deadline::max());
  if (!request) {
    return report_error("request", request.error());
  }
  auto submitted = engine->submit(std::move(request).value());
  if (!submitted) {
    return report_error("submit", submitted.error());
  }
  edgellm::RequestHandle handle = std::move(submitted).value();
  const edgellm::RequestId request_id = handle.id();
  if (cancel_mode) {
    engine->cancel(request_id);
    std::cout << "cancel=requested id=" << request_id << '\n';
  }

  std::vector<edgellm::TokenId> ids;
  int terminal_count = 0;
  int poll_timeouts = 0;
  edgellm::EndReason reason = edgellm::EndReason::failed;
  bool cancelled_by_signal = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < deadline) {
    if (g_interrupted != 0) {
      engine->cancel(request_id);
      cancelled_by_signal = true;
    }
    // A bounded poll timeout is not a terminal: keep waiting and remember
    // that the absence of an event was observed explicitly.
    auto event = engine->poll(handle, std::chrono::milliseconds(100));
    if (!event) {
      if (event.error().code() == edgellm::StatusCode::timeout) {
        poll_timeouts += 1;
        continue;
      }
      return report_error("poll", event.error());
    }
    if (auto *token = std::get_if<edgellm::TokenEvent>(&event.value())) {
      ids.push_back(token->token);
      std::cout << "token=" << token->token << " position=" << token->position
                << '\n';
      continue;
    }
    const edgellm::TerminalEvent &terminal =
        std::get<edgellm::TerminalEvent>(event.value());
    terminal_count += 1;
    reason = terminal.reason();
    break;
  }
  (void)cancelled_by_signal;
  if (terminal_count != 1) {
    std::cerr << "no terminal observed within the bounded deadline\n";
    return 1;
  }
  std::cout << "tokens=";
  for (std::size_t index = 0; index < ids.size(); ++index) {
    if (index != 0) {
      std::cout << ',';
    }
    std::cout << ids[index];
  }
  std::cout << '\n';
  std::cout << "poll_timeouts=" << poll_timeouts << '\n';
  std::cout << "terminal=" << reason_name(reason) << " count=" << terminal_count
            << '\n';

  // A checked drain: shutdown must complete, never silently detach.
  auto drained = engine->shutdown(std::chrono::seconds(10));
  if (!drained) {
    return report_error("shutdown", drained.error());
  }
  std::cout << "drain=ok\n";
  if (cancel_mode && reason != edgellm::EndReason::cancelled) {
    std::cerr << "cancel mode did not observe a cancelled terminal\n";
    return 1;
  }
  return 0;
}

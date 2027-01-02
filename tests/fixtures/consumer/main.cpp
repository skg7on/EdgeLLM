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

// Independent consumer built against the installed EdgeLLM::core package.
// It includes only the installed public headers and uses no manual include or
// library flags. With one argument (the verified tiny-gqa root) it drives the
// public embedding API to the fixed M1 transcript.

#include <edgellm/engine.hpp>
#include <edgellm/sampling.hpp>
#include <edgellm/types.hpp>
#include <edgellm/version.hpp>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace {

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

std::string_view kv_name(edgellm::KvPrecision kv) {
  switch (kv) {
  case edgellm::KvPrecision::fp32:
    return "fp32";
  case edgellm::KvPrecision::fp16:
    return "fp16";
  case edgellm::KvPrecision::bf16:
    return "bf16";
  }
  return "unknown";
}

int report_error(const char *what, const edgellm::Error &error) {
  std::cerr << what << ": " << error.context() << " (code "
            << static_cast<int>(error.code()) << ")\n";
  return 1;
}

} // namespace

int main(int argc, char **argv) {
  const std::string_view version = edgellm::version_string();
  if (version.empty()) {
    std::cerr << "empty version\n";
    return 1;
  }
  std::cout << "version=" << version << '\n';
  if (argc != 2) {
    std::cerr << "usage: consumer <model_root>\n";
    return 2;
  }

  auto engine_config =
      edgellm::EngineConfig::from("cpu_ref", std::uint64_t{64} << 20);
  if (!engine_config) {
    return report_error("engine config", engine_config.error());
  }
  auto created = edgellm::Engine::create(std::move(engine_config).value());
  if (!created) {
    return report_error("engine create", created.error());
  }
  std::unique_ptr<edgellm::Engine> engine = std::move(created).value();

  auto model_config = edgellm::ModelConfig::from(std::string(argv[1]),
                                                 edgellm::KvPrecision::fp32);
  if (!model_config) {
    return report_error("model config", model_config.error());
  }
  auto loaded = engine->load_model(std::move(model_config).value());
  if (!loaded) {
    return report_error("load model", loaded.error());
  }
  const edgellm::ModelHandle binding = std::move(loaded).value();
  std::cout << "backend=" << binding.backend_id() << '\n';
  std::cout << "lock=" << binding.lock_id() << '\n';
  std::cout << "kv=" << kv_name(binding.kv()) << '\n';
  std::cout << "limits=" << binding.max_context() << "/" << binding.max_query()
            << "/" << binding.max_batch() << '\n';

  auto request = edgellm::RequestSpec::from({1, 2, 3}, 2,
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

  std::vector<edgellm::TokenId> ids;
  std::vector<std::uint32_t> positions;
  int terminal_count = 0;
  edgellm::EndReason reason = edgellm::EndReason::failed;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < deadline) {
    auto event = engine->poll(handle, std::chrono::milliseconds(500));
    if (!event) {
      if (event.error().code() == edgellm::StatusCode::timeout) {
        continue;
      }
      return report_error("poll", event.error());
    }
    if (auto *token = std::get_if<edgellm::TokenEvent>(&event.value())) {
      ids.push_back(token->token);
      positions.push_back(token->position);
      continue;
    }
    const edgellm::TerminalEvent &terminal =
        std::get<edgellm::TerminalEvent>(event.value());
    terminal_count += 1;
    reason = terminal.reason();
    break;
  }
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
  std::cout << "positions=";
  for (std::size_t index = 0; index < positions.size(); ++index) {
    if (index != 0) {
      std::cout << ',';
    }
    std::cout << positions[index];
  }
  std::cout << '\n';
  std::cout << "terminal=" << reason_name(reason) << " count=" << terminal_count
            << '\n';

  auto drained = engine->shutdown(std::chrono::seconds(10));
  if (!drained) {
    return report_error("shutdown", drained.error());
  }
  std::cout << "drain=ok\n";
  return 0;
}

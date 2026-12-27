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

// Test-only native generation helper. The installed CLI calls the same private
// direct driver; this executable remains for parity and schedule diagnostics.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "generation.hpp"
#include "model/local_recipe.hpp"
#include "qwen_generation.hpp"
#include "weights/loader.hpp"

namespace {

int exit_code(edgellm::StatusCode code) {
  using edgellm::StatusCode;
  switch (code) {
  case StatusCode::ok:
    return 0;
  case StatusCode::invalid_argument:
    return 3;
  case StatusCode::unsupported_capability:
    return 4;
  case StatusCode::io_error:
    return 5;
  case StatusCode::cancelled:
    return 6;
  case StatusCode::resource_exhausted:
    return 8;
  default:
    return 1;
  }
}

struct Args {
  std::string manifest = "fixtures/manifests/qwen2.5-1.5b-instruct.json";
  std::string model_root;
  std::string tokens = "[]";
  std::uint32_t max_new_tokens = 0;
  std::uint64_t budget_bytes = 8ull << 30;
  std::uint32_t chunk_size = 0;
};

} // namespace

int main(int argc, char **argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() { return i + 1 < argc ? argv[++i] : ""; };
    if (arg == "--manifest") {
      args.manifest = next();
    } else if (arg == "--model-root") {
      args.model_root = next();
    } else if (arg == "--tokens") {
      args.tokens = next();
    } else if (arg == "--max-new-tokens") {
      args.max_new_tokens = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--budget-bytes") {
      args.budget_bytes = std::stoull(next());
    } else if (arg == "--chunk-size") {
      args.chunk_size = static_cast<std::uint32_t>(std::stoul(next()));
    }
  }
  if (args.model_root.empty()) {
    std::fprintf(stderr, "--model-root is required\n");
    return 2;
  }

  std::vector<edgellm::TokenId> prompt;
  try {
    nlohmann::json parsed = nlohmann::json::parse(args.tokens);
    prompt = parsed.get<std::vector<edgellm::TokenId>>();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "invalid --tokens: %s\n", error.what());
    return 3;
  }
  if (prompt.empty()) {
    std::fprintf(stderr, "empty prompt\n");
    return 3;
  }

  const edgellm::ModelRoot root{args.model_root};
  auto recipe = edgellm::resolve_local_recipe(root, edgellm::Limits{});
  if (!recipe) {
    std::fprintf(stderr, "FAIL: %s\n",
                 std::string(recipe.error().context()).c_str());
    return exit_code(recipe.error().code());
  }
  edgellm::cli::GenerationOptions options{edgellm::SamplingOptions::greedy(),
                                          0,
                                          args.max_new_tokens,
                                          /*render_text=*/false,
                                          {}};
  options.prefill_chunk_size = args.chunk_size;
  options.budget_bytes = args.budget_bytes;
  auto run = edgellm::cli::run_qwen_generation(root, recipe.value(), nullptr,
                                               prompt, options, std::cout,
                                               []() { return false; });
  if (!run) {
    std::fprintf(stderr, "FAIL: %s\n",
                 std::string(run.error().context()).c_str());
    return exit_code(run.error().code());
  }
  std::fprintf(
      stderr,
      "stats: prompt_tokens=%zu emitted=%zu committed_kv=%u "
      "capacity=%u charged_resident=%llu forward_calls=%u\n",
      prompt.size(), run.value().generated_ids.size(), run.value().committed_kv,
      run.value().cache_capacity,
      static_cast<unsigned long long>(run.value().final_ledger_resident_bytes),
      run.value().forward_calls);
  return 0;
}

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

// T-M1-06.cli: the token-ID CLI's exit codes, output, and zero-forward path.

#include <sys/wait.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "test_support.hpp"

namespace {

std::string model_dir() {
  return std::string(EDGELLM_SOURCE_DIR) + "/fixtures/tiny-gqa";
}

std::string slurp(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return {};
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

std::size_t count_lines(const std::string &text) {
  std::size_t lines = 0;
  for (const char character : text) {
    if (character == '\n') {
      ++lines;
    }
  }
  return lines;
}

struct Captured {
  int exit_code = -1;
  std::string out;
  std::string err;
};

Captured run(const std::string &cli, const std::string &args) {
  const std::string out_path = "cli_test_out.txt";
  const std::string err_path = "cli_test_err.txt";
  const std::string command =
      "'" + cli + "' " + args + " > " + out_path + " 2> " + err_path;
  const int status = std::system(command.c_str());
  Captured captured;
  captured.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  captured.out = slurp(out_path);
  captured.err = slurp(err_path);
  std::remove(out_path.c_str());
  std::remove(err_path.c_str());
  return captured;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <edgellm-cli-path>\n", argv[0]);
    return 2;
  }
  const std::string cli = argv[1];
  const std::string model = model_dir();

  // A zero-output request makes zero forward calls and emits nothing.
  {
    const Captured result = run(cli, "generate --model '" + model +
                                         "' --tokens '[]' --max-new-tokens 0 "
                                         "--greedy");
    CHECK(result.exit_code == 0);
    CHECK(result.out.empty());
    CHECK(result.err.find("forward_calls=0") != std::string::npos);
    CHECK(result.err.find("emitted=0") != std::string::npos);
  }

  // Token-ID generation emits exactly the requested number of tokens.
  {
    const Captured result =
        run(cli, "generate --model '" + model +
                     "' --tokens '[104,101,108,108,111]' --max-new-tokens 2 "
                     "--greedy");
    CHECK(result.exit_code == 0);
    CHECK(count_lines(result.out) == 2);
    CHECK(result.err.find("forward_calls=2") != std::string::npos);
  }

  // Prompt context overflow is rejected with the invalid-argument exit code.
  {
    std::string tokens = "[";
    for (int index = 0; index < 64; ++index) {
      if (index > 0) {
        tokens += ",";
      }
      tokens += "0";
    }
    tokens += "]";
    const Captured result =
        run(cli, "generate --model '" + model + "' --tokens '" + tokens +
                     "' --max-new-tokens 2 --greedy");
    CHECK(result.exit_code == 3);
  }

  // Malformed token input is rejected with the invalid-argument exit code.
  {
    const Captured result = run(cli, "generate --model '" + model +
                                         "' --tokens 'not-json' "
                                         "--max-new-tokens 1");
    CHECK(result.exit_code == 3);
  }

  // `[]` and `[256]` both apply the BOS policy and produce identical output.
  {
    const Captured empty = run(cli, "generate --model '" + model +
                                        "' --tokens '[]' --max-new-tokens 2 "
                                        "--greedy");
    const Captured bos = run(cli, "generate --model '" + model +
                                      "' --tokens '[256]' --max-new-tokens 2 "
                                      "--greedy");
    CHECK(empty.exit_code == 0);
    CHECK(bos.exit_code == 0);
    CHECK(empty.out == "78\n137\n");
    CHECK(bos.out == empty.out);
    CHECK(empty.err.find("prompt_tokens=1") != std::string::npos);
    CHECK(empty.err.find("forward_calls=2") != std::string::npos);
    CHECK(empty.err.find("status=max_tokens") != std::string::npos);
  }

  // Context-bound arithmetic: a 64-token prompt with max 1 is legal; max 2
  // rejects, and a 65-token prompt rejects even with zero output.
  {
    auto zeros = [](int count) {
      std::string text = "[";
      for (int index = 0; index < count; ++index) {
        if (index > 0) {
          text += ",";
        }
        text += "0";
      }
      text += "]";
      return text;
    };
    const Captured ok =
        run(cli, "generate --model '" + model + "' --tokens '" + zeros(64) +
                     "' --max-new-tokens 1 --greedy");
    CHECK(ok.exit_code == 0);
    CHECK(ok.err.find("forward_calls=1") != std::string::npos);
    const Captured over =
        run(cli, "generate --model '" + model + "' --tokens '" + zeros(64) +
                     "' --max-new-tokens 2 --greedy");
    CHECK(over.exit_code == 3);
    CHECK(over.out.empty());
    const Captured over_zero =
        run(cli, "generate --model '" + model + "' --tokens '" + zeros(65) +
                     "' --max-new-tokens 0 --greedy");
    CHECK(over_zero.exit_code == 3);
    CHECK(over_zero.out.empty());
  }

  // Out-of-range and negative IDs are rejected before any forward.
  {
    for (const std::string tokens : {"[4294967296]", "[-1]", "[260]"}) {
      const Captured result =
          run(cli, "generate --model '" + model + "' --tokens '" + tokens +
                       "' --max-new-tokens 1 --greedy");
      CHECK(result.exit_code == 3);
      CHECK(result.out.empty());
    }
  }

  // High temperature with a fixed seed lands on EOS after a single forward.
  {
    const Captured result = run(cli, "generate --model '" + model +
                                         "' --tokens '[1,2,3]' --temperature "
                                         "1000 --seed 73 --max-new-tokens 4");
    CHECK(result.exit_code == 0);
    CHECK(result.out.empty());
    CHECK(result.err.find("emitted=0") != std::string::npos);
    CHECK(result.err.find("forward_calls=1") != std::string::npos);
    CHECK(result.err.find("status=eos") != std::string::npos);
  }

  // A valid prompt with max 0 makes zero forwards and emits nothing.
  {
    const Captured result = run(cli, "generate --model '" + model +
                                         "' --tokens '[1,2,3]' "
                                         "--max-new-tokens 0 --greedy");
    CHECK(result.exit_code == 0);
    CHECK(result.out.empty());
    CHECK(result.err.find("emitted=0") != std::string::npos);
    CHECK(result.err.find("forward_calls=0") != std::string::npos);
  }

  if (edgellm::test::failures == 0) {
    std::printf("cli: pass\n");
    return 0;
  }
  std::fprintf(stderr, "cli: %d failures\n", edgellm::test::failures);
  return 1;
}

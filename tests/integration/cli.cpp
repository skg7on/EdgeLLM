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

#include <sys/stat.h>
#include <sys/wait.h>

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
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

void write_file(const std::string &path, const std::string &text) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output << text;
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

// Runs the CLI against a fixture whose manifest is a FIFO, so the child blocks
// opening/reading it; the parent then delivers `signum` and the manifest bytes.
Captured run_blocked_and_signal(const std::string &cli, int signum) {
  namespace fs = std::filesystem;
  const fs::path source =
      fs::path(EDGELLM_SOURCE_DIR) / "fixtures" / "tiny-gqa";
  const fs::path dir =
      fs::temp_directory_path() / ("edgellm-sig-" + std::to_string(::getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir / "weights");
  fs::copy_file(source / "weights/index.json", dir / "weights/index.json");
  fs::copy_file(source / "weights/tensors.bin", dir / "weights/tensors.bin");
  fs::copy_file(source / "manifest.json", dir / "manifest.json");
  const std::string manifest_bytes = slurp((dir / "manifest.json").string());
  fs::remove(dir / "manifest.json");
  ::mkfifo((dir / "manifest.json").c_str(), 0600);

  int out_pipe[2];
  int err_pipe[2];
  if (::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
    return Captured{};
  }

  const pid_t child = ::fork();
  if (child == 0) {
    ::dup2(out_pipe[1], STDOUT_FILENO);
    ::dup2(err_pipe[1], STDERR_FILENO);
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    const std::string model = dir.string();
    const std::string tokens = "[1,2,3]";
    ::execl(cli.c_str(), "edgellm", "generate", "--model", model.c_str(),
            "--tokens", tokens.c_str(), "--max-new-tokens", "2", "--greedy",
            static_cast<char *>(nullptr));
    ::_exit(127);
  }

  ::close(out_pipe[1]);
  ::close(err_pipe[1]);

  // Rendezvous with the child's blocking read, then signal and unblock it.
  // A blocking O_WRONLY open waits for the child's O_RDONLY open.
  const std::string fifo_path = (dir / "manifest.json").string();
  const int fifo_fd = ::open(fifo_path.c_str(), O_WRONLY);
  if (fifo_fd >= 0) {
    ::kill(child, signum);
    const ssize_t written =
        ::write(fifo_fd, manifest_bytes.data(), manifest_bytes.size());
    (void)written;
    ::close(fifo_fd);
  }

  int status = 0;
  int exit_code = -1;
  for (int attempt = 0; attempt < 200; ++attempt) {
    const pid_t reaped = ::waitpid(child, &status, WNOHANG);
    if (reaped == child) {
      exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
      break;
    }
    ::usleep(10000);
  }
  if (exit_code < 0) {
    ::kill(child, SIGKILL);
    ::waitpid(child, &status, 0);
  }

  Captured captured;
  captured.exit_code = exit_code;
  char buffer[4096];
  ssize_t count;
  while ((count = ::read(out_pipe[0], buffer, sizeof(buffer))) > 0) {
    captured.out.append(buffer, static_cast<std::size_t>(count));
  }
  while ((count = ::read(err_pipe[0], buffer, sizeof(buffer))) > 0) {
    captured.err.append(buffer, static_cast<std::size_t>(count));
  }
  ::close(out_pipe[0]);
  ::close(err_pipe[0]);
  fs::remove_all(dir);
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

  // Tokenizer/template lock enforcement: only the checked-in recipe is
  // admitted for text operations, and the manifest's self-reported digest is
  // never trusted.
  {
    namespace fs = std::filesystem;
    const fs::path source =
        fs::path(EDGELLM_SOURCE_DIR) / "fixtures" / "tiny-gqa";
    const fs::path dir =
        fs::temp_directory_path() /
        ("edgellm-m106-" +
         std::to_string(static_cast<long long>(std::time(nullptr))));
    fs::remove_all(dir);
    fs::create_directories(dir / "weights");

    const auto copy_fixture = [&]() {
      fs::copy_file(source / "manifest.json", dir / "manifest.json",
                    fs::copy_options::overwrite_existing);
      fs::copy_file(source / "tokenizer.json", dir / "tokenizer.json",
                    fs::copy_options::overwrite_existing);
      fs::copy_file(source / "weights/index.json", dir / "weights/index.json",
                    fs::copy_options::overwrite_existing);
      fs::copy_file(source / "weights/tensors.bin", dir / "weights/tensors.bin",
                    fs::copy_options::overwrite_existing);
    };

    // Approved recipe: text input works.
    copy_fixture();
    {
      const Captured result = run(cli, "generate --model '" + dir.string() +
                                           "' --prompt 'ok' --max-new-tokens 1 "
                                           "--greedy --text");
      CHECK(result.exit_code == 0);
    }

    // Altered template prefix IDs are rejected.
    {
      copy_fixture();
      nlohmann::json tokenizer =
          nlohmann::json::parse(slurp((dir / "tokenizer.json").string()));
      tokenizer["template"]["prefix_ids"] = {65, 66};
      write_file((dir / "tokenizer.json").string(), tokenizer.dump(2) + "\n");
      const Captured result = run(cli, "generate --model '" + dir.string() +
                                           "' --prompt 'ok' --max-new-tokens 1 "
                                           "--greedy --text");
      CHECK(result.exit_code == 4);
    }

    // The manifest's self-reported tokenizer digest does not authorize a recipe.
    {
      copy_fixture();
      nlohmann::json tokenizer =
          nlohmann::json::parse(slurp((dir / "tokenizer.json").string()));
      tokenizer["template"]["prefix_ids"] = {65, 66};
      write_file((dir / "tokenizer.json").string(), tokenizer.dump(2) + "\n");
      nlohmann::json manifest =
          nlohmann::json::parse(slurp((dir / "manifest.json").string()));
      manifest["digests"]["tokenizer_sha256"] =
          "sha256:"
          "0146d36b853e0c6e24144d5ed302a66667c845c6e2d609bd474206a5a94575ec";
      write_file((dir / "manifest.json").string(), manifest.dump(2) + "\n");
      const Captured result = run(cli, "generate --model '" + dir.string() +
                                           "' --prompt 'ok' --max-new-tokens 1 "
                                           "--greedy --text");
      CHECK(result.exit_code == 4);
    }

    // A missing tokenizer still allows plain token-ID generation; text fails.
    {
      copy_fixture();
      fs::remove(dir / "tokenizer.json");
      const Captured tokens = run(cli, "generate --model '" + dir.string() +
                                           "' --tokens '[1,2,3]' "
                                           "--max-new-tokens 1 --greedy");
      CHECK(tokens.exit_code == 0);
      const Captured text = run(cli, "generate --model '" + dir.string() +
                                         "' --prompt 'ok' --max-new-tokens 1 "
                                         "--greedy");
      CHECK(text.exit_code == 5);
    }

    // A manifest without a BOS token rejects an empty prompt.
    {
      copy_fixture();
      nlohmann::json manifest =
          nlohmann::json::parse(slurp((dir / "manifest.json").string()));
      manifest["tokenizer"]["special_tokens"].erase("bos");
      write_file((dir / "manifest.json").string(), manifest.dump(2) + "\n");
      const Captured result = run(cli, "generate --model '" + dir.string() +
                                           "' --tokens '[]' --max-new-tokens 1 "
                                           "--greedy");
      CHECK(result.exit_code == 3);
    }

    // A manifest EOS that disagrees with the tokenizer rejects text input.
    {
      copy_fixture();
      nlohmann::json manifest =
          nlohmann::json::parse(slurp((dir / "manifest.json").string()));
      manifest["tokenizer"]["special_tokens"]["eos"]["id"] = 258;
      write_file((dir / "manifest.json").string(), manifest.dump(2) + "\n");
      const Captured result = run(cli, "generate --model '" + dir.string() +
                                           "' --prompt 'ok' --max-new-tokens 1 "
                                           "--greedy --text");
      CHECK(result.exit_code == 4);
    }

    fs::remove_all(dir);
  }

  // SIGINT and SIGTERM produce a clean typed exit with zero forwards.
  for (const int signum : {SIGINT, SIGTERM}) {
    const Captured result = run_blocked_and_signal(cli, signum);
    CHECK(result.exit_code == 6);
    CHECK(result.out.empty());
    CHECK(result.err.find("status=cancelled") != std::string::npos);
    CHECK(result.err.find("forward_calls=0") != std::string::npos);
  }

  if (edgellm::test::failures == 0) {
    std::printf("cli: pass\n");
    return 0;
  }
  std::fprintf(stderr, "cli: %d failures\n", edgellm::test::failures);
  return 1;
}

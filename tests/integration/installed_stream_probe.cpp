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

// Test harness probe for T-M1-09.installed: launches the relocated CLI with a
// cleared environment, confirms the first stdout byte arrives while the child
// is still running, then collects the exact bytes and exit status.

#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool write_file(const std::string &path, const std::string &bytes) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  return output.good();
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 8) {
    std::fprintf(stderr,
                 "usage: %s <cli> <path> <home> <tmpdir> <stdout-file> "
                 "<stderr-file> -- <args...>\n",
                 argv[0]);
    return 2;
  }
  const std::string cli = argv[1];
  const std::string path_env = std::string("PATH=") + argv[2];
  const std::string home_env = std::string("HOME=") + argv[3];
  const std::string tmp_env = std::string("TMPDIR=") + argv[4];
  const std::string stdout_file = argv[5];
  const std::string stderr_file = argv[6];
  int arg_index = 7;
  if (std::strcmp(argv[arg_index], "--") != 0) {
    std::fprintf(stderr, "probe: expected -- before CLI arguments\n");
    return 2;
  }
  ++arg_index;

  int out_pipe[2];
  if (::pipe(out_pipe) != 0) {
    std::perror("pipe");
    return 2;
  }
  std::vector<char *> child_argv;
  child_argv.push_back(const_cast<char *>(cli.c_str()));
  for (int index = arg_index; index < argc; ++index) {
    child_argv.push_back(argv[index]);
  }
  child_argv.push_back(nullptr);
  char *envp[] = {const_cast<char *>(path_env.c_str()),
                  const_cast<char *>(home_env.c_str()),
                  const_cast<char *>(tmp_env.c_str()), nullptr};

  const pid_t child = ::fork();
  if (child < 0) {
    std::perror("fork");
    return 2;
  }
  if (child == 0) {
    if (::dup2(out_pipe[1], STDOUT_FILENO) < 0) {
      ::_exit(126);
    }
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    const int err_fd =
        ::open(stderr_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (err_fd >= 0) {
      ::dup2(err_fd, STDERR_FILENO);
      ::close(err_fd);
    }
    ::execve(cli.c_str(), child_argv.data(), envp);
    ::_exit(127);
  }
  ::close(out_pipe[1]);

  std::string output;
  bool alive_at_first_byte = false;
  bool saw_first_byte = false;
  char buffer[4096];
  while (true) {
    const ssize_t count = ::read(out_pipe[0], buffer, sizeof(buffer));
    if (count > 0) {
      if (!saw_first_byte) {
        saw_first_byte = true;
        int status = 0;
        const pid_t reaped = ::waitpid(child, &status, WNOHANG);
        alive_at_first_byte = (reaped == 0);
      }
      output.append(buffer, static_cast<std::size_t>(count));
      continue;
    }
    if (count == 0) {
      break;
    }
    if (errno == EINTR) {
      continue;
    }
    break;
  }
  ::close(out_pipe[0]);

  int status = 0;
  while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {
  }
  const int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  if (!write_file(stdout_file, output)) {
    std::fprintf(stderr, "probe: cannot write %s\n", stdout_file.c_str());
    return 2;
  }
  std::printf("first_byte_alive=%d child_exit=%d\n",
              alive_at_first_byte ? 1 : 0, exit_code);
  return saw_first_byte && alive_at_first_byte && exit_code == 0 ? 0 : 1;
}

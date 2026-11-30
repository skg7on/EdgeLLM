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

#include <edgellm/backend/registry.hpp>
#include <edgellm/version.hpp>

#include <cstdio>
#include <cstring>
#include <iostream>

namespace {

constexpr int kAddendA = 2;
constexpr int kAddendB = 3;

void print_usage(const char *program) {
  std::fprintf(stderr, "usage: %s [--self-test | --version]\n", program);
}

int self_test() {
  edgellm::BackendRegistry registry;
  edgellm::register_mock(registry);

  const auto backend = registry.find("mock");
  if (!backend) {
    std::fprintf(stderr, "error: required mock backend is not registered\n");
    return 1;
  }

  const int sum = kAddendA + kAddendB;
  std::cout << "edgellm " << edgellm::version_string() << '\n';
  std::cout << "backend=" << backend->id << " device=" << backend->device
            << '\n';
  std::cout << "materialized: " << kAddendA << " + " << kAddendB
            << " == " << sum << '\n';
  std::cout << "result=" << sum << '\n';
  return sum == 5 ? 0 : 2;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 1) {
    return self_test();
  }
  if (argc == 2 && std::strcmp(argv[1], "--self-test") == 0) {
    return self_test();
  }
  if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
    std::cout << edgellm::version_string() << '\n';
    return 0;
  }
  print_usage(argv[0]);
  return 64;
}

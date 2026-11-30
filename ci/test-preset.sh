#!/bin/sh
# Copyright 2026 EdgeLLM contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Configure, build, and test one CMake preset.
#
# Usage: ci/test-preset.sh <preset> [extra ctest arguments...]
# Example: ci/test-preset.sh macos-arm64-debug -R '^T-M0-01'

set -eu

if [ "$#" -lt 1 ]; then
  echo "usage: $0 <preset> [extra ctest arguments...]" >&2
  exit 64
fi

preset=$1
shift

cmake --preset "$preset"
cmake --build --preset "$preset"
ctest --preset "$preset" --no-tests=error --output-on-failure "$@"

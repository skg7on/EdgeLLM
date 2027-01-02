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

#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <span>

#include <edgellm/engine.hpp>
#include <edgellm/types.hpp>

#include "generation.hpp"

namespace edgellm::cli {

// Runs one engine-backed generation through the public submit/poll/cancel API.
// Stop-enabled runs use the internal bounded stream handoff so the renderer
// decides a stop before the owner dispatches another forward or settles an
// output-cap/EOS terminal. `is_cancelled` is polled between bounded waits; a
// cancellation or output failure cancels the request, suppresses further
// output and consumes its single terminal before returning.
Result<GenerationRun>
run_engine_generation(Engine &engine, RequestSpec request,
                      OutputRenderer &renderer,
                      const std::function<bool()> &is_cancelled);

// Opt-in bounded execution summary written to `out` when enabled by
// EDGELLM_EXECUTION_RECEIPT=1. Kept separate from the ordinary stats line.
void write_execution_receipt(const Engine &engine,
                             std::span<const TokenId> prompt,
                             const GenerationRun &run, std::ostream &out);

} // namespace edgellm::cli

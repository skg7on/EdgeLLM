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

#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

#include "state/sequence_cursor.hpp"
#include "test_support.hpp"

namespace {

using edgellm::CompletedStep;
using edgellm::Cursor;
using edgellm::Sequence;
using edgellm::StatusCode;
using edgellm::TokenId;

// Five-token prompt, chunks 2/2/1, then one decode step.
void test_two_two_one_progression() {
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;

  CompletedStep chunk1{/*query_count=*/2, /*emitted_token=*/false,
                       /*terminal=*/false};
  CHECK(seq.value().commit(chunk1).has_value());
  const Cursor &c = seq.value().cursor();
  CHECK(c.committed_kv == 2 && c.history_len == 5 && c.emitted == 0);

  CompletedStep chunk2{2, false, false};
  CHECK(seq.value().commit(chunk2).has_value());
  CHECK(c.committed_kv == 4 && c.history_len == 5 && c.emitted == 0);

  CompletedStep final_chunk{1, true, false};
  CHECK(seq.value().commit(final_chunk).has_value());
  CHECK(c.committed_kv == 5 && c.history_len == 6 && c.emitted == 1);

  CompletedStep decode{1, true, false};
  CHECK(seq.value().commit(decode).has_value());
  CHECK(c.committed_kv == 6 && c.history_len == 7 && c.emitted == 2);
}

void test_emit_before_frontier_rejected() {
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;
  // Emitting after the first of three prompt chunks is not the frontier.
  CompletedStep early_emit{2, true, false};
  auto result = seq.value().commit(early_emit);
  CHECK(!result.has_value());
  if (!result)
    CHECK(result.error().code() == StatusCode::invalid_argument);
}

void test_over_commit_rejected() {
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;
  CompletedStep too_many{4, false, false}; // would exceed history_len == 3
  CHECK(!seq.value().commit(too_many).has_value());
}

void test_empty_prompt_rejected() {
  CHECK(!Sequence::from_prompt({}).has_value());
}

void test_replay_without_duplicate_emit() {
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;

  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{1, true, false}).has_value());
  // State is (committed=5, history=6, emitted=1).
  CHECK(seq.value().cursor().committed_kv == 5);
  CHECK(seq.value().cursor().emitted == 1);

  // A failed append invalidates the KV back to 0 without touching emitted.
  CHECK(seq.value().invalidate_kv(0).has_value());
  CHECK(seq.value().cursor().committed_kv == 0);
  CHECK(seq.value().cursor().history_len == 6);
  CHECK(seq.value().cursor().emitted == 1);

  // Replay the prompt: no emit at any intermediate or frontier step.
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(seq.value().commit(CompletedStep{1, false, false}).has_value());
  CHECK(seq.value().cursor().committed_kv == 5);
  CHECK(seq.value().cursor().emitted == 1); // not re-emitted

  // Re-processing the already-emitted token reaches the frontier again; the
  // next emit is the second generated token, never a repeat of the first.
  CHECK(seq.value().commit(CompletedStep{1, true, false}).has_value());
  CHECK(seq.value().cursor().committed_kv == 6);
  CHECK(seq.value().cursor().history_len == 7);
  CHECK(seq.value().cursor().emitted == 2);
}

void test_terminal_suppresses_further_work() {
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;
  CHECK(seq.value().commit(CompletedStep{3, false, true}).has_value());
  CHECK(seq.value().terminal());
  // No commit is allowed after a terminal step.
  CHECK(!seq.value().commit(CompletedStep{1, false, false}).has_value());
}

void test_prepare_commit() {
  auto seq = Sequence::from_prompt({1, 2, 3});
  CHECK(seq.has_value());
  if (!seq)
    return;

  // Preparation alone changes no state; publish applies the transition.
  auto prepared = seq.value().prepare_commit(CompletedStep{3, false, true});
  CHECK(prepared.has_value());
  if (prepared) {
    CHECK(seq.value().cursor().committed_kv == 0);
    CHECK(!seq.value().terminal());
    std::move(prepared.value()).publish();
    CHECK(seq.value().cursor().committed_kv == 3);
    CHECK(seq.value().terminal());
  }

  // An invalid prepared step is rejected and leaves the state unchanged.
  auto seq2 = Sequence::from_prompt({1, 2, 3});
  CHECK(seq2.has_value());
  if (seq2) {
    CHECK(!seq2.value()
               .prepare_commit(CompletedStep{4, false, false})
               .has_value());
    CHECK(seq2.value().cursor().committed_kv == 0);
  }
}

// Evidence instrumentation (M1.05 Task 4): the machine-readable cursor trace
// captured for artifacts/M1/M1.05/cursor_trace.txt. It runs only with --trace;
// the default no-argument run above is unchanged.
void print_cursor(const char *tag, const Cursor &cursor) {
  std::printf("%s committed=%u history=%u emitted=%u\n", tag,
              cursor.committed_kv, cursor.history_len, cursor.emitted);
}

void trace_cursor() {
  // Five-token prompt, chunks 2/2/1, then one decode step.
  auto seq = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(seq.has_value());
  if (!seq)
    return;
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  print_cursor("cursor_2_2_1_chunk1", seq.value().cursor());
  CHECK(seq.value().commit(CompletedStep{2, false, false}).has_value());
  print_cursor("cursor_2_2_1_chunk2", seq.value().cursor());
  CHECK(seq.value().commit(CompletedStep{1, true, false}).has_value());
  print_cursor("cursor_2_2_1_chunk3", seq.value().cursor());
  CHECK(seq.value().commit(CompletedStep{1, true, false}).has_value());
  print_cursor("cursor_2_2_1_decode", seq.value().cursor());

  // Replay: a failed append invalidates the KV but keeps emitted/history, so
  // re-processing the prompt reaches the frontier without re-emitting the first
  // token; the next emit is the second generated token.
  auto replay = Sequence::from_prompt({1, 2, 3, 4, 5});
  CHECK(replay.has_value());
  if (!replay)
    return;
  CHECK(replay.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(replay.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(replay.value().commit(CompletedStep{1, true, false}).has_value());
  CHECK(replay.value().invalidate_kv(0).has_value());
  print_cursor("cursor_replay_invalidated", replay.value().cursor());
  CHECK(replay.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(replay.value().commit(CompletedStep{2, false, false}).has_value());
  CHECK(replay.value().commit(CompletedStep{1, false, false}).has_value());
  print_cursor("cursor_replay_frontier", replay.value().cursor());
  CHECK(replay.value().commit(CompletedStep{1, true, false}).has_value());
  print_cursor("cursor_replay_next", replay.value().cursor());

  // Terminal: an EOS/max-output step suppresses all further work.
  auto term = Sequence::from_prompt({1, 2, 3});
  CHECK(term.has_value());
  if (!term)
    return;
  CHECK(term.value().commit(CompletedStep{3, false, true}).has_value());
  std::printf("cursor_terminal terminal=%d\n", term.value().terminal() ? 1 : 0);
  const bool further_allowed =
      term.value().commit(CompletedStep{1, false, false}).has_value();
  CHECK(!further_allowed);
  std::printf("cursor_terminal further_commit_allowed=%d\n",
              further_allowed ? 1 : 0);
}

} // namespace

int main(int argc, char **argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--trace") {
      trace_cursor();
      if (edgellm::test::failures == 0)
        return 0;
      std::fprintf(stderr, "sequence_cursor trace: %d failures\n",
                   edgellm::test::failures);
      return 1;
    }
  }
  test_two_two_one_progression();
  test_emit_before_frontier_rejected();
  test_over_commit_rejected();
  test_empty_prompt_rejected();
  test_replay_without_duplicate_emit();
  test_terminal_suppresses_further_work();
  test_prepare_commit();
  if (edgellm::test::failures == 0) {
    std::printf("sequence_cursor: pass\n");
    return 0;
  }
  std::fprintf(stderr, "sequence_cursor: %d failures\n",
               edgellm::test::failures);
  return 1;
}

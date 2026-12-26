# M1.05 — Dense KV growth and committed token cursor: gate evidence

> **Raw evidence pruned.** Raw test log `ctest.log` was pruned from this
> directory; summary evidence is retained and the raw snapshot remains in git
> history at `a10986191b50c7a2aa023885943c488def8ff027`.

This directory records the evidence for the M1.05 acceptance gate. M1.05 is a
pure-dense, single-request package: a portable `Sequence` cursor advances on
completed steps (2/2/1 prompt chunking, decode, replay, terminal), and the MLX
`DenseCache`/`DenseAppend`/`commit_step` grow geometrically and clamp to the
configured context while every reservation stays inside the `LocalBudget`.
No real model weights are required; the real-model KV path lands in M1.06.

## Revision and inputs

| Field | Value |
| --- | --- |
| Revision (`git rev-parse HEAD`) | `31f1dc6abfb914fdf0d2eddf8e7c8fc7e38e7771` |
| Target | `apple-m5`, macOS ARM64, native MLX |
| Cursor contract | `src/state/sequence_cursor.{hpp,cpp}` (`Sequence`, `Cursor`, `CompletedStep`) |
| Dense cache | `backends/mlx/cache/dense_cache.{hpp,cpp}` (`DenseCache`, `DenseAppend`, `commit_step`) |
| Budget | `src/state/local_budget.hpp` (`LocalBudget`, `MemoryEstimate`) |
| Tests | `tests/unit/sequence_cursor.cpp` (`T-M1-05.cursor`), `tests/integration/dense_cache.cpp` (`T-M1-05.dense`) |

## Commands

```sh
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M1-05' \
  > artifacts/M1/M1.05/ctest.log 2>&1

# Evidence instrumentation (new flags; the default no-arg run is unchanged)
build/macos-arm64-debug/edgellm_m1_sequence_cursor --trace \
  > artifacts/M1/M1.05/cursor_trace.txt 2>&1
build/macos-arm64-debug/edgellm-m1-dense-cache --report \
  > /tmp/m1_05_report.txt 2>&1   # raw values folded into memory.json
```

The two test binaries keep their default behavior: with no arguments they print
`sequence_cursor: pass` / `dense_cache: pass` and CTest is unchanged. The
`--trace`/`--report` flags add machine-readable `key=value` stdout only.

## Results

| Check | Test (binary) | Result |
| --- | --- | --- |
| `cursor-2-2-1` | `T-M1-05.cursor` `test_two_two_one_progression` | PASS |
| `cursor-replay` | `T-M1-05.cursor` `test_replay_without_duplicate_emit` | PASS |
| `cursor-terminal` | `T-M1-05.cursor` `test_terminal_suppresses_further_work` | PASS |
| `dense-growth-boundary` | `T-M1-05.dense` `test_growth_boundaries` | PASS |
| `dense-exact-cap` | `T-M1-05.dense` `test_exact_and_one_byte_under_cap` | PASS |
| `dense-one-byte-under-cap` | `T-M1-05.dense` `test_exact_and_one_byte_under_cap` | PASS |
| `dense-delayed-completion` | `T-M1-05.dense` `test_delayed_completion_keeps_old_roots` | PASS |
| `dense-forced-failure` | `T-M1-05.dense` `test_forced_failure_aborts_and_preserves_state` | PASS |

Both test packages passed (`2/2`, `100%`).

## Cursor trace

`cursor_trace.txt` records the ordered `(committed_kv, history_len, emitted)`
tuples for a five-token prompt chunked 2/2/1 followed by one decode step:

```text
(2,5,0) -> (4,5,0) -> (5,6,1) -> (6,7,2)
```

A sampled token is emitted but its KV is not committed until the next step: the
frontier chunk of 1 emits the first token at `(5,6,1)`, and the decode commits
`committed_kv=6` and emits the second at `(6,7,2)`. The same file records the
replay path (invalidate to 0, re-reach the frontier without re-emitting, emit
the second token) and the terminal path (further commits rejected).

## Memory figures

`memory.json` records the values measured by `--report` for a capacity-4 cache
with the tiny M1.05 config (`max_context=64`, `num_layers=1`, `heads_kv=2`,
`head_dim=8`, `dtype_bytes=2`, 64 bytes/slot): appends 0->2->4 then a 1-slot
append that grows 4->8 to committed=5.

| Field | Bytes |
| --- | --- |
| Prefix bytes re-copied on publish (`bytes_moved`) | 384 |
| Final capacity (slots) | 8 |
| `LocalBudget` charged resident at the in-flight grow peak | 512 |
| `LocalBudget` reserved peak temp at the in-flight grow peak | 256 |

The budget figures are sampled immediately after the grow reservation and
before `publish()`, the moment both the new resident buffer and the retained old
buffer coexist. The exact-cap boundary is `bytes(4) + (bytes(8)-bytes(4)) +
bytes(4) = 768`; one byte under (767) makes the grow reservation fail with
`resource_exhausted` (both cases asserted in `test_exact_and_one_byte_under_cap`).

## Evidence states

| Environment | State | Note |
| --- | --- | --- |
| macOS ARM64 (local, M5) | PASS | Commands above. |
| Linux ARM64 (`ubuntu-24.04-arm`, GitHub Actions) | NOT_RUN | The MLX dense cache is Apple-only; the portable cursor half runs in the PR workflow. |

## Deferred findings (for M1.06)

Non-blocking items surfaced during review and deferred to the M1.06 driver, which is the first production caller:

- **`commit_step` publishes before validating the step** (`backends/mlx/cache/dense_cache.cpp`). `append.publish()` advances `cache.committed_` before `Sequence::commit(step)` validates, and `step.query_count` is not checked against the append's write range — an invalid step could advance the cache but not the cursor with no rollback. Plan-mandated; no reachable trigger in M1.05 (every call site is a test passing valid steps). M1.06's driver must validate the step against the `Sequence` before `reserve_append`, or assert `step.query_count == write_end - write_begin`.
- **KV dtype is not distinguished** — `DenseConfig::dtype_bytes` maps `2 -> float16` and any other value to `float16`; `DenseCache::create` does not validate `dtype_bytes ∈ {2,4}` or `initial_capacity <= max_context` / non-zero dimensions. A real KV dtype enum (FP16 vs BF16) is needed before the real-model path.
- **`publish` validates only the candidate layer count**, not per-array shape/dtype.
- **Coverage gaps** (all behavior correct by inspection, not yet pinned): contiguity rejection (`prior_kv != committed_`), `query_count == 0`, `max_context` clamp, `terminal && emitted_token` rejection, and the `commit_step` publish-failure → `abort` branch.
- **`gate.json` omits two test rows** (`test_publish_advances_committed`, `test_commit_step_advances_cursor`); they pass in the test run recorded above but are not individually gated.

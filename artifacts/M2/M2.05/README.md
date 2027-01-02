# M2.05 Deterministic mock replay and lifecycle qualification

**Status:** PASS on `apple-m5` (macOS ARM64 debug and release, MLX disabled
for the replay/sanitizer rows; MLX device controls recorded separately) and
on `linux-arm64` (GitHub Actions native ARM64 debug, release, ASan/UBSan and
TSan).

**Scope.** Prove issue #22: a finite-memory mock with deterministic costs,
fault injection and stable event ordering drives the real engine under
virtual time; identical seeds replay to byte-identical ordered transitions;
an injected illegal reclaim is detected; at least 100,000 distinct seeded
executed operations run per qualification run; concurrent producer, reader,
cancel and shutdown stress drains cleanly on CPU and mock backends.

## Source and raw revisions

- Code revision tested by CI and local presets: `d70e118506ab511b0db36108b0800116abf9403a` (addresses PR #113
  second-round review findings).
- Plan: `docs/superpowers/plans/2026-12-28-m2-05-deterministic-mock-replay.md`.
- Raw snapshot commit: `7ca530bd6b4aebc98844ec3dbe8d2a151bf0d27a` (complete raw logs, inventories,
  JUnit XML, structured summaries, red controls, minimal witness and
  environment records under `artifacts/M2/M2.05/raw/`). Raw files are pruned
  from this summary tree and retrievable from git history.
- Linux ARM64 CI run: https://github.com/skg7on/EdgeLLM/actions/runs/53227598313 (success at head d70e118506ab511b0db36108b0800116abf9403a; all four presets, M2.05 job and the
  existing preset job).

## Commands

```sh
# Local (Apple M5, native ARM64):
cmake --preset macos-arm64-debug -DEDGELLM_MLX=OFF \
  -DPython3_EXECUTABLE="$REPO_ROOT/.venv/bin/python"
cmake --build --preset macos-arm64-debug
EDGELLM_M205_RESULTS=artifacts/ci/macos-arm64-debug/m205 \
  ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -V \
  -R '^T-M2-05[.]' --output-junit artifacts/ci/macos-arm64-debug/m205/tests.xml
python3 ci/check-m205.py --preset macos-arm64-debug \
  --results artifacts/ci/macos-arm64-debug/m205

# Release preset and manifest check:
cmake --preset macos-arm64-release -DEDGELLM_MLX=OFF \
  -DPython3_EXECUTABLE="$REPO_ROOT/.venv/bin/python"
cmake --build --preset macos-arm64-release
EDGELLM_M205_RESULTS=artifacts/ci/macos-arm64-release/m205 \
  ctest --preset macos-arm64-release --no-tests=error --output-on-failure -V \
  -R '^T-M2-05[.]' --output-junit artifacts/ci/macos-arm64-release/m205/tests.xml
python3 ci/check-m205.py --preset macos-arm64-release \
  --results artifacts/ci/macos-arm64-release/m205
python3 ci/check-m205.py --manifest artifacts/M2/M2.05/gate-inputs.json

# MLX predecessor device controls (separate from CPU/mock sanitizer rows):
cmake --preset macos-arm64-debug -DEDGELLM_MLX=ON \
  -DPython3_EXECUTABLE="$REPO_ROOT/.venv/bin/python"
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R \
  '^T-M2-(02[.]mlx_registration|03[.]mlx_fence|04[.]footprint)$'

# Validate the exact sanitized archived bytes of every preset:
for p in macos-arm64-debug macos-arm64-release linux-arm64-debug \
         linux-arm64-release linux-arm64-asan linux-arm64-tsan; do
  d=$(mktemp -d)
  git archive 7ca530bd6b4aebc98844ec3dbe8d2a151bf0d27a "artifacts/M2/M2.05/raw/$p" | tar -x -C "$d"
  python3 ci/check-m205.py --preset "$p" \
    --results "$d/artifacts/M2/M2.05/raw/$p"
done
```
`REPO_ROOT` names the checkout that carries `.venv` (offline tooling only).
The sanitized raw archive has no user paths or unescaped placeholders; each
`check-m205.py --preset ... --results ...` validation in the package was run
against those exact archived bytes before this summary was written.

## Seed replay and minimization examples

```sh
tool=build/macos-arm64-debug/edgellm_trace_replay
profile=configs/test_profiles/lifecycle.json
"$tool" qualify --profile "$profile" --out build/macos-arm64-debug/m205
"$tool" minimize --profile "$profile" \
  --input artifacts/M2/M2.05/raw/minimal-witness/original-fixture.json \
  --out /tmp/minimal.json
"$tool" replay --profile "$profile" --input /tmp/minimal.json
```

`qualify` runs the fixed seeds `1801, 2003, 2004, 2005` with at least 25,000
distinct executed eligible operations each twice from independent generator
state and reports `distinct_actions=100493 qualifies=1 ok=1`. Dispatch
accounting is explicit: 196,222 attempts = 100,493 executed + 4 typed
rejections + 51,675 skipped inputs + 44,050 empty live polls, with 53,055
generated internal events. Waiting is not counted: a 100,001-input live
pending-request poll test executes 1 action, reports 100,000 empty polls
separately and does not qualify, and the 100,000-input stale padding test
executes 1 and skips 99,999. Nightly adds one fresh 64-bit seed with a
100,000-action floor via `EDGELLM_M205_NIGHTLY_SEED`; the drawn seed is
written before testing to `artifacts/ci/m205/nightly-seed.txt`. The manual
nightly reproduction with fresh seed `180120260101` executes 100,242 eligible
actions for that seed (200,735 distinct total across all five seeds; 392,264
attempts, 5 rejections, 103,632 skipped, 87,892 empty polls, 105,985
generated events). `replay` returns exit code 1 for a reproduced invariant
violation or divergence (the minimized negative control and the saved failure
fixtures) and 0 for a clean fixture. `minimize` reduces the 7-action fixture
to 2 actions with `predecessor_passes=true`, `no_removable_action=true` and
`reduction_complete=true`; replay of the reduced fixture reproduces
`reclaim_while_leased`. Wrong-target and dangling-injection fixtures are
rejected; the serialized failure fixture carries the second-pass comparison
recipe, minimizes from its decoded inputs, and both the failure fixture and
the serialized minimized output reproduce through the CLI. A later failure at
episode index 15 preserves only that trimmed episode through the first bad
observation and minimizes through the CLI.

## Second-round review fixes verified in this refresh

- **Operation floor excludes waiting:** live pending-request poll timeouts are
  reported separately as `empty_polls`, never as executed operations; fresh
  bounded episodes are generated until each seed clears 25,000 executed
  inputs; a repeated-poll negative control proves 100,000 timeouts cannot
  qualify.
- **Release authority and ownership:** the checker tracks claimed command
  leases separately from transferred KV ownership with exact request, command
  and device identity. Rollback after acceptance, teardown for an unknown or
  foreign device, a fence with a mismatched request generation and closing an
  accepted write before its fence are rejected; legal pre-acceptance OOM
  temporary storage closes and rolls back cleanly.
- **Reproducible divergence and preserved failures:** the second-pass
  comparison recipe is serialized in fixtures; `replay` runs both passes for
  divergence signatures; failure fixtures retain the failing episode through
  the first bad observation, verify write/decode before claiming preservation,
  propagate write errors, and keep failures under `EDGELLM_M205_RESULTS`
  (including nightly failures).
- **Trace codec fidelity:** reservation amounts, allocation capacity and proof
  identity bits are preserved in the strict trace schema; a fresh checker
  gives identical results before and after serialization for five engine
  scenarios and a mutated illegal-reclaim trace.
- **In-admission stress witness:** a test hook inside `Ingress::accept` counts
  actual in-admission overlap and holds one in-progress submit across the
  shutdown closure with typed rejection; a serialized-submit control fails the
  overlap assertion on both backends while the owner publication audit and
  post-close rejection remain enforced.
- **Continuous evidence rules:** the prior-round dispatch accounting,
  readiness identity and virtual cost, independent lease/fence proof,
  failure minimization, shutdown race and sink/fault/archive checks remain
  covered by the focused suite and structured summaries.

## Red and green outcomes

Red controls are preserved under the raw snapshot at
`artifacts/M2/M2.05/raw/red-controls/`:

- Task 1: permissive checker accepted the illegal reclaim (captured).
- Task 2: insertion-order queue failed class ordering (captured).
- Task 3: disabled device cap allocated past the limit (captured).
- Task 5: reducer returning the full input failed the removable-action check
  (captured).
- Task 6: dropped release acknowledgement left a live handle (captured).
- Task 7: count-only validator accepted skipped/mutated results (captured).

Green outcomes on every required native ARM64 preset: eight portable
`T-M2-05.` cases (`clock`, `evidence`, `faults`, `invariants`, `minimize`,
`qualification`, `replay`, `stress`) executed once each without skips or
failure; no MLX case in the portable inventory; all predecessor cases
(`T-M2-01.*` through `T-M2-04.*`) pass the prior filter; structured
summaries pass `ci/check-m205.py`. The qualification summary reports 100,493
distinct executed seeded operations per run, matching input and trace digests
across both passes, complete coverage buckets, and explicit
attempts/executed/rejected/skipped/empty-poll accounting. The stress summary
reports 32 rounds for both `mock` and `cpu_ref` on both Apple and Linux, owner
publications matching accepted IDs, zero missing/duplicate/unknown owner
terminals, 32 typed post-closure rejections and 32 in-progress closure
rejections per backend with zero accepts, witnessed in-admission concurrency
of 3, a serialized-control overlap assertion rejection on both backends, and
zero repeated positions, post-terminal events, duplicate terminals, surviving
handles, live bytes or double releases.

## Sanitizer coverage

Linux ARM64 ASan/UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`,
`halt_on_error=1`, leak detection) and TSan (`-fsanitize=thread`,
`halt_on_error=1`) are built and run as separate presets in the workflow;
actual compiler flags are captured from `compile_commands.json` into
`environment.json` and validated, and captured logs are scanned for
sanitizer diagnostics. The qualification timeout is 3600 s with measured
Linux ARM64 durations of 287 s (debug), 61 s (release), 870 s (ASan/UBSan)
and 1348 s (TSan). Apple silicon macOS presets run the same portable cases
with MLX disabled; the MLX-enabled run is recorded separately as the
predecessor device controls and is not counted as a CPU/mock sanitizer row.

## Limitations and review status

- Real installed Qwen model capacity and Linux embedding are M2.06/M7 work;
  this package qualifies the portable mock/CPU replay and concurrency
  paths only.
- The qualification campaign exercises seeded bounded episodes with fixed
  special coverage episodes (including a saturated five-arrival episode with
  a typed capacity rejection) plus generated waves and explicit reader/control
  actions; stale, mismatched and empty-poll inputs are reported separately and
  never count toward the executed floor.
- Network-hosted Linux sanitizer results depend on the recorded CI run;
  unavailable device rows are recorded as `NOT_RUN`, never `PASS`.
- PR #113 second-round review findings were addressed in `d70e118506ab511b0db36108b0800116abf9403a` and the evidence was
  refreshed at raw snapshot `7ca530bd6b4aebc98844ec3dbe8d2a151bf0d27a`;
  backend-owner review and M2 acceptance closeout remain with issue #21.

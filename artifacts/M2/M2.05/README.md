# M2.05 Deterministic mock replay and lifecycle qualification

**Status:** PASS on `apple-m5` (macOS ARM64 debug and release, MLX disabled
for the replay/sanitizer rows; MLX device controls recorded separately) and
on `linux-arm64` (GitHub Actions native ARM64 debug, release, ASan/UBSan and
TSan).

**Scope.** Prove issue #22: a finite-memory mock with deterministic costs,
fault injection and stable event ordering drives the real engine under
virtual time; identical seeds replay to byte-identical ordered transitions;
an injected illegal reclaim is detected; at least 100,000 distinct seeded
operations execute per qualification run; concurrent producer, reader,
cancel and shutdown stress drains cleanly on CPU and mock backends.

## Source and raw revisions

- Code revision tested by CI and local presets: `5e5ec3523e75c2730c1ba66507775eb196888ff5` (addresses PR #113
  review findings).
- Plan: `docs/superpowers/plans/2026-12-28-m2-05-deterministic-mock-replay.md`.
- Raw snapshot commit: `53371ca1172fb3abb285fffca634b035c18ff2a4` (complete raw logs, inventories,
  JUnit XML, structured summaries, red controls, minimal witness and
  environment records under `artifacts/M2/M2.05/raw/`). Raw files are pruned
  from this summary tree and retrievable from git history.
- Linux ARM64 CI run: https://github.com/skg7on/EdgeLLM/actions/runs/53149494989 (success at head 5e5ec3523e75c2730c1ba66507775eb196888ff5; all four presets, M2.05 job and the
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
  git archive 53371ca1172fb3abb285fffca634b035c18ff2a4 "artifacts/M2/M2.05/raw/$p" | tar -x -C "$d"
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
distinct eligible operations each twice from independent generator state and
reports `distinct_actions=101628 qualifies=1 ok=1`. Dispatch accounting is
explicit: 172,120 attempts = 101,628 executed + 4 typed rejections + 70,488
skipped inputs, with 10,307 generated internal events; stale padding cannot
inflate the executed count (a 100,000-input padding test executes 1 and skips
99,999, so it does not qualify). Nightly adds one fresh 64-bit seed with a
100,000-action floor via `EDGELLM_M205_NIGHTLY_SEED`; the drawn seed is
written before testing to `artifacts/ci/m205/nightly-seed.txt`. The manual
nightly reproduction with fresh seed `180120260101` executes 100,255 eligible
actions for that seed (201,883 distinct total across all five seeds; 337,482
attempts, 5 rejections, 135,594 skipped, 20,302 generated events). `replay`
returns exit code 1 for a reproduced invariant violation (the minimized
negative control) and 0 for a clean fixture. `minimize` reduces the 7-action
fixture to 2 actions with `predecessor_passes=true`,
`no_removable_action=true` and `reduction_complete=true`; replay of the
reduced fixture reproduces `reclaim_while_leased`. Wrong-target and
dangling-injection fixtures are rejected, and the failure-preservation path
keeps the episode input, both traces and the differing field before
minimization.

## Review fixes verified in this refresh

- **Dispatch accounting:** each input action has an explicit
  executed/rejected/skipped outcome reported after dispatch; skipped inputs
  and generated internal events are reported separately.
- **Readiness identity and virtual cost:** readiness is scheduled from the
  accepted command and checked cost, stale or early `DeviceReadyAction` inputs
  are skipped, elapsed virtual time is measured, and the expired 2-token
  prompt at deadline 50 ns with a stale ready at 1 ns emits zero tokens.
- **Independent lease/fence proof:** owner acceptance and fence proof are
  observed at their real boundaries; the checker validates the full proof
  identity, physical cap and final-drain obligations, with negative controls
  for wrong proof identity, peak over cap and active grants at final drain.
- **Failure preservation:** the first failing episode and differing field are
  preserved before reduction, references are validated before reporting a
  successful reduction, and a moved `target_arrival` is rejected.
- **Shutdown race and terminal counts:** a gated producer crosses the shutdown
  closure barrier and must receive a typed `cancelled` rejection; two racing
  producers witness at least two concurrent submits; owner publications are
  independently audited per accepted request ID (including detached readers)
  and negative controls cover missing, duplicate, unknown, duplicate-reader
  and post-terminal deliveries.
- **Faults and sink errors:** missed mandatory fault rules fail the run,
  stable logical request/step fault binding is tested across slot reuse, and
  observation drain errors plus advertised sink drops fail the run.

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
summaries pass `ci/check-m205.py`. The qualification summary reports 101,628
distinct executed seeded operations per run, matching input and trace digests
across both passes, complete coverage buckets, and explicit
attempts/executed/rejected/skipped accounting. The stress summary reports 32
rounds for both `mock` and `cpu_ref` on both Apple and Linux, owner
publications matching accepted IDs, zero missing/duplicate/unknown owner
terminals, 32 typed post-closure rejections per backend with zero
post-closure accepts, witnessed simultaneous submits >= 2, and zero repeated
positions, post-terminal events, duplicate terminals, surviving handles,
live bytes or double releases.

## Sanitizer coverage

Linux ARM64 ASan/UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`,
`halt_on_error=1`, leak detection) and TSan (`-fsanitize=thread`,
`halt_on_error=1`) are built and run as separate presets in the workflow;
actual compiler flags are captured from `compile_commands.json` into
`environment.json` and validated, and captured logs are scanned for
sanitizer diagnostics. Apple silicon macOS presets run the same portable
cases with MLX disabled; the MLX-enabled run is recorded separately as the
predecessor device controls and is not counted as a CPU/mock sanitizer row.

## Limitations and review status

- Real installed Qwen model capacity and Linux embedding are M2.06/M7 work;
  this package qualifies the portable mock/CPU replay and concurrency
  paths only.
- The qualification campaign exercises seeded bounded episodes with fixed
  special coverage episodes (including a saturated five-arrival episode with
  a typed capacity rejection) plus generated waves and explicit reader/control
  actions; stale or mismatched inputs are reported as skipped and never count
  toward the executed floor.
- Network-hosted Linux sanitizer results depend on the recorded CI run;
  unavailable device rows are recorded as `NOT_RUN`, never `PASS`.
- PR #113 review findings were addressed in `5e5ec3523e75c2730c1ba66507775eb196888ff5` and the evidence was
  refreshed; backend-owner review and M2 acceptance closeout remain with
  issue #21.

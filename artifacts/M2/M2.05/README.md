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

- Code revision tested by CI and local presets: `884449b8d2dc516a1c222370c52c12a69ad6fef8`.
- Plan: `docs/superpowers/plans/2026-12-28-m2-05-deterministic-mock-replay.md`.
- Raw snapshot commit: `da76a9c680fe3518b49946f264c75668f87f4271` (complete raw logs, inventories,
  JUnit XML, structured summaries, red controls, minimal witness and
  environment records under `artifacts/M2/M2.05/raw/`). Raw files are pruned
  from this summary tree and retrievable from git history.
- Linux ARM64 CI run: https://github.com/skg7on/EdgeLLM/actions/runs/53140385482 (success at head 884449b8d2dc516a1c222370c52c12a69ad6fef8) (all four presets, M2.05 job and the
  existing preset job).

## Commands

```sh
# Local (Apple M5, native ARM64):
cmake --preset macos-arm64-debug -DEDGELLM_MLX=OFF \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-debug
EDGELLM_M205_RESULTS=artifacts/ci/macos-arm64-debug/m205 \
  ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -V \
  -R '^T-M2-05[.]' --output-junit artifacts/ci/macos-arm64-debug/m205/tests.xml
python3 ci/check-m205.py --preset macos-arm64-debug \
  --results artifacts/ci/macos-arm64-debug/m205

# Release preset and manifest check:
cmake --preset macos-arm64-release -DEDGELLM_MLX=OFF \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-release
EDGELLM_M205_RESULTS=artifacts/ci/macos-arm64-release/m205 \
  ctest --preset macos-arm64-release --no-tests=error --output-on-failure -V \
  -R '^T-M2-05[.]' --output-junit artifacts/ci/macos-arm64-release/m205/tests.xml
python3 ci/check-m205.py --preset macos-arm64-release \
  --results artifacts/ci/macos-arm64-release/m205
python3 ci/check-m205.py --manifest artifacts/M2/M2.05/gate-inputs.json

# MLX predecessor device controls (separate from CPU/mock sanitizer rows):
cmake --preset macos-arm64-debug -DEDGELLM_MLX=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R \
  '^T-M2-(02[.]mlx_registration|03[.]mlx_fence|04[.]footprint)$'
```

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

`qualify` runs the fixed seeds `1801, 2003, 2004, 2005` with 25,000 distinct
actions each (100,000 total) twice from independent generator state and
reports `distinct_actions=100000 qualifies=1 ok=1`. Nightly adds one fresh
64-bit seed with 100,000 actions via `EDGELLM_M205_NIGHTLY_SEED`; the drawn
seed is written before testing to `artifacts/ci/m205/nightly-seed.txt`.
`replay` returns exit code 1 for a reproduced invariant violation (the
minimized negative control) and 0 for a clean fixture. `minimize` previously
reduced the 7-action fixture to 2 actions (the target arrival and the
device-ready that materializes and leases its KV root), with
`predecessor_passes=true`, `no_removable_action=true` and
`reduction_complete=true`; replay of the reduced fixture reproduces
`reclaim_while_leased`.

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
summaries pass `ci/check-m205.py`. The qualification summary reports
100,000 distinct seeded actions per run, matching input and trace digests
across both passes, complete coverage buckets, and the stress summary
reports 32 rounds for both `mock` and `cpu_ref` with zero repeated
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
- The qualification campaign exercises seeded episodes with fixed special
  coverage episodes plus generated waves and explicit stale reader/control
  pads; all actions execute through the real runner dispatch and ledger.
- Network-hosted Linux sanitizer results depend on the recorded CI run;
  unavailable device rows are recorded as `NOT_RUN`, never `PASS`.
- Lifetime changes were reviewed within the package; backend-owner review
  and M2 acceptance closeout remain with issue #21.

# M2.06 installed embedding API, engine-backed CLI and gate summary

**Work package:** M2.06 (issue #23)
**Tested code revision:** `1f6708c80d676ba7741b5380b0eb049b4c130bfc`
**Rolled-up decision:** `NOT_RUN` (required native Linux ARM64 and real Qwen
snapshot rows are not yet executed; the claim remains open).

## Implemented slices

- **Portable package:** relocatable `EdgeLLM::core` export with internal
  supporting targets, relocated external `find_package` consumer and
  missing-config negative control (`T-M2-06.installed`).
- **Public embedding API:** `EngineConfig`, `ModelConfig`/`KvPrecision`,
  `Engine::create`/`load_model`, `ModelHandle`, shared startup path, embedding
  example and lifetime contracts (`T-M2-06.api`).
- **Shutdown and bounded lifetimes:** held-fence timeout/retry with seven live
  identities and a relocated-release negative control (`T-M2-06.shutdown`);
  100 public mock lifetimes with in-flight cancellation and balanced grants
  (`T-M2-06.cycles`).
- **Engine streaming and CLI:** stop-decision handoff, deferred cap/EOS
  terminals, explicit retain-EOS policy, engine execution receipts
  (`T-M2-06.stream`, `T-M2-06.tiny_cli`).
- **Probe and snapshot resolution:** `edgellm probe`, shared backend/KV
  selection, MLX embedded-lock snapshot resolution, shared `qwen_profile`
  validation, quote/load accounting with retained embedding
  (`T-M2-06.probe`; `T-M2-06.mlx_load` compiled, NOT_RUN locally).
- **Physical MLX Qwen transactions:** capacity-sized dense buffers with
  128→256 slot growth, incremental forward with immutable source prefix,
  fence root geometry/dtype audit and wrong-dtype fault
  (`T-M2-06.mlx_dense` compiled, NOT_RUN locally).
- **Installed Qwen CLI:** `generate` routes verified Qwen snapshots through the
  engine; direct drivers stay behind `EDGELLM_TESTS`; receipt binds lock,
  backend, KV dtype counts, counters, token digests and terminal
  (`T-M2-06.qwen25`/`qwen3` registered, NOT_RUN locally).
- **Gate tooling:** `ci/check-m206.py`, `tools/gates/m2.py`, synthetic mutation
  tests `T-M2-06.evidence`, and the Linux ARM64 CI step for the eight portable
  M2.06 cases.

## Local verification (native macOS ARM64, `macos-arm64-debug`, MLX on)

```sh
cmake --preset macos-arm64-debug \
  -DEDGELLM_MLX=ON -DEDGELLM_BUNDLE_MLX=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -E '^T-M1-(09|10)[.]'
```

Result: **100/100 passed**, with four live-checkpoint cases skipped as
`NOT_RUN` because the locked snapshot environment is absent:

- `T-M2-06.mlx_load` — skipped (no `QWEN25_MODEL_ROOT` / `QWEN3_MODEL_ROOT`).
- `T-M2-06.mlx_dense` — skipped (same).
- `T-M2-06.qwen25`, `T-M2-06.qwen3` — skipped (same).
- `T-M1-09.*` and `T-M1-10.*` are excluded from this local run for the same
  environment reason; they remain required in the native Mac qualification.

Portable MLX-off verification (separate local tree `build/m206-portable-check`):
the eight portable M2.06 cases (`api`, `cycles`, `evidence`, `installed`,
`probe`, `shutdown`, `stream`, `tiny_cli`) pass, and `T-M2-06.probe` reports
only `mock`/`cpu_ref` with no `mlx` builtin.

## Unavailable evidence recorded as NOT_RUN

| Row | State | Reason |
|---|---|---|
| Native Linux ARM64 presets (debug, release, ASan/UBSan, TSan) | NOT_RUN | No native Linux ARM64 host is available in this environment; relocated consumer, closure, dependency scan and sanitizer runs were not captured. |
| `T-M2-06.mlx_load` / `mlx_dense` | NOT_RUN | Locked read-only Qwen2.5-1.5B-Instruct / Qwen3-4B snapshots (`QWEN25_MODEL_ROOT`, `QWEN3_MODEL_ROOT`) absent. |
| `T-M2-06.qwen25` / `qwen3` | NOT_RUN | Same missing checkpoints and oracle case directories (`QWEN25_CASES`, `QWEN3_CASES`). |
| Real Mac device cycle counts | NOT_RUN | Recorded separately from the 100 mock lifetimes; no real checkpoint run available. |
| Raw logs/traces/inventories | NOT_RUN | No candidate capture was frozen; this package records the honest rollup only. |

`gate-inputs.json` references the candidate input locks and M2.01–M2.05
predecessor receipts; `gate.json` is the deterministic output of
`python3 tools/gates/m2.py --inputs artifacts/M2/M2.06/gate-inputs.json --out
artifacts/M2/gate.json`. A missing required row leaves the M2.06 and two-model
claims open; no row is reported `PASS` without executed evidence.

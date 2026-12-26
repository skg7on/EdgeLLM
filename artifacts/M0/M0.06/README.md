# M0.06 evidence: contract lock and M0 gate

> **Raw evidence pruned.** Raw test logs (`abi-c11.log`, `abi-cpp.log`,
> `mock-events.log`, `catalog.log`, `fixtures.log`, `gate-contract.log`) were
> pruned from this directory; summary evidence is retained and the raw snapshot
> remains in git history at `2a729fc2311ed57fd26c3bb1c61ab4b4d69a2b8d`.

**Package status:** verified on the nominated Apple M5 and in Linux ARM64 CI
**Decision:** draft contracts locked; M0 rollup PASS for `dense-stable`
**Implementation revision:** `857f9eaa0003077288a1c2a86b4889397455de9c`
**ADRs:** [0004](../../../docs/adr/0004-execution-ownership.md),
[0005](../../../docs/adr/0005-memory-and-capabilities.md),
[0006](../../../docs/adr/0006-benchmark.md)
**Catalog:** [configs/gates/v0.1.json](../../../configs/gates/v0.1.json)
**Gate:** [`artifacts/M0/gate.json`](../gate.json) (rollup PASS)
**Validator:** `python3 -I tools/gates/validate.py catalog --catalog configs/gates/v0.1.json`

## Target and locks

Apple M5, 10 CPU cores, 10 GPU cores, 32 GiB unified memory, macOS 27.2.1
(26B131, Darwin 27.2.0), MacOSX 27.2 SDK, deployment target 26.0, Apple clang
21.0.0, CMake 4.2.3, Ninja 1.13.2, Command Line Tools only, AC power. MLX
0.30.5 at `adcbb91a9e238e0ede1b41bf032dbbfe15788728`. The dependency-lock,
catalog and package-gate digests are in [environment.json](environment.json)
and [gate-inputs.json](gate-inputs.json).

## Result

| Contract | Check | Status | Evidence |
| --- | --- | --- | --- |
| C11 descriptors | sizes, offsets, headers, handle encoding | `PASS` | `abi-c11.log` (pruned) |
| C++ `Result<T>` | value, void, move-only, status mapping | `PASS` | `abi-cpp.log` (pruned) |
| Mock events | pending → OK / error, terminal repetition, reset | `PASS` | `mock-events.log` (pruned) |
| Catalog | 48 packages, unique acceptance, acyclic prerequisites | `PASS` | [catalog-summary.json](catalog-summary.json) |
| Route C fixture | dense M0 rows qualify; paged rows are absent | `PASS` | [validator-report.txt](validator-report.txt) |
| Gate contract | duplicate IDs, missing receipts, wrong target, route C behavior | `PASS` | [validator-report.txt](validator-report.txt) |
| M0 rollup | six package gates → `artifacts/M0/gate.json` | `PASS` | [gate.json](../gate.json) |

## Linux ARM64 verification

The canonical evidence is the PR-triggered Linux ARM64 CI run
https://github.com/skg7on/EdgeLLM/actions/runs/47504034792 (databaseId
`47504034792`, `pull_request`, head
`e673d005917a46bc8379f7316a742a555498d860`), which passed the
"Verify portable M0.06 contracts" step on the virtualized `ubuntu-24.04-arm`
runner. The earlier pre-PR `workflow_dispatch` run
https://github.com/skg7on/EdgeLLM/actions/runs/47503536162 (5/5 `T-M0-06`
tests at head `8903466badbff2ba8f01f28e2974e2708e1a5d5e`) qualified the CI
commit. Both runs, the command and results are in
[linux-arm64-ci.md](linux-arm64-ci.md).

## Catalog and profiles

The catalog maps all 48 work packages. `dense-stable` is `PASS`; `paged-stable`,
`paged-experimental`, `spec-experimental` and `vendor-ready` remain `NOT_RUN` at
M0. Route B makes M4.01–M4.02 eligible; it does not enable hardware paging.

## Handoff

- Build and installed smoke → M1.
- Operator/completion matrix and route B bridge → M1/M2.
- Model/tokenizer/fixture locks → M1.
- Benchmark workload and SLO locks → M3/M5/M7.
- Paging decision → M4.
- Draft ABI, `Result<T>`, ledger and capability rules → M2/M6.

## Reproduce

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-06'

python3 -I tools/gates/validate.py catalog \
  --catalog configs/gates/v0.1.json
python3 -I tools/gates/validate.py evaluate \
  --catalog configs/gates/v0.1.json \
  --candidate fixtures/gates/route-c-dense/candidate.json \
  --profile dense-stable --milestone M0
python3 -I tools/gates/validate.py rollup \
  --catalog configs/gates/v0.1.json \
  --revision "$(git rev-parse HEAD)" \
  --out artifacts/M0/gate.json
```

## Limits

- The Linux ARM64 run is a virtualized `ubuntu-24.04-arm` runner, not physical
  hardware. Its row records the run URL and conclusion.
- `xctrace` remains `NOT_RUN` (Command Line Tools only); Metal capture is the
  attribution source from M0.02/M0.05.
- M0.06 does not implement a scheduler, model execution, KV state or a frozen
  public ABI. It locks the draft names and layouts that M2 implements and M6
  freezes.

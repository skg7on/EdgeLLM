# M1.01 — Recipe and tensor inventory validation

> **Raw evidence pruned.** Raw test logs (`ctest.log`, `full-preset.log`,
> `mlx-off.log`) were pruned from this directory; summary evidence is retained
> and the raw snapshot remains in git history at
> `d043003470eb63f83be08b297c21d12f0f4be989`.

Status: PASS on apple-m5 and Linux ARM64 (PR-triggered CI run).

Per-run revisions: macOS logs at `3e2a8d8`; MLX-off run at `882d722`; Linux
ARM64 CI at `4f822dc`. The gate revision is the verified PR head `4f822dc`.

| Evidence | Meaning |
|---|---|
| `environment.json` | revision, target, compiler, commands |
| `layouts.json` | validated projection and packed shapes |
| `digests.json` | C++ vs M0.03 config/inventory digests and mutation results |
| `rejection_matrix.json` | every rejection case with typed status and field/tensor context |
| `linux-arm64-ci.md` | Linux ARM64 PR workflow run and result |
| `gate.json` | package roll-up |

No weight shard was opened and no model array was allocated in this package.

# M1.01 — Recipe and tensor inventory validation

Status: PASS on apple-m5; Linux ARM64 NOT_RUN (push/PR deferred pending user authorization).

| Evidence | Meaning |
|---|---|
| `ctest.log` | `ctest -R '^T-M1-01'` on `macos-arm64-debug` |
| `full-preset.log` | `ci/test-preset.sh macos-arm64-debug` |
| `mlx-off.log` | MLX-off (`-DEDGELLM_MLX=OFF`) configure/build/`ctest -R '^T-M1-01'` run |
| `environment.json` | revision, target, compiler, commands |
| `layouts.json` | validated projection and packed shapes |
| `digests.json` | C++ vs M0.03 config/inventory digests and mutation results |
| `rejection_matrix.json` | every rejection case with typed status and field/tensor context |
| `linux-arm64-ci.md` | Linux ARM64 workflow run and result |
| `gate.json` | package roll-up |

No weight shard was opened and no model array was allocated in this package.

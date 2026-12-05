# Linux ARM64 M0.06 evidence

**Canonical evidence:** the PR-triggered `pull_request` run
https://github.com/skg7on/EdgeLLM/actions/runs/47504034792 at head
`e673d005917a46bc8379f7316a742a555498d860`.

## Canonical PR-triggered run

- Workflow: Linux ARM64 CI
- Run: https://github.com/skg7on/EdgeLLM/actions/runs/47504034792
- Run databaseId: `47504034792`
- Trigger: `pull_request` (PR #63)
- Head SHA: `e673d005917a46bc8379f7316a742a555498d860`
- Conclusion: `success`
- Runner: `ubuntu-24.04-arm` (virtualized, not physical hardware)
- Presets exercised by the workflow: `linux-arm64-debug`,
  `linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`
- Result: PASS, including the "Verify portable M0.06 contracts" step.

## Pre-PR qualifying run

This `workflow_dispatch` run qualified the CI commit before the PR existed.

- Workflow: Linux ARM64 CI
- Run: https://github.com/skg7on/EdgeLLM/actions/runs/47503536162
- Run databaseId: `47503536162`
- Trigger: `workflow_dispatch`
- Head SHA: `8903466badbff2ba8f01f28e2974e2708e1a5d5e`
- Conclusion: `success`
- Runner: `ubuntu-24.04-arm` (virtualized, not physical hardware)
- Presets exercised by the workflow: `linux-arm64-debug`,
  `linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`
- Result: PASS, 5/5 tests (`T-M0.06.abi_c11`, `T-M0.06.abi_cpp`,
  `T-M0.06.mock_events`, `T-M0.06.catalog`, `T-M0.06.contract`).

## Command and log (both runs)

```sh
ctest --preset linux-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06'
```

The step log is `artifacts/ci/m0.06-portable.log` in each run's uploaded
`linux-arm64-m0.01-evidence` artifact.

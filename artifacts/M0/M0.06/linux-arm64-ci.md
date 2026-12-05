# Linux ARM64 M0.06 evidence

- Workflow: Linux ARM64 CI
- Run: https://github.com/skg7on/EdgeLLM/actions/runs/47503536162
- Run databaseId: `47503536162`
- Trigger: `workflow_dispatch`
- Head SHA: `8903466badbff2ba8f01f28e2974e2708e1a5d5e`
- Conclusion: `success`
- Runner: `ubuntu-24.04-arm` (virtualized, not physical hardware)
- Presets exercised by the workflow: `linux-arm64-debug`,
  `linux-arm64-release`, `linux-arm64-asan`, `linux-arm64-tsan`
- M0.06 command:

  ```sh
  ctest --preset linux-arm64-debug --no-tests=error --output-on-failure \
    -R '^T-M0-06'
  ```

- Result: PASS, 5/5 tests (`T-M0.06.abi_c11`, `T-M0.06.abi_cpp`,
  `T-M0.06.mock_events`, `T-M0.06.catalog`, `T-M0.06.contract`).
- Evidence log: `artifacts/ci/m0.06-portable.log` in the run's uploaded
  `linux-arm64-m0.01-evidence` artifact.

This evidence records a manual `workflow_dispatch` run. The pull-request-triggered
run follows once the PR is opened, and this file will be superseded by that run's
URL when it completes.

# M1.02 — Linux ARM64 CI

Status: PASS on Linux ARM64 (PR-triggered workflow, all four presets
`linux-arm64-{debug,release,asan,tsan}` under the "Linux ARM64 presets" job).

- Run: https://github.com/skg7on/EdgeLLM/actions/runs/47525428180
- Result: pass (1m23s)
- Pull request: https://github.com/skg7on/EdgeLLM/pull/66

This exercises the portable parser (`T-M1-02.safetensors` and `T-M1-02.budget`)
on native ARM64 Linux with `EDGELLM_MLX=OFF`; the MLX cases are Apple-only and
remain `NOT_RUN` on Linux.

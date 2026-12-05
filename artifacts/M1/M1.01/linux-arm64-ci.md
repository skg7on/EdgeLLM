# Linux ARM64 evidence

**Status:** `PASS`

**Run:** https://github.com/skg7on/EdgeLLM/actions/runs/47522127214
**Pull request:** #65
**Commit:** `4f822dcf823a2f3b5b7fa23eb0f2af21af7bda28`
**Workflow:** `.github/workflows/linux-arm64-ci.yml`

The PR-triggered job passed every step:

- configure, build and test for `linux-arm64-debug`, `linux-arm64-release`,
  `linux-arm64-asan` and `linux-arm64-tsan` with `EDGELLM_MLX=OFF`;
- the repeated debug preset with cached inputs;
- the portable M0.03/M0.04, M0.05 and M0.06 contract checks.

The first two runs failed and drove real portability fixes on the branch:

1. `8637996` renamed the SAX handler's member `fail` to `reject` so GCC
   resolves the namespace `fail<T>` template, and enlarged the escape buffer
   to satisfy GCC 13 `-Wformat-truncation`.
2. `4f822dc` scoped `-Wno-array-bounds` to the three nlohmann-consuming test
   targets, where GCC 13 reports a known libstdc++/nlohmann false positive.

The local Mac results remain in `ctest.log` and `full-preset.log`; this file is
the Linux ARM64 row of the gate.

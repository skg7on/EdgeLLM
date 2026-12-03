# T-M0-04 first run

From the issue #8 worktree at base `5fd3aa9` with the fixture and CTest registration staged for implementation:

```sh
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-04'
```

CTest selected and ran `T-M0-04.contract`. The command returned 8. The named `test_four_second_replay` failed with `AssertionError: benchmark contract unavailable: No module named 'tools.bench'`. CTest reported one failed registered test and zero passing tests. This establishes the missing comparator before implementation.

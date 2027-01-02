# Trace replay

Use the [developer guide](../../docs/manual/developer/trace-replay.rst) to
build `edgellm_trace_replay` and walk through a failing example. The tool
runs the engine against a mock backend under virtual time.

| Command | Result |
| --- | --- |
| `qualify --profile PROFILE --out DIR [--nightly-seed SEED]` | Compares two independent runs per seed and writes `DIR/qualification.json`. A preserved failure produces `DIR/failure.json`. |
| `replay --profile PROFILE --input FIXTURE` | Runs a saved case. Exit 1 with `failure_reproduced=1` confirms the expected failure. |
| `minimize --profile PROFILE --input FIXTURE --out FILE` | Writes a smaller replayable case when possible. Exit 0 confirms the saved file reproduces the original failure. |

Pair the [example fixture](examples/illegal-reclaim.json) with the
[lifecycle profile](../../configs/test_profiles/lifecycle.json). Each fixture
is bound to its profile digest. The [JSONL schema](schema.json) describes
observations emitted during a run. Use a fixture as input, including when
replaying the output of `minimize`.

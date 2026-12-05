# M0.05 red evidence

## Portable mapping fault

The fixture test was first driven by a contiguous-index stub. It reads page 2
at position 32 instead of A's page 1 or B's page 7 and fails immediately.

Command (base revision `264c598`, before the fix):

```sh
cmake --build --preset macos-arm64-debug --target edgellm_paged_kv_fixture
./build/macos-arm64-debug/edgellm_paged_kv_fixture
```

Captured output:

```text
FAIL: mapped A position 32 V[0]: expected 1, observed 2
FAIL: mapped A position 32 V[0]
FAIL: mapped B position 32 V[0]: expected 7, observed 2
FAIL: mapped B position 32 V[0]
FAIL: appended K/V round-trips through physical addressing
FAIL: dense oracle old A V[0]: expected 3.816321321, observed 0.746081159408 (tol 1e-08)
FAIL: dense oracle old A V[0]
FAIL: dense oracle new A V[0]: expected 3.973954525, observed 1.0256089877 (tol 1e-08)
FAIL: dense oracle new A V[0]
FAIL: dense oracle B V[0]: expected 3.921428234, observed 1.0256089877 (tol 1e-08)
FAIL: dense oracle B V[0]
FAIL: poisoned masked slot does not affect old A: expected 3.816321321, observed nan (tol 1e-08)
FAIL: poisoned masked slot does not affect old A
FAIL: the poisoned slot would be read if the length admitted it
FAIL: reversed B gathers the explicit page order 5, 2, 1
checks=56 failures=9
```

The first comparison is `expected 1, observed 2`. The dense-oracle rows also
fail because the stub gathers the wrong physical page. The final test asserts
the fault explicitly as `contiguous-control` before checking physical parity.

## Device write-disabled control

The native control was run with `--disable-write` at revision `21dd3f3c9e4cd4432e70716b1b80b853eaddf13f`.
Without the scatter, A's position 32 keeps page 1's sentinel instead of the
appended K/V, the changed-word set is empty, and the new-A attention differs
from the appended dense oracle.

Command:

```sh
./build/macos-arm64-debug/edgellm-paged-kv-probe \
  --route metal-control --case direct --disable-write \
  --kernel-dir build/macos-arm64-debug/paged-kv-kernels \
  --out build/macos-arm64-debug/m0.05/red-control-direct
```

Captured output:

```text
probe_route=metal-control
probe_case=direct
probe_status=FAIL
row id=direct-parity status=PASS detail=A[32].V[0]=1.000000 B[32].V[0]=7.000000 expected 1 and 7
row id=contiguous-control status=PASS detail=contiguous reader at position 32 returns V[0]=2.000000; expected 2 (the fault)
row id=attention-a-old status=PASS detail=observed=[3.81632,3.82413,3.83195,3.83976] expected_lane0=3.816321
row id=attention-b status=PASS detail=observed=[3.92143,3.92924,3.93705,3.94487] expected_lane0=3.921428
row id=attention-reversed-b status=PASS detail=observed=[3.74055,3.74836,3.75617,3.76399] expected_lane0=3.740549
row id=write-isolation status=FAIL detail=write disabled: changed_words=0 expected=8
row id=attention-a-new status=FAIL detail=observed=[3.74055,3.74836,3.75617,3.76399] expected_lane0=3.973955
event {"seq":1,"op":"direct/slot_read","page":1,"position":32,"contiguous":false,"completion":"completed"}
event {"seq":2,"op":"direct/slot_read","page":7,"position":32,"contiguous":false,"completion":"completed"}
event {"seq":3,"op":"direct/slot_read","page":1,"position":32,"contiguous":true,"completion":"completed"}
event {"seq":4,"op":"direct/attention-a-old","valid_len":32,"completion":"completed"}
event {"seq":5,"op":"direct/attention-b","valid_len":33,"completion":"completed"}
event {"seq":6,"op":"direct/attention-reversed-b","valid_len":33,"completion":"completed"}
event {"seq":7,"op":"direct/attention-a-new","valid_len":33,"completion":"completed"}
```

## Route A ownership preflight

A fresh child process tries to write an MLX custom-kernel input. The pinned
generator declares it read-only:

```text
input-constness probe: exited with code 42: [metal::Device] Unable to build metal library from source
mlx/backend/metal/kernels/utils.h:448:12: error: read-only variable is not assignable
      x[v] = 0.0f;
      ~~~~ ^
```

This is an API/ownership failure, not a numerical one: no caller-owned
persistent output exists, so A cannot carry the arena into M4.

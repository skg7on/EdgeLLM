# M0.06 red evidence

The first failure for each new contract is preserved here. None of these
failures is a test-harness defect; each names a missing contract.

## C11 descriptor consumer

Command:

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure \
  -R '^T-M0-06[.]abi_c11$'
```

Observed before implementation (Task 1 report):

```text
tests/conformance/abi_contract_c11.c:23:16: error: static assertion failed due to
requirement '((unsigned int)((((unsigned int)(1U)) << 16) | (unsigned int)(0U)))
== ((unsigned int)65537U)': unexpected ABI version
use of undeclared identifier 'ELLM_STATUS_BACKPRESSURE'
use of undeclared identifier 'ellm_estimate_desc'
```

## C++ Result consumer

Observed before implementation (Task 2 report):

```text
tests/conformance/abi_contract_cpp.cpp:25:10: fatal error: 'edgellm/types.hpp' file not found
```

## Mock event protocol

Observed before implementation (Task 3 report):

```text
fatal error: 'edgellm/backend/mock_events.hpp' file not found
```

## Catalog

Observed before implementation (Task 4 report):

```text
FAIL: cannot read .../configs/gates/v0.1.json: [Errno 2] No such file or directory
```

## Gate contract

Observed before implementation (Task 5 report): `T-M0-06.contract` failed with
`FileNotFoundError` because `tools/gates/validate.py` did not exist.

## Missing mandatory hardware receipt

Observed with the M0.02 row removed:

```text
validate: FAIL: missing required receipt: M0.02 T-M0-02
```

## Duplicate acceptance ID

Observed after mutating a second package to claim `T-M0-01`:

```text
validate: FAIL: duplicate acceptance ID
```

## Route C with hardware paging enabled

Observed after setting `paging.hardware_paging_enabled` to `true`:

```text
validate: FAIL: route C cannot enable hardware paging
```

## Linux row still NOT_RUN

Observed before the Linux ARM64 CI run:

```text
validate: FAIL: M0.06 linux-arm64 is NOT_RUN
```

This is the intended fail-closed behavior. The row becomes `PASS` only after
the GitHub Actions run is recorded.

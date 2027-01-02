# Building EdgeLLM

This page describes the M0.01 bootstrap build. It is the first runnable slice of
the repository: a portable C++20 core, a mock backend, an installed CLI, a C11
ABI conformance check, and a conditional native MLX smoke. Model execution,
scheduling, and the frozen backend ABI remain future work.

## Supported hosts

| Host | Status | Notes |
| --- | --- | --- |
| macOS 26.0 or newer, arm64 | Verified | Apple M5, macOS 27.2.1, Apple Clang 21, MLX 0.30.5 |
| Linux ARM64 | Verified via GitHub Actions | `linux-arm64-*` presets build the portable core with MLX disabled |
| Ubuntu x86_64 (amd64) | [Portable build](#ubuntu-x86_64) | `linux-x86_64-*` presets use the CPU reference and mock backends with MLX disabled |
| Other architectures | Unsupported | CMake accepts ARM64 targets and Linux x86_64 targets |

The M0.01 evidence was produced locally on the macOS row. Linux ARM64 was
executed by GitHub Actions on `ubuntu-24.04-arm`, a virtualized ARM64 VM; see
[`artifacts/M0/M0.01/linux-arm64-ci.md`](../artifacts/M0/M0.01/linux-arm64-ci.md).

## Prerequisites

- CMake 3.25 or newer and Ninja.
- A C11 and C++20 compiler. The verified compiler is Apple Clang 21 from the
  Command Line Tools.
- MLX 0.30.5 for the MLX smoke. The verified installation is Homebrew's
  `mlx` 0.30.5; the Homebrew prefix is detected automatically, or set
  `EDGELLM_MLX_ROOT` to another prefix.
- No Python is required to configure, build, install, or run the runtime. The
  Python interpreter used by offline tooling is never linked into a target.

Configure fails if the installed MLX version, `mlx.metallib` checksum, or
library checksum differs from `cmake/dependencies.lock.json`. That is
intentional: the lock identifies the tested artifact rather than a range.

## Online build

With a fresh machine and network access, install the pinned inputs and pin them
so a later Homebrew upgrade cannot silently change the tested artifact:

```sh
brew install cmake ninja mlx
brew pin mlx
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
```

The lock was produced with MLX 0.30.5. If Homebrew already has a newer MLX,
install 0.30.5 explicitly before configuring or set `EDGELLM_MLX_ROOT` to a
directory containing the 0.30.5 `include/` and `lib/` trees. The lock records
the upstream tag, commit, tarball checksum, and the checksums of the tested
library and metallib.

## Offline and cached builds

The CMake project performs no network fetches. It resolves MLX from
`EDGELLM_MLX_ROOT` or the Homebrew prefix and resolves the compiler and Ninja
from the local toolchain. Once those inputs are cached, a configure from an
empty build tree needs no network:

```sh
rm -rf build/macos-arm64-debug
cmake --preset macos-arm64-debug
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
```

`ci/test-preset.sh <preset>` runs the same configure, build, and test sequence
for any preset. The offline Python environment used by later oracle work is not
part of this loop and is not required.

## MLX-LM tests and benchmarks

Run these commands from the repository root on Apple silicon with macOS 26+
and ARM64 CPython 3.14.8. The root `.venv/` isolates the offline test tools
from system Python. The [dependency lock](../tools/oracle/requirements.lock)
pins MLX and MLX-Metal 0.30.5, MLX-LM 0.30.6 and their dependencies.

For a new checkout, create the environment and download the wheels once.
Skip the download if `.cache/wheelhouse/` already contains the locked wheels.

```sh
python3 -m venv --prompt mlx-lm .venv
.venv/bin/python -m pip download --only-binary=:all: --require-hashes \
  --dest .cache/wheelhouse -r tools/oracle/requirements.lock
```

Install from the local cache. Both directories are ignored by Git.

```sh
.venv/bin/python -m pip install --no-index --find-links .cache/wheelhouse \
  --only-binary=:all: --require-hashes --force-reinstall -r tools/oracle/requirements.lock
.venv/bin/python -m pip check
```

For subsequent sessions, use `.venv/bin/python` directly or activate with
`source .venv/bin/activate`. CMake records the interpreter at configure time.
Set it explicitly for each build tree, including previously configured trees.
Run the tests with Metal access.

```sh
cmake --preset macos-arm64-debug -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build --preset macos-arm64-debug
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure
```

Use `macos-arm64-release` in all three commands for Release. See
[model verification](model-support.md#reproduce-and-verify) for fixture tests
and oracle exports.

### Qwen2.5 reference benchmark

With the [locked Qwen2.5 snapshot](model-support.md#locked-model-definitions)
in the local model store, verify it before running the batch-1 reference.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
revision=8b403126fc14f14cfc99bb4cfa72ecbc129ea677
model_root=".cache/m0.03-models/Qwen2.5-1.5B-Instruct-4bit/$revision"
.venv/bin/python -m tools.convert.lock_model verify \
  --lock fixtures/manifests/qwen2.5-1.5b-instruct.json --model-root "$model_root" &&
.venv/bin/python -I tools/bench/reference_batch1.py \
  --model-root "$model_root" --prompt-tokens 2048 --max-new-tokens 256
```

This produces one warmed sample with the first greedy token and 256 decode
steps. For performance claims, follow [ADR 0006](adr/0006-benchmark.md) and
collect at least ten independent warmed runs per side with matched workloads
and timing boundaries.

## CMake layout

The root `CMakeLists.txt` selects components and enables CTest. It includes
modules from `cmake/` in the root directory scope so source paths stay
relative to the repository and executables stay in the preset build directory.

| To change | Edit under `cmake/` |
| --- | --- |
| Compiler requirements and warnings | `Platform.cmake` |
| Dependency checks and private JSON includes | `Dependencies.cmake` |
| Core, mock, CPU reference decoder and CLI | `PortableTargets.cmake` |
| MLX probes, shared decoder sources and native tools | `MlxTargets.cmake` |
| Installation and MLX bundling | `InstallRules.cmake` and `BundleMlx.cmake` |
| Test executables and CTest registrations | `tests/Portable.cmake`, `tests/Mlx.cmake`, `tests/PagedKV.cmake`, `tests/Installation.cmake` and `tests/Python.cmake` |

The CLI always links the CPU reference decoder. The native benchmark and
generation tools require both `EDGELLM_MLX` and `EDGELLM_TESTS`. Keep Python
discovery inside the test modules.

## Tests and audits

```sh
ctest --preset macos-arm64-debug --no-tests=error --output-on-failure -R '^T-M0-01'
```

The M0.01 package registers:

| Test | What it proves |
| --- | --- |
| `T-M0-01.abi_c11` | `include/edgellm/backend/abi.h` compiles as strict C11 with the expected fixed-width layout |
| `T-M0-01.installed` | The built tree installs into an empty temporary prefix, runs from an unrelated directory with Python and loader overrides cleared, materializes `2 + 3 == 5`, and (when MLX is enabled) loads the bundled `libmlx.dylib`, verifies the installed library and metallib hashes, and runs a negative control proving the smoke fails when the installed metallib is removed |
| `T-M0-01.core_audit` | No core, mock, or CLI translation unit compiles against MLX or Python, and the CLI links neither |
| `T-M0-01.format` | Project C and C++ sources satisfy the checked-in `.clang-format` (registered when `clang-format` is installed) |

The installed test removes its prefix before every run. A stale installation or
a build-tree resource cannot make a broken install pass.

### Deterministic trace replay

With `EDGELLM_TESTS=ON`, build the `edgellm_trace_replay` target to exercise
the engine with a mock backend and virtual time. The tool runs from the build
tree without MLX or model weights. The [trace replay guide](manual/developer/trace-replay.rst)
shows how to run the M2.05 suite, qualify a seed set and reduce a failing
fixture with `replay` and `minimize`.

## MLX disabled

The portable build must work without MLX headers or libraries:

```sh
cmake --preset macos-arm64-debug -B build/m0-macos-core -DEDGELLM_MLX=OFF
cmake --build build/m0-macos-core
ctest --test-dir build/m0-macos-core --no-tests=error --output-on-failure -R '^T-M0-01'
```

This builds `edgellm_core`, `edgellm_mock`, and the installed `edgellm` CLI. The
MLX smoke target and its bundled resources are absent, and the installed test
runs only the portable smoke.

## Installing

```sh
cmake --install build/macos-arm64-debug --prefix /tmp/edgellm-prefix
/tmp/edgellm-prefix/bin/edgellm --self-test
```

When MLX is enabled and `EDGELLM_BUNDLE_MLX` is on (the default), the install
contains self-contained resources:

- `lib/libmlx.dylib`
- `lib/mlx.metallib`
- `bin/edgellm-mlx-smoke`, rewritten to load `@rpath/libmlx.dylib` and re-signed
  ad hoc after the install-name edit

The installation's `bin/edgellm-mlx-smoke` loads the tested Metal resources from
the prefix rather than the build tree or the Homebrew prefix. The installed test
asserts this with `DYLD_PRINT_LIBRARIES`, `otool -L`, `@loader_path` rpath
inspection, installed hashes, and the metallib negative control: removing the
installed `mlx.metallib` must make the smoke fail. Set
`EDGELLM_BUNDLE_MLX=OFF` only when deliberately testing against the host MLX
installation.

## Generate command

`edgellm generate` runs the portable CPU-reference decoder against the checked-in
`fixtures/tiny-gqa` recipe:

```sh
edgellm generate --model fixtures/tiny-gqa --tokens '[1,2,3]' --max-new-tokens 2 --greedy
edgellm generate --model fixtures/tiny-gqa --prompt 'hello' --temperature 1000 --seed 4 --max-new-tokens 1 --text
```

Newline-delimited token IDs or rendered UTF-8 go to stdout; terminal stats and
errors go to stderr. Typed exits: `2` usage, `3` invalid argument, `4` unsupported
recipe, `5` I/O, `6` cancellation (`SIGINT`/`SIGTERM`). Text input is gated on the
verified `tiny-gqa` tokenizer/template lock; plain token input uses the manifest's
BOS/EOS IDs and skips tokenizer I/O. `T-M1-06.installed` relocates the installed
CLI and runs both paths with Python absent and a cleared `PATH`.

The installed CLI cannot yet open a Qwen snapshot. Copying a manifest into
the model directory still leaves the recipe unsupported. The
[planned native CLI checks](implementation/detailed/M1-native-inference.md#native-cli-acceptance)
require an unmodified model directory for both Qwen2.5 and Qwen3-4B.

## Ubuntu x86_64

On Ubuntu 24.04 x86_64, install the build tools and run the portable suite
from the repository root.

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build python3
cmake --preset linux-x86_64-debug
cmake --build --preset linux-x86_64-debug
ctest --preset linux-x86_64-debug
```

The CLI is `build/linux-x86_64-debug/edgellm`. Python enables the offline
tests. The runtime has no Python or MLX dependency.

Use `./ci/test-preset.sh linux-x86_64-release` for an optimized build and test
run. The same script accepts `linux-x86_64-asan` for AddressSanitizer and
UndefinedBehaviorSanitizer, or `linux-x86_64-tsan` for ThreadSanitizer.
Linux presets check the target reported by the toolchain. They do not
select a cross-compiler.

### VS Code on Ubuntu x86_64

Install the build tools above and open the repository root on the Ubuntu
host. Install the recommended [CMake Tools extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode.cmake-tools).

Press `Ctrl+Shift+P`, run **CMake: Select Configure Preset** and choose
**Ubuntu x86_64 RelWithDebInfo (VS Code)** for an optimized build with
debug symbols. Run **CMake: Configure** and **CMake: Build**. The matching
build and test presets are both named `linux-x86_64-relwithdebinfo`.
For unoptimized stepping, select **Ubuntu x86_64 Debug** instead.

## Linux ARM64

The `linux-arm64-debug`, `linux-arm64-release`, `linux-arm64-asan`, and
`linux-arm64-tsan` presets build the portable core with `EDGELLM_MLX=OFF`. The
ASan preset enables AddressSanitizer and UndefinedBehaviorSanitizer; the TSan
preset enables ThreadSanitizer separately. Both sanitizer presets build at
`-O1` with debug info (still `CMAKE_BUILD_TYPE=Debug`): the replay
qualification campaign is dominated by per-row JSON trace serialization, and
unoptimized instrumented code made it roughly 5× slower than `-O1`. These
presets are intended for a native ARM64 Linux host. The `linux-arm64-asan`
test preset sets
`ASAN_OPTIONS=detect_stack_use_after_return=0`: Ubuntu 24.04's GCC 13.3 on
aarch64 enables that check by default and never frees its fake stack frames
([GCC PR 120475](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=120475),
[Ubuntu #2142105](https://bugs.launchpad.net/ubuntu/+source/gcc-14/+bug/2142105)),
which makes the instrumented suite hundreds of times slower. GCC 13.4 and
later contain the fix.

`.github/workflows/linux-arm64-ci.yml` runs them on GitHub's ARM64 Ubuntu runner
(`ubuntu-24.04-arm`). It installs Ninja and clang-format 20.1.8, runs each preset
from an empty build tree with `ci/test-preset.sh <preset> -R '^T-M0-01'`, repeats
the debug preset with cached inputs, and uploads the logs as the
`linux-arm64-m0.01-evidence` artifact for 14 days. The workflow exercises the
portable core, mock backend, CLI, C11 ABI check, core include/linkage audit, and
format check with MLX disabled. The M2.05 replay qualification job runs the four
presets as a `fail-fast: false` matrix (one job per preset, each uploading
`linux-arm64-m205-evidence-<preset>`) so the TSan campaign no longer serializes
behind ASan; a small `m205_seed` job draws the nightly seed once so every preset
replays the same campaign on scheduled runs.

Run [46414214472](https://github.com/skg7on/EdgeLLM/actions/runs/46414214472)
passed all four presets and the cached repeat on 2026-11-30 with GCC 13.3.0,
CMake 3.31.6, and clang-format 20.1.8. The runner is a virtualized ARM64 Azure
VM, not physical hardware; the raw logs live in the 14-day Actions artifact and
are not committed. Details are in
[`artifacts/M0/M0.01/linux-arm64-ci.md`](../artifacts/M0/M0.01/linux-arm64-ci.md).

## Gate catalog and M0 rollup

The offline gate tooling validates the work-package catalog, evaluates a
candidate receipt against a release profile, and rolls the six M0 package gates
into `artifacts/M0/gate.json`:

```sh
python3 -I tools/gates/validate.py catalog \
  --catalog configs/gates/v0.1.json
python3 -I tools/gates/validate.py evaluate \
  --catalog configs/gates/v0.1.json \
  --candidate fixtures/gates/route-c-dense/candidate.json \
  --profile dense-stable --milestone M0
python3 -I tools/gates/validate.py rollup \
  --catalog configs/gates/v0.1.json \
  --revision "$(git rev-parse HEAD)" \
  --out artifacts/M0/gate.json
```

`catalog` and `rollup` print a one-line decision; `evaluate` prints a JSON
decision. Every command exits non-zero on failure. `evaluate` rejects a
candidate whose receipts do not match the declared target. `rollup` rejects any
required row that is `NOT_RUN`, a selected route that is not `PASS`, or a
missing receipt.


## M2.06 installed engine CLI and probe

The installed `edgellm generate` routes both the tiny CPU fixture and the
verified Qwen2.5-1.5B-Instruct / Qwen3-4B snapshots through the portable
engine (`Engine::create`, `load_model`, submit, poll and checked drain). The
Apple CLI links exactly one built-in composition (`edgellm_builtins_apple`
when MLX is enabled); direct drivers remain only for M1 test controls.
`edgellm probe [--backend ID] [--model ROOT] [--kv-dtype fp32|fp16|bf16]`
prints built-in IDs, probed device rows and the negotiated verified-model
limits as JSON. Setting `EDGELLM_EXECUTION_RECEIPT=1` adds one bounded
`execution_receipt:` line on stderr from the running engine without changing
stdout bytes or the ordinary stats line. Qwen snapshot runs require the
unchanged read-only checkpoints supplied by the test environment.

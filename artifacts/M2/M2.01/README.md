# M2.01 — Request table, owner loop and bounded ingress

Issue [#18](https://github.com/skg7on/EdgeLLM/issues/18). Owner A (runtime).

## Status

Implemented and green on macOS ARM64 (`macos-arm64-debug`, AppleClang 21):

- **Task 1** — `include/edgellm/engine.hpp`, `include/edgellm/sampling.hpp`,
  `src/runtime/queue.{hpp,cpp}`. Public value types (`RequestId`, `TokenEvent`,
  `TerminalEvent`, `EndReason`, `Event`, `RequestSpec`, move-only
  `RequestHandle`) and the fixed-capacity token ring with an independent
  terminal cell (first terminal wins; a popped terminal closes the stream).
- **Task 2** — `src/runtime/request_table.{hpp,cpp}`. Owner-only slots,
  the phase transition matrix (admit / dispatch / preempt / replay / progress /
  last-step / error / overflow / fence / cancel / detach / shutdown / deadline),
  single-effect application, generation-guarded slot reuse, and epoch-wrap
  rejection.
- **Task 3** — `src/runtime/engine_internal.hpp`, `src/runtime/engine.cpp`.
  `Limits::from`, the process-wide monotonic `IdSource`, and the bounded
  `Ingress` admission path (count + byte budget, normalized prompt storage,
  atomic rollback on rejection).
- **Task 4** — `src/runtime/event_loop.hpp`, the threaded owner loop and the
  public `Engine` facade (`submit` / `poll` / `cancel` / `shutdown`), with a
  `Clock` and `StepSource` seam for deterministic driving.

## Tests

- `T-M2-01.lifecycle` (`tests/unit/request_lifecycle.cpp`) — mailbox first-wins,
  ring wrap, the exhaustive state/action matrix, stale-key rejection, slot
  reuse in both release orders, generation wrap, epoch exhaustion, limits
  validation, atomic admission, and ID-source exhaustion.
- `T-M2-01.queues` (`tests/integration/engine_queues.cpp`) — submit/token/finish
  through the public API, cancel, deadline expiry, slow-reader overflow, the
  deterministic replay trace (fixed script, two independent runs), a
  concurrent submit/cancel race, and a reader blocked in `poll` during
  shutdown.

Both pass under `-R '^T-M2-01[.]'` together with the predecessor filter
`^T-M0-06[.]|^T-M1-05[.]cursor$|^T-M1-06[.]|^T-M0-01[.]core_audit$`.

## Not yet done

The remaining M2.01 slices are not implemented:

- **Task 5** — preemption/replay of retained history (`Sequence::invalidate_kv`
  and the `Preempted -> Queued` path are present in the transition table but not
  exercised end-to-end), reader-detach accounting totals.
- **Task 6** — the shutdown timeout (unfenced) drain path that returns
  `timeout` and retains leases while a device fence is outstanding.
- **Task 7** — qualification evidence on native Linux ARM64 (`linux-arm64-{debug,
  release,asan,tsan}`), `gate.json`, `transitions.csv`, `watermarks.json` and
  the replay/race artifact files. These require a Linux host and are recorded
  `NOT_RUN` until CI or a native Linux run produces them.

The catalog (`configs/gates/v0.1.json`) is unchanged; M2.01 remains `planned`.

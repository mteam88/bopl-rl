# Visit probe: one genuine Unity archive for `visit_audit/reconcile.py` · 2026-12-12

**Negative control passed, not live evidence.** The [visit reconciler](../visit_audit/README.md) read a genuine Unity archive and rejected both legs solely on capture-clock frames. The scripted keyboard is not a person. No install.

## Observed on December 12, 2026 ET

After an earlier idle-core preflight refusal, a separate private build succeeded. The [plan](plan.json) was pinned outside the run before either player launch: `586716f97ad4a025bfd8bccd0f18650ad5862bc33d2e3993aa1948b80877684c`. [Started](legs.started) at 20:37:35 ET. Both player exits and archives [closed](legs.closed) successfully. [Report](report.json) SHA-256 `844997db36e235604555ad787172c7045368a40ceac7b4684b925a2421055961`. Re-evaluation reproduced both legs, the reconciler and all 14 named wrong-plan refusals. Private nonshipping archive `visit-control01` sums digest `dbade74d1ad36ab21a5062489bb81a5f01b8e92395de156d001ab7c46b6df63a`; disposable build removed after review.

| Leg | Decisions | Active packets | Shadow states | Recorded batch / capture | Live acceptance |
|---|---:|---:|---:|---|---|
| A1 | 110 | 439 | 440 | yes / yes | refused |
| A2 | 986 | 3,942 | 3,943 | yes / yes | refused |

One terminal attempt per seed, none extra or unaccounted. Seat, kit, fixed policy and q32 endpoint checks passed on both. An independent decoder matched every active bot packet to the trace and latch, D0 and repeat four, and reconstructed both frame ledgers. Neither leg exercised nonzero holds. Focus was reported true but cannot override the capture refusal.

**It cannot return `reconciled: true`, and it does not try to.** Production refuses batch-mode capture-clock frames, so the frozen expected verdict is: reconciler exit 1, each leg failing `round 0: frames` and nothing else. Getting `reconciled: true` on genuine data needs a rendered, focused, non-capture launch. That is a material change to the probe (see [Unsupported](#unsupported-identified-not-worked-around)); it was not attempted and no verifier was relaxed.

Synthetic controls only. Records plumbing: **no strength, physical, latency or independent-player claim**, with or without a pass.

## Design

| Step | Command | What happens |
|---|---|---|
| 1 | `probe.py prepare` | Preflight. The [legacy smoke's](../legacy_runtime/README.md) private build (142B EMA weights, two-byte derived D0 sidecar, instrumented shim, q32 shadow) in a new `/tmp/visit-probe-*`. Freezes `plan.json` read-only from the built files' hashes and prints its SHA-256. **Launches nothing.** |
| 2 | you | Pin `plan_sha256` somewhere this tool cannot write (a message, a note in another thread). |
| 3 | `probe.py legs RUN --plan-sha256 HEX` | Preflight. Refuses any other plan, a plan that no longer describes the run's files, or a run already attempted. Then bot seat 1 and bot seat 2, once each, and evaluates. |
| 4 | `probe.py evaluate RUN --plan-sha256 HEX` | Rechecks a trusted run directory. Loads its q32 library. |

Exit 0: the expected verdict was observed exactly. Exit 1: anything else (the reason is on stderr; nothing is retried). Exit 2: preflight refusal, before anything is built, launched or overwritten.

The plan is `visit_audit/1`, purpose `development`, one pair on map 0, stocks 0, one round per leg:

| Leg | Bot seat | Bot seed | Session | Bot kit | Scripted player |
|---|---:|---:|---|---|---|
| A1 | 1 | 142101 | `<visit>-A1` | 16,28,14 | keyboard, kit 4,14,2 |
| A2 | 2 | 142202 | `<visit>-A2` | 16,28,14 | keyboard, kit 4,14,2 |

`<visit>` is `synthetic-controls-<UTC>-<8 hex>`, drawn at freeze. Both sessions go through the production archiver (`--freeze-launch` before the launch, `--verify-launch --frames` after, even after a dead launch) into one shared `RUN/archive`, with `BOPL_AGENT_FRAMES=1`.

### What a pass consists of

1. **Each leg to the legacy smoke's standard**, by its own unmodified `verify`: bridge record, production's seat / kit / fixed-policy verdict, log, every shim packet on the replay wire, the hold latch, q32 replay endpoint (including winner flags for integrity, not scoring). Independently compare the projected round fields in the shared journal to the original bridge result with JSON type equality, including the derived outcome and nested players. A batch refusal must not mask a journal error. Both player exits and archive steps must succeed. Only then is `legs.closed` created exclusively, binding the start marker, plan and two sessions. Rechecking cannot rehabilitate an incomplete launch, even if the player crashed after writing a clean journal. This is a local process receipt, not a signature.
2. **Frames**: one `start` and one `frames` row, marked batch and capture; production's `verify_trace`, recomputed, objects with `batch, capture or focus` and nothing earlier, and the archived status says the same. Interval counts are reported; durations are not.
3. **Reconciler signature, exact**: legs, pairs, attempts, summary and problems must equal the expected report field for field. Both sessions attributed by seed, one attempt each, nothing unaccounted. `reconciled: true` or exit 0 is a failure of this probe.
4. **Plan controls**: 14 wrong plans (seats swapped, other map, either kit, device, rounds, stocks, seed, each of six file hashes) are reconciled against the genuine archive. Each must draw its own named refusal, so the checks that passed in step 3 are shown to be live on real records, not vacuous.

## Reuse, and the four places it did not fit

Nothing existing was edited. `legacy_runtime/smoke.py` and `visit_audit/reconcile.py` are loaded by path; the build, sidecar derivation, isolation, host guard, verifier and reconciler are theirs. `smoke.py` as written cannot run this visit, for four reasons, each handled in `probe.py` and tested:

| `smoke.py` fixes | Here | How |
|---|---|---|
| One sampler seed (1234) for both legs | A seed per leg | `SEED` is rebound for the duration of that leg's checks and restored |
| Session `results` for both legs, private archive per leg | Unique sessions, one shared archive | Own `launch` and `archive`; `verify` is handed byte copies of the one journal row and manifest at the names it reads |
| Frames off: no `--frames`, and its production check requires a manifest without them | Frames on | The manifest must say `frames: true`; that one field is then masked for `check_production`, whose other assertions run unchanged |
| Seat probe quits in the frame that writes the result | Two more Updates, so the terminal interval closes | The seat probe's own `frames=True` build variant, already used by [frame_ledger](../frame_ledger/README.md); the patch text is checked after the build |

Two additions to the player environment against the legacy launch: `BOPL_AGENT_FRAMES=1` and the three thread caps. This run compiled the latch log and frame variant together.

## Unsupported (identified, not worked around)

- **`reconciled: true` on genuine data.** Needs `batch=false`, `capture=false`, `focused=true`. That means a display, a non-batch launch and a seat probe without `Time.captureFramerate = 60`, which removes the capture clock the scripted controls depend on. Not attempted. The frames-verified branch of the reconciler has still only seen made-up live-flagged frames.
- **`smoke.verify` unmodified end to end.** The frames mask above is the one assertion not run as written. It is replaced by the opposite, stricter-for-this-purpose requirement.

## Preflight (fail closed, every reason reported at once)

- Process already pinned by the command line: affinity exactly CPU 5, nice 19, `CUDA_VISIBLE_DEVICES` empty, `OMP` / `OPENBLAS` / `MKL` threads 1, `python -B`, assertions on, no inherited `BOPL_*` or `PROBE_*`. Nothing is adjusted from inside.
- The nine sources the expected verdict was derived from still hash to the reviewed values (checkout `26f1a7a5`). Drift means redo the derivation, not just the table.
- Tools present; no `PAUSE` in the repo, research, probe or audit directories.
- `prepare` and `legs` only: CPU 5 at most 15% busy, >28 GiB free in `/tmp`, >32 GiB on the training artifact volume, >5 GiB RAM, a private user + network namespace can be created. The host guard, artifact floor and full PAUSE set are rechecked before each leg.
- `legs`: the run directory is a private `/tmp/visit-probe-*` owned by you at mode 700; the pin is 64 hex digits and matches; the plan still equals one rebuilt from the staged files; no earlier attempt exists.

Wall caps: 300 s for `prepare`, 560 s for `legs` (240 s per leg), after preflight. `timeout --foreground` retains the player in the alarm group. Run each phase in a fresh user-service cgroup as a backstop, with no other Bopl job running.

## Commands

Repo root. Tests first; they start nothing.

```sh
pin=(taskset -c 5 nice -n 19 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     PYTHONDONTWRITEBYTECODE=1 native/artifacts/rl/venv/bin/python -B)
d=train/research/visit_probe
"${pin[@]}" -m unittest discover -s "$d" -v                 # 23 synthetic tests

# Only after separate release. Use a fresh output directory; no retry after reservation.
out=$(mktemp -d /tmp/visit-control-XXXXXXXX)
run=(systemd-run --user --wait --pipe --working-directory="$PWD" -p AllowedCPUs=5 -p MemoryMax=4G
     -p Restart=no -p KillMode=control-group)
"${run[@]}" -p RuntimeMaxSec=360 "${pin[@]}" "$d/probe.py" prepare > "$out/prepare.json"
# Review and externally record plan_sha256; set RUN and HEX from that same receipt.
"${run[@]}" -p RuntimeMaxSec=620 "${pin[@]}" "$d/probe.py" legs "$RUN" --plan-sha256 "$HEX" > "$out/report.json"
"${pin[@]}" "$d/probe.py" evaluate "$RUN" --plan-sha256 "$HEX"
```

The run directory (about 0.6 GiB) holds instrumented binaries. Never ship it; remove it after review.

## Tested (23 tests, CPU, synthetic)

A stand-in player writes made-up bridge output; the **production archiver**, the legacy smoke's `verify` and `reconcile.py` then run unmodified on it. The pinned weights, sidecar and q32 are replaced by made-up bytes, and the replay decoder by a fake, so no checkpoint, capture, artifact or library is read.

- **Clean pair**: verdict as frozen; 14 plan controls fire; one shared archive with unique session files and nothing raw left; each launch sees the pinned plan, the marker and production's freeze on disk first, a private offline command line, an exact environment with no inherited variable, and its own seed and session. Re-evaluation and the command line agree.
- **21 single faults on the second leg**, each failing for its named reason: nine-tick clock, unforced seat, the legacy seed, another level, shadow desync, search in record or log, a packet not on the wire, an exception after spawning, quit before the frame closed, missing stream, bad decision phase, frames of another seed, live-flagged frames, forged stored frame flag, stamped before the plan, a second round start, a stray session, an edited archived log, raw results left behind, a dead player. First-leg faults too.
- **11 journal-only faults** on leg two: missing decisions or null search, changed clock types, hashes, ticks, coupled shadow count, winners, keyboard type or outcome. Each fails with the offending column.
- **No retry**: a dead launch stays on record and blocks a second attempt; a nonzero exit after closing a round cannot pass re-evaluation; an altered marker or exit receipt fails; a pause, low artifact headroom or a busy host stops between legs; an exhausted wall budget launches nothing.
- **Plan**: accepted by the reconciler, frozen once and read-only; wrong, malformed or re-pinned rewritten plans refused; a staged file changed after the freeze launches nothing.
- **Signature**: 11 single-field departures and every accepted-archive shape rejected. A live-flagged copy of the same layout reconciles and is rejected as not this proof. A plan control whose refusal is suppressed is caught.
- **Preflight**: every pin, the host gate per phase, pause files, source drift, run-directory rules, the aggregated refusal text.
- **Report**: no outcome field, and identical verdicts whoever won.

## Residual limitations

- Plan timing rests on your external pin. The harness's own evidence (marker, visit stamp, round time) is self-reported and unsigned.
- One round per leg, one map, one kit pair, no restart or abort leg, Linux headless Mono only. The reconciler's attempt accounting for restarts is exercised only by its own synthetic tests.
- A pass says the record chain reconciles for scripted input. It says nothing about a person, a device, a display, timing, or how well anything plays.

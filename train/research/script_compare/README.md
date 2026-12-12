# SC01 · historical common-opponent comparison (development only)

**Question.** How does the fixed 142B EMA score as P1 against six responsive scripts on exactly the 65 starts where an archived human faced those scripts? The comparison is indirect, not a head-to-head win probability, a generalist test, an expert benchmark or a promotion gate. No tuning, ranking, pass threshold, selective reporting, or alternate seed/model after results.

## Design fixed before play

1. Use **all** 65 zero-stock games in [the factual recovery](../script_reference/README.md), journal order, no outcome filters. The reference pins the original archive, exclusions, binary hashes, kits, neutral prefix and ordered replay identities. It matched every script packet, natural terminal, winner and reset. Keep the two historical revisions and all six script families in their observed proportions, not balanced samples. Three session labels numbered by first appearance (not assumed chronological); 51 maps. No seat swaps. P1 Bow/Platform/Dash `[4,14,2]` and P2 Dash/Bow/Platform `[2,4,14]` always. This is one matchup and only one human realization per reset.
2. Freeze the canonical manifest hash: each replay SHA, session index, historical shim hash, resolved script, journal script seed, replay world seed, map, mode, stocks, both complete player configs including color/team, initial exported q32 wire hash and four P1 sampling seeds. P1 seeds are the first four bytes, unsigned big endian, of SHA-256 of ASCII `SC01/P1/{lowercase replay SHA}/{draw}` for draw 0,1,2,3. Require 65 distinct world seeds and 260 distinct P1 seeds. Hash the historical P1 labels and ticks separately. Pinning reads archive identities and resets q32 but does not play a policy. Commitments are printed by `pin`; the reviewer's external pin is required to run and analyze.
3. For each draw reset q32 with neutral 240-tick warmup, periodic spawns off, FORM_BODY off and 10,800 active tick limit; require the exact reference start hash at this cap. Use fresh shim instances and the same true pre-tick state for both players. No archived gameplay packets, future states, human timing or terminal information supplied to play. P2 is the resolved script reset with its original seed, **reacting anew**, not a recording or an in-simulator fork bot. The neural buffer defaults to nine on the scripted handle, but script logic sees the current state (effective D0, see reference). Matching on archived trajectories is not proof of identical behavior off them.
4. P1 uses fixed Linux C shim and 142B EMA weight bytes, writer 112, autoregressive aim, native masked softmax (temperature 1), legacy action semantics, no search. Private sidecar only: set both clock fields to zero and declare the P1 kit; verify both ordered kits in actual first actor observation. Verify identity, map assignment, zero delay, repeat four, terminal, finite observation/logits, and held packet consistency. P2 repeats four as well. The shim's P2 neural-clock limit is irrelevant to its script; world cap is common. No client changes. This is Linux q32 with offline placeholder identities, not an attestation of the historical Mac runtime.

## Analysis fixed before play

Record all 260 games in order. Use P1 score 1 for win, ½ for draw, 0 for loss. Both winner flags false = draw; contradictory flags or failed simulation abort. All cap games are timeout draws even if a winner flag coincides with cap. Human game labels come from the verified natural endings, not simulator estimates. Also recode **either arm** at ≥6,960 active ticks to ½ for the late-as-draw sensitivity; this is a duration proxy, not a stalling diagnosis. Report raw W/D/L, late and timeout counts for both arms, their rates, score, late-as-draw and signed bot-minus-human deltas, overall, per session and per script. Average the four P1 samples *within world*, subtract that world's one historical P1 value, then average worlds equally within each group. Differences are fractions, not percentage points. Counts refer to games, not independent trials.

No p-values or confidence claims. Repeated draws address only policy sampling variation. One archived human could learn and knew the opponents; individual recognition, order, gaps, session context, practice, selection, latency and timing are not controlled. Repeated maps, shared sessions and familiar scripted opponents preclude treating even the 65 starts as independent human trials. Script, date, revision and experience may be confounded. Neither these scripts nor the maps are known training holdouts. Different styles can exploit the same opponent without beating each other.

## Execution and closure

From repo root with original local archive, venv and pinned libraries, clean `BOPL_*` environment. No new build. CPU 5 nice 19, one worker at a time, one thread, CUDA hidden, >20 GiB free, PAUSE guards including local `.trial`, model, archive, reference and shared research roots. 45 min outer wall limit; per worker 180 CPU seconds and 300 wall seconds for ≤12 games. Private scratch copy ~15 MiB. The test suite uses invented inputs. Smoke uses two **non-panel world seeds** and distinct synthetic P2 and P1 seeds, four draws each plus one exact replay each; reports only cost, no outcomes.

```bash
set -euo pipefail
d=train/research/script_compare
"$d/run.sh" test
"$d/run.sh" pin
"$d/run.sh" smoke
# Only after independent review. Supply the previously recorded pin, not a fresh substitution.
"$d/run.sh" run --pin "$PIN"
"$d/run.sh" analyze --pin "$PIN"
```

`run` reserves `.trial/` once. No progress scores or partial raw publication. After all games and re-verification of the pin it writes canonical raw rows (replay ID, draw seed, terminal flags, ticks, decisions, winner bits, state/action trace SHA), verifies raw bytes, and writes `closed.json` last. Success prints **only** a closure receipt. `analyze` requires matching hashes, full coverage, order and valid endpoints before loading labels for scoring, and rechecks closure before output. Hashes detect drift, not forgery. No automatic rerun, deletion, resumption or partial analysis after a failure. Keep the receipt and externally record its raw SHA. Trial files and scratch are ignored; never check in replays.

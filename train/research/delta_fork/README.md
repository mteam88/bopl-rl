# One-decision D0 fork (offline only)

For the `learn_audit.sample.collect` decision loop and the matching `gradient_probe` taps. This is **not** a collector, a search policy, or proof that a change helps play. The archived 48802 arrays alone do not contain a native world, style slots and recurrent state. A future study must reproduce the stream from the original seed and pins, not initialize a fork from a row of the NPZ.

## Build & synthetic test

From the repository root, in a clean shell:

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1
d=train/research/delta_fork
tmp=$(mktemp -d)
nice -n 19 "$d/build.sh" "$tmp/private.so"
nice -n 19 "$d/build.sh" "$tmp/fixture.so" --synthetic
nice -n 19 native/artifacts/rl/venv/bin/python -B "$d/test_fork.py" "$tmp/fixture.so" -v
```

The build never replaces the ordinary evaluator, a previous output, or the separate policy tap. The fixture substitutes a deterministic counter for the world ABI. It uses neither a simulator nor game data. Tests run the real C observation, latch, telemetry, style VM and evaluator code against those counters. The expected synthetic step error on stderr exercises recovery. Both tests passed; the production build loaded through `sample` and passed the evaluator's layout checks. The later [slot SC01](../slot_fork/README.md) checked same-action fork parity on 98,304 archived joint decisions including short steps, terminals and a timeout, but no natural latch. No training or scoring.

## Integration

Use a fresh process. After any no-inherited-overrides guard but **before** importing `train.research.learn_audit.sample` or `environment`, set `os.environ['BOPL_RESEARCH_LIBRARY']` to the absolute private.so path. Never pass handles between libraries. Keep the pinned Rust Q32 build, `BOPL_RL_FORM_BODY=1`, `BOPL_RL_NO_RECORD=1`, reward config and single compiled style from `sample`. The binding checks the active evaluator shape and mode, not the provenance of those inputs. Use the original policy tap library separately. Do not run `gradient_probe/collect.py` as-is: it rejects inherited BOPL overrides and writes its own outputs.

```python
from train.research.delta_fork import fork_step

# After the main Stepper consumed current rows and its tap was copied out,
# before the main env.step. alt is a legal joint [aim, buttons, hold] packet.
r = fork_step(env, alt)
next_v = np.zeros(2, dtype=np.float64)
if not r.done:
    np.copyto(branch_player.state, main_player.state)
    next_v[:] = branch_player.step(r.rows)[:, -1]
target = r.rewards + gamma * next_v
```

`branch_player` should be a separate unpatched CPU `Stepper` with batch 2 and value enabled. Its native context is shared if created from the same policy object on the same thread: copy `gp_read` outputs first or use a separate policy instance. `Stepper` caches buffer addresses; **copy into** `.state`, never rebind it. `step` returns the raw value in its last column; `.out` is stale until `game_logits`. Use an independent RNG for alternatives, including conditional aim redecoding when buttons change. No branch consumes main policy randomness. The primitive does not advance, resample or rewind the caller's policy. A one-step bootstrapped target measures sensitivity of this critic and reward, not counterfactual win probability.

`Branch` fields are detached: `rows` float32 `(2, OBS_STRIDE)` including privileged critic features, `mask` uint8 `(2, 277)`, `telemetry` float32 `(2, len(FIELDS))`, `bonus` and `rewards` float64 `(2,)`, `done` and `timeout` booleans, `ticks` elapsed ticks (1–4), `overflow` the increase in observation overflow. Reward exactly follows the sample collector's float32 telemetry sum **then** float64 style tally difference addition. Timeouts are terminal. On any terminal, ignore the mask and rows for bootstrapping: the native evaluator does not refresh the next action mask there.

## Isolation & limits

- One synchronous, whole decision at a time on an open, nonterminal, dense V4, 1v1, no-autoreset, one-life, repeat-4, zero-delay evaluator with no scripted seats, team play, self-death extra penalty or trainer style. Invalid/masked actions, missing native fork/event support and failed steps raise. Never use concurrently with stepping, closing or reconfiguring the same handle.
- `bopl_search_shadow_reset` copies bookkeeping (including previous telemetry, counters, held state, action history, writer rules and masks), deep-copies observation history and calls `bopl_rl_fork`. The extension preserves the dense incremental writer cache with relocated pointers, copies both style histories and cumulative tallies, and shares only immutable program data. Full `research_step` runs on the copy, not the lighter search step. Branch-owned storage is freed before returning. Native `RolloutWorld::fork_from` deliberately skips replay/export buffers and the previous command's event output; it preserves event history and RNG. `research_step` reads the **new** command's events.
- Before analyzing a reproduced stream, require same-action branch vs actual step parity on both seats (rows including privileged bytes, masks, telemetry, style deltas, elapsed ticks, terminal and timeout), and original main-stream parity against the archived actions, masks, raw/tapped outputs, values, rewards and done flags. Include latch, terminal and episode boundary cases. Fail closed on any difference. The synthetic witness tests aliasing, history, alternatives, partial terminal, timeout, rejection and recovery, not Rust fork fidelity. Each branch allocates a fresh world; the slot study reports end-to-end wall time, not isolated branch throughput.

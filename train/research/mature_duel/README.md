# MD01 · Does 142B beat 70B under the same no-delay CPU protocol?

Locked development comparison, December 12, 2026. The estimand is 142B's points against 70B on the equal mixture below. This is not a sweep, promotion gate, test of the effect of training longer, or estimate of human strength. The models share ancestry, maps are familiar, and q32 is not Unity.

## Before scoring

- Fixed 142B EMA (`b6b0a6a1…`) vs 70B EMA (`11b48c0d…`). Pin the actual weight files, sidecars, q32 library, installed strict CPU agent, research library, helper sources, protocol, runtime versions, schedule and evaluator via `check`; no S2 or in-flight training inputs. Copy both weights and sidecars into a temporary directory, changing only the two sidecar delay keys from 9 to 0. Native FP32 v4 writer 112, autoregressive aim, raw T=1 samples, original masks and holds, no search.
- Two players, three slots, mode/stocks 0, no periodic spawns, 240 neutral warmup, 10,800 episode-tick cap. **Both** read the same q32 pre-step wire, `FORM_BODY=0`; check every export including terminal for stamp bits and the wire failure flag. This does not test observation-set truncation. Once per real tick, before one joint step, both shims receive current state. Decisions at 0,4,8,…, no extra transport delay or terminal action. Check [phase](../phase/phase_probe.py)-style counts, unchanged packets between decisions, masks, latch, previous button runs, finite data, observation clock. Use the installed library, not the private perturbation build; no private RNG or latch introspection.
- SHA-256 domain `MD01-q32-20261212-v1`, separate `score` and `smoke` keys, rejection sampling. All 124 maps × two cells × four independent deals × two kit assignments × two seats = **3,968 games**. One fresh world and sampler seed per deal, shared by its four legs, stream `7*sampler+physical seat`. Ordered kits follow actors across seats. `iid`: six independent draws with replacement from 35 concrete IDs (2–38 excluding 12, 15). `reordered`: first triple from the same law conditional on at least two distinct IDs, second uniform over distinct *other* orderings of its multiset. Not a distribution of human kit choices. Canonical schedule SHA-256 `431c8b469a398156ff53988b11646fce3f9a670162a712fc394247f36aa9d5ae`.
- Before each run, repeat all eight off-schedule games (map 0 iid and map 17 reordered, both assignments and seats) with fresh actors/worlds. Require identical outcomes, SHA-256 of all state wires and physical-seat applied packets, and a frozen aggregate hash. Do not include any of these games in scores. First pass including duplicates: 173.41 CPU s / 176.09 wall s; extrapolation ~12 CPU h for MD01 is very rough (only two deals).

## Scoring and interpretation

Win / loss / draw = 1 / 0 / ½ from 142B's perspective. Equal win bits and timeouts are always draws. No dropping or conditioning on survival. Primary: equal-weight mean of 124 map means (32 games/map), two-sided approximate 95% interval `mean ± 1.96 × sample_sd(map means) / √124` clipped to [0,1], against ½. This describes variation over map/deal bundles for two fixed policies, not training seeds or people. An interval touching ½ is inconclusive, not equivalence.

Report both cells (16 games/map), W/L/D, draw kinds, mean ticks, timeout, any observed `sudden_death` flag (including terminal), and episode ticks ≥6,960 separately. Rescore **all** games twice, once treating actual sudden death as a draw and once treating the fixed cutoff as a draw. Do not equate these events. Direction guard: primary interval strictly on one side of ½ and the pooled and both cell point estimates strictly on that side under all three scorings. A failed guard is not a robust ranking. Secondary intervals are descriptive, not separate discovery claims. No optional extension or seed shopping.

## Commands from repository root

```sh
source /tmp/mx01cpu  # py() = taskset -c 9 nice -n15 native/artifacts/rl/venv/bin/python -B "$@"; CUDA hidden, thread pools=1
D=train/research/mature_duel/duel.py
py "$D" check
# Save the reviewed pin externally; never recompute it automatically at launch.
py "$D" smoke --pin "$PIN"
# Only after separate launch decision:
py "$D" run --pin "$PIN"
py "$D" verify --pin "$PIN"
```

Linux, CPU 9 only, nice ≥15, one thread. `smoke`/`run` lock the evaluator inode. Hard CPU/wall limits 300/600 s and 18/36 h respectively. Check >28 GiB free disk, >4 GiB available RAM, local and campaign `PAUSE` files (see `guard`) before each leg and publishing. `PAUSE` aborts, not suspends. Scoring requires a fresh `native/artifacts/rl/mature_duel01/`; an interruption after allocation requires review, not a blind retry. No per-leg scores printed. Recheck input hashes and atomically publish one no-clobber `receipt.json` with schedule and games in matching order. `verify` regenerates plan, schedule, games digest and scores, not the trajectories; it cannot authenticate a maliciously rewritten receipt. No partial reports.

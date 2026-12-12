# Early substitution — offline primitive, not a scored experiment

`probe.setup(existing_log_dir, guard)` in a clean, dedicated CPU worker checks the pinned
q32, evaluator, Linux shim and three checkpoint metadata files; the loader checks weight
hashes. It returns `quartet(responder=12881 or 13137, side=0 or 1, level=…, world=…,
sampler=…, mine=[…], theirs=[…])`. `mine` is the tested role regardless of seat.
The caller owns the freeze, scheduler, CPU/PAUSE/resource guard (called before each
leg and every 32 decisions), logs, completed-group accounting and analysis. There is
no automatic launch or retry. Run with `-B`, assertions, CUDA hidden, one thread and
no inherited `BOPL*` overrides.

- Compare BB, BR, RB and RR against **reactive B**. B = 142B EMA, R = D01 final raw.
  Route first letter at episode ticks 0–599, second from tick 600, i.e. 150 decisions
  at repeat four, after warmup. This is a fixed tick horizon, not slowed game time.
- One D0 q32 world per leg, FORM_BODY on as in D01, no ability spawns. Three independent
  one-seat states; both candidate actors consume the same actual observations, latch
  and mask. Ignore the inactive proposal. No reset, forced packet, future tape or new
  draw at the cut. Physical-seat streams use `7*sampler+seat` as in the Linux shim;
  three SplitMix draws per decision, buttons then conditional aim then hold. Not the
  GPU random stream or K1's half-cell-shifted uniform.
- `boundary` hashes decision-time wire states, actor inputs and masks, clocks, all three
  recurrent states and proposals through decision 150 (zero-based), and routed packets
  and telemetry through 149. BB/BR and RB/RR must agree within each pair. If a round
  ended at or before tick 600, both rows must match completely and **both count**.
- Estimate opening effects `RB−BB` and `RR−BR`, suffix effects `BR−BB` and `RR−RB`,
  and full `RR−BB` on the original matched population. Average within map across
  both seats and responders before map-level uncertainty. Include the interaction;
  do not condition on survival or call a prefix effect evidence of a speed mechanism.
  This measures the consequence of changing who acts early, including inherited states.

`test_probe.py` uses toy actors and a synthetic tape. `synthetic.py` loads only the pinned
models and libraries and compares native default vs transposed actor-only Stepper on
synthetic inputs, not games. Before scoring, independently smoke BB and RR against
actual D0 shim actions on identical q32 states, both seats, including latch decisions;
confirm paired witnesses and timing on held-out smoke fixtures. No live or GPU parity
claim follows from synthetic checks.

## Off-schedule shim smoke · 2026-12-12

Two map-0 Roll/Beam/Platform mirrors, one per responder and tested seat, each run
as a normal quartet and again with BB and RR tick-stepped. The two candidate and
one opposing network stay independent. Each uninterrupted leg is also driven in
parallel by two unforced native CPU shims (private B copy changing only the two
D9 sidecar delay fields to D0). Exact agreement on 5,976 decision rows (actor
inputs, masks, logits, sampled packets) and 23,882 player-tick packets. Two of
four prefix pairs reached the cut. **Zero real latched rows**: latch crossing is
still synthetic only. This is not a trial or parity proof for other kits.

The initial strict cross-cadence wire check **failed** at the RR decision at tick
328 for seat 2: offset 1024, entity 6's published ID, changed from 18 to 20.
The [q32 observer](../../../native/src/rollout/mod.rs#L40794) numbers colliders and
slimes together at first publication, including objects visible only between
decisions when publishing every tick. On a repeat, exactly 2/2,992 decision or
terminal wires differed. `smoke.py` requires a single consistent one-to-one ID
mapping per leg across shared clocks (zero fixed), identical row order and every
other byte, then identical whole traces including recurrent states and telemetry.
Translation happens on a serialized copy **only** for the cross-cadence diagnostic;
it never reaches an actor or the world. Normal quartets still require unmodified
raw prefix hashes. No claim that q32 wires are byte-identical across cadences.

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0
for t in test_probe test_smoke smoke; do
  nice -n19 taskset -c 8 native/artifacts/rl/venv/bin/python -B train/research/early_swap/$t.py || break
done
```

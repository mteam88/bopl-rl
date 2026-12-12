# KX02 — one replacement for an interrupted development screen

The only reason for this amendment is the external compute guard stopping KX01
before closure. **Do not inspect, restart, score, combine or use KX01 partials.**
This is not a second independent positive result. The justification is conditional:
confirm the stop from the resource incident alone, that nobody choosing the design
or deciding whether to play has used outcome information, and that the D01 gate
was independently verified. Otherwise do not release. A complete fresh panel is
worthwhile because the gate alone does not test whether responses transfer beyond
the training attack kits. An interrupted, ordered subset cannot answer that question.
The stop could depend on wall time; fresh random numbers cannot fix outcome-based
selection. This is a simulator development screen, not a human benchmark.

## Frozen design

Inherit [KX01](../kit_transfer/README.md) pin
`130c005317c28cd5795e79733722f51f287fa2af6fba028ea76ed92c768c3a9a` in full except:

* Fresh `kit_transfer02` output only. For block `k=0..3`, base = `497000000 + 1000*k`.
  World seed `base+pair` (`pair=0..123`), permutation seed `base ^ 0x5A5A5A5A`,
  pilot and rival sampling seeds `13*base+1`, `17*base+2`. No reuse of KX01 world
  or policy RNG seeds. Keep the *kit tables* fixed by block and pair, including the
  268 no-overlap random attacks, so this changes randomness, not the kit sample.
  Within each block couple the same worlds, defenders and role RNG across panels.
* Only after reservation, a recognized external GPU job at a block boundary
  may clear within `device_yield/idle.py`'s 120-second budget. Keep the lock,
  wall-clock limits and all disk/memory/PAUSE vetoes. Never wait on initial
  reservation, retry a game, resume a partial, or automatically replace KX02.

The random attack stratum alone determines transfer. Two fixed final responses
(vs unchanged 142B EMA as comparator), both 70B and S2 rivals, both seats,
zero added delay, all 124 maps and four blocks. 17,856 games, 496 worlds,
1,984 random games per pilot. Keep the same Fast evaluator. Require pooled
map-paired lift ≥2 pp and marginal one-sided 95% lower bound >0, both response
and both rival directions positive, lift >0 recoding ≥6,960 ticks as draws,
and one-sided upper bounds on late and timeout increases <5 pp and <1 pp.
Original and replace are descriptive. The inference limitations in KX01 stand:
124 paired map units, conditioned opponents and kits, no training-seed inference,
no automatic promotion. A failure can be inconclusive. Neither TX nor student
outcomes may condition release or interpretation of the primary rule.

## Release and independent verification

From the repo root, with the pinned Python environment and thread limits:

```sh
P=native/artifacts/rl/venv/bin/python D=train/research/kit_replica
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0
CUDA_VISIBLE_DEVICES='' nice -n19 taskset -c 10 "$P" -B "$D/test_replica.py" -v
CUDA_VISIBLE_DEVICES='' nice -n19 taskset -c 10 "$P" -B "$D/run.py" check
```

Record the printed KX02 pin **externally before play**; it covers KX01, schedule,
launcher, this amendment and idle guard. Have an independent reviewer confirm the
blindness and D01 requirements, seed separation, locks, PAUSEs and reserved idle
window. Only then, once, `CUDA_VISIBLE_DEVICES=0 nice -n15 "$P" -B "$D/run.py" run --pin "$PIN"`.
Require the existing D01 closure and provenance pre-lock, under lock and after play.
If interrupted leave the new output untouched. Do not read rows before closure.

After closure only, run `run.py verify --pin "$PIN"` on CPU. Have a separate
reviewer run `python3 -B train/research/kit_replica/audit.py --closed "$PIN"`
using the externally recorded pin, not one from the summary. The standard-library
adapter reconstructs the original and amended designs from `transfer_audit`,
without importing the runner or reading abandoned outputs. Compare summary SHA,
receipt, schedule, denominators and every check; independently review resource
and device errors as hashes do not validate hardware. Do not accept on mismatch.

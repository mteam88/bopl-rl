# DC01 · paired broad control and re-attack

CPU design only; no launch, claim of live parity, or model promotion. See [D0_CONTROL](../proposals/D0_CONTROL.md). Reuse the Mx01-exact runner interface **later**, not a second custom GPU implementation.

- `fixture.PATHS`: absolute `Path` objects, keys `base, g12881, g13137, r12881, r13137, 70b, s2`. Bind identities and training proof separately: this fixture does not inspect weights. `fixture.pilots()` yields `(actor_key, rival_key, base)` for seven unscored 124-pair strict layout checks.
- `fixture.fingerprint()` returns design metadata including counts and schedule/batch hashes. `fixture.batches()` yields `(name, label, actor_key, rival_key, kw)` in deterministic order; use `defense.trial.check_batch` and the exact same preloaded FP32 participants as the pilots. `fixture.reconstruct(folder, allocation)` consumes the same `plan.json` and `receipt.json` schema as `mirror_panel.fixture`; allocation contains `pin` and `models` keyed as above with repo-relative `path`. The caller must externally validate the allocation, pin, model identities, runtime, and parity receipts. One readout only, after all 124 batches.
- `score.score(rows)` is pure Python and requires the full 30,752 validated compact records as returned by `defense.panel.compact(label, row)`.

### Frozen-design inputs, not a trial authorization

Before training, independently verify D01 advancement; freeze the full design fingerprint, training tables, imported code, evaluator, scorer, participant identities or derivations, runtime and receipt checks. A runner must enforce Rust FORM_BODY, no pickups, warmup 240, stocks 0, FP32/TF32 off, recurrence and sampler parity with the same actor layouts off-panel. Do not score incomplete cohorts or retry failed panels.

- 12 blocks at `509000000 + 1000*i`; seven off-panel pilots at `510000000 + 1000*i`. All 2,413 task, permutation and role stream seeds are distinct modulo 2³¹ and disjoint from the enumerated reservations in `_reserved()`. This is not proof of independence or a check against every training RNG draw.
- 1,488 worlds × both seats, repeated across the matched comparisons. The first eight blocks give 19,840 broad games. Keep all overlaps: 43/496 random and 46/496 authored worlds match training defenders as multisets; 32/496 and 18/496 match G learner kits, respectively. No exact ordered G or R training pair recurs. The four target blocks give 10,912 games; exclude all 512 training defender multisets and sample without replacement within each attack kit, not across kits.
- Four primary intervals (G−B and R−G by panel), with map deltas in map-ID order, use `2.498 × SD / √124`. Broad R−B is a supporting point guard, not a fifth interval. Both broad R comparisons require ≥2 pp, positive seed/rival/stratum and late-as-draw splits, and the per-stratum late and timeout caps. Target stress is separate. Re-attack defense gain is a **drop** in attack points; the ≥3 pp R−B check pools R seeds separately against each G. These are fixed-actor simulator diagnostics, not evidence of human strength.

Synthetic CPU checks from the repo root (replace `test_panel.py -v` with `fixture.py` for the design fingerprint):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES='' NVIDIA_TF32_OVERRIDE=0
taskset -c 5 nice -n19 native/artifacts/rl/venv/bin/python -B train/research/dc_panel/test_panel.py -v
```

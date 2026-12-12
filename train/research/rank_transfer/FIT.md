# X01 · paired advantage fit

`fit.py` is NumPy only. It has no simulation, checkpoint, file I/O or RNG dependency. Run synthetic tests from the repo root:

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 15 native/artifacts/rl/venv/bin/python -B train/research/rank_transfer/test_fit.py
```

## Input contract

`model, report = fit.fit(train, valid)`. Each split is a mapping of arrays over **retained, proxy-eligible raw-policy roots**, in a fixed order. `N` may differ between splits. Supply:

- `y[N,512]`: post-FFN vector for this seat, captured before any shadow evaluation overwrites scratch. Not a stacked observation or value head.
- `kit[N,3]`: own current discrete slot IDs in button order, from the actor-visible row. Use 0 for unavailable/unknown; 1–39 are actual writer IDs, not zero-based indices. Do not fill missing IDs from the fixture, shadow or rival. See [slot order and fields](../../bopl_rows_v4.h#L535).
- `menu[N,4,3]`: four distinct legal tuples `(aim, buttons, hold index)`, **raw first**. Never reorder by return. Range and distinctness checked here; legality and raw-sample equality are the caller's responsibility.
- `adv[N,2,4]`: two independent continuation streams per root. Within each stream, use the same random draws for all four candidates; subtract that stream's raw six-decision return from each candidate, with column 0 exactly zero. Never rank or filter roots with these labels.
- `level[N]`: integer map IDs 0–123. Both splits must be nonempty and disjoint by map. Their full predetermined assignments, seed and root uniqueness, reservoir sampling, and counts of games with no triggers must be checked upstream. No other keys are consumed.

## Frozen rule

For each alternative 1–3 use `φ(alternative) − φ(raw)` in this order, zero-based half-open offsets:

|Columns|Features|
|---|---|
|0:4|Button request indicators, masks 1 (jump), 2, 4, 8.|
|4:43|Counts by requested ID 1–39 across the three ability slots. Every pressed slot contributes, even in chords; duplicate IDs add, 0 contributes nothing. No assumption that a request activates.|
|43:45|Aim `(cos θ, sin θ)` with `θ = 2π(a−1)/255` for 1–255; neutral 0 is `(0,0)`, per [decoder](../../bopl_aim.h).|
|45:50|One-hot hold index 0–4 (durations 1, 2, 4, 8, 16 decisions).|
|50:2098|Four 512-element blocks: each button indicator times `y`, in the same bit order.|

No separate readiness, likelihood, priority, value, map, opponent, truth, future, or terminal-window feature. The frozen actor may encode readiness in `y`. Whether the actor inputs themselves are public is a separate visibility audit.

Use all `m=3N` train alternatives with equal weight. Target `t` is the mean of the two paired differences. Center every difference column using the **train** mean `μ`, divide by its train population standard deviation `σ` and drop numerical constants (`σ ≤ 1e−12 max(1,|μ|)`). Fit an unpenalized scalar intercept and standardized weights minimizing `mean((t − b − z·w)²) + 0.01 ‖w‖²`, so `b=mean(t)` and the normal equations use `m × 0.01` on the diagonal. Accumulate in float64, in blocks of up to 256 roots. No hyperparameter or checkpoint selection. Export `w/σ` (zero for dropped columns) and `bias=b−μ·(w/σ)` in original units. No validation normalization or refit.

`fit.predict(model, y, kit, menu)` on one unbatched row returns four float64 scores `[0, bias+Δφ₁·w_export, …]`. Raw is a known zero advantage, **not** a fitted example. `fit.choose(...)` returns the first maximal index; ties with raw retain it. The caller owns the pre-choice trigger, legal mask, raw draws, menu and recurrent state. The JSON model contains only `version`, `w`, `bias`, `p`.

`p` is S's nonraw count divided by the number of retained eligible train roots, each counted once after the reservoir, not per stream, per alternative, or per game. Never adjust it to validation or test. `fit.placebo(model, u, j)` returns `1+j` if `u < p`, else 0. Supply independent, policy-local `u ∼ Uniform[0,1)` and `j ∼ Uniform{0,1,2}` on every eligible call, independent of the menu and raw streams. Do not take a random byte modulo three without removing bias.

## Validation is descriptive

On each reserved root and stream, S earns the paired label at its chosen index. P's **expected** paired gain is `p × mean(adv[1:4])`; there is no Monte Carlo placebo noise in this diagnostic. Report S−R, P−R and S−P averaged over retained roots and streams, each stream separately, each represented map in `valid.levels` order, and equal-weight represented-map means. Counts and realized S overrides accompany both splits. Missing-trigger games have no root labels; they still count in the prospective full-game panel. These correlated local returns are neither match scores nor independent human trials. Do not use them to tune, abort for a weak result, or promote a model.

# Is the D0 continuation mostly readjusting a prediction task?

**Worth a controlled ablation, not a reason to abandon the mirror comparison.** In the archived [zero-delay pilots](../../../docs/ZERO_DELAY.md), the two D0 runs moved the auxiliary output weights in almost the same direction. The shared FFN and critic also show much more alignment at D0 than at D9. The *actor matrix* moved, but not consistently across seeds. This does not tell us which loss shaped the trunk or whether that change helped play.

## What moved

Each run starts from the byte-identical 142B EMA and ends after 12,288,000 learner decisions (16,384,000 physical; 500 updates × 2 minibatches). Within a seed, archived configs agree except for learner delay and its derived evaluation reference. These used league/scripted opponents and the old kit mixture, **not** Mx01's opponent and kit schedule. D9 is an archival comparison only.

| Tensor | D0 movement % | D9 movement % | D0 cosine | D9 cosine |
|---|---:|---:|---:|---:|
| Actor | .179 / .173 | .192 / .171 | −.018 | −.005 |
| Actor: buttons | .213 / .218 | .204 / .212 | .079 | .126 |
| Actor: hold | .091 / .075 | .127 / .180 | −.357 | −.267 |
| MinGRU | .156 / .156 | .150 / .150 | .066 | .003 |
| Shared FFN out | .144 / .145 | .101 / .104 | .501 | .014 |
| Critic out | .873 / .890 | .473 / .498 | .612 | −.093 |
| Belief first layer | .396 / .403 | .171 / .189 | .905 | .295 |
| Belief output | 2.968 / 2.979 | .583 / .637 | .984 | .633 |

Movement = `100 × ‖endpoint − parent‖₂ / ‖parent‖₂`, flattened by [checkpoint layout](../../../eval/layout.py#L184). Cosine compares those **deltas** across seeds at fixed delay, not the weights. [Report](report.json) includes all tensors. Four-entry arrays follow `order`: D0 seeds 12201, 12202, then D9 in the same order. Two-entry cosines are D0/D9 for `between_seeds`, 12201/12202 for `between_delays`. Float32 files, float64 arithmetic. D0 offsets 43–44 explain only 4.75% / 4.73% of squared output-layer displacement. The shift is not confined to the two stale-position targets.

Logged D0 PPO KL averaged .000395 / .000406, clip fraction .00253 / .00271. In both runs 41/51 **logged updates** reported a gradient norm above 1.5; that isn't a minibatch clip rate. These logs don't measure cumulative policy drift. Only 1,536 / 1,024 out of 2,560 hold parameters changed, despite every button weight changing. Do not compare parameter motion as though it were loss magnitude: [AdamW handles actor, belief output and critic output](../../train.py#L332), not the full trunk. Shared changes can move the policy even with a fixed actor matrix. No inference over seeds: [index XOR seed](../../binding.c#L58) permutes the same initial set of setup streams across these adjacent seeds at 128 workers; side streams and trajectories can differ.

## What the implementation actually does

* [Targets](../../bopl_obs_v4.h#L391) are 48 present-state values including the enemy latch, action and current-minus-delayed offsets. D0 changes how predictable those targets are; it does **not** expose every target to the actor.
* [Patched Puffer](../../pufferlib-bopl.patch#L3934) and the installed and private generated overlays pass `2c / (minibatch_rows × 48)` to [MSE backward](../../bopl_v4.cu#L1180). For `c=.25`, that is `0.5 / (12288 × 48)` times each prediction error, not a 25% share of gradients. This gradient lacks the [sequence importance factor](../../pufferlib-bopl.patch#L3081) applied to [the policy term](../../pufferlib-bopl.patch#L3232). [Decoder backward](../../bopl_v4.cu#L2157) adds the auxiliary contribution to shared `g_y`; the [non-detached critic also contributes](../../bopl_v4.cu#L2211). Common clipping plus different optimizer transforms preclude attributing FFN motion to the belief head from these weights alone.
* For `c=0`, with `--v4-belief-aux 1`, the [forward and layout remain](../../bopl_v4.cu#L2137), backward skips the addition and explicitly zeros both belief weight gradients. This is not the same as removing the layers or clearing optimizer state. [Coefficient lookup](../../bopl_v4.cu#L1414) reads `BOPL4_BELIEF_COEF` into a static cache; absent/empty defaults to `.25`. Use a fresh process per arm; set the variable in the **child's explicit environment**, not just the outer shell. [The trainer's shape flag](../../train.py#L340) sets `BOPL4_BELIEF_AUX`, a different variable.

### Default vs received coefficient

[Zero pilot recipe](../zero_delay.sh) and [H01 recipe](../horizon/run.sh) via [renewable.sh](../renewable.sh) enable the head and inherit the environment. Neither pins the coefficient. The archived zero pilot's four configs, metrics and launcher/log checks provide no coefficient receipt. All four record binding `13c9b65074f910e32cde4c1996f3e07427424825f84af08d4e5040edeba8ab2f`, **not** today's installed binding. The belief parameters moved; that does not recover `c`. For H01 this is a recipe-only check: no run, runtime environment, checkpoint or outcomes inspected. **Actual historical coefficients unknown.**

Static inspection on 2026-12-12 (no binding loaded) found the same missing/empty fallback in both current binaries. The generated overlays differ in full-file hashes but agree at the relevant call. To check these exact x86-64 builds from the repo root:

```bash
A=native/artifacts/rl
for f in "$A"/{dependencies/PufferLib-*,exposure01-build/dependency}/pufferlib/_C*.so; do
    sha256sum "$f"
    strings -tx "$f" | grep ' BOPL4_BELIEF_COEF$'
    objdump -dC "$f" | grep -B14 'v4::bopl_v4_belief_coef()::cached'
    objdump -s -j .rodata "$f" | grep -E '^ (145a50|145a60|146d10|146d20) '
done
grep -n '2.0f \* bopl_v4_belief_coef_val' "$A"/{,exposure01-build/native/artifacts/rl/}puffer-overlay/pufferlib.cu
```

* Installed `51a77c95c044a0492f32dc4687623f3c7ce0743708670615654ee28e3e2a8580`: string `0x12865e`, fallback `0x60c0b`, float pair at `0x145a5c`.
* Private `5e0e71bcc35f040781ee84b1a3b1906746f27e0a553c74d43920cfcfb70b70c8`: string `0x12969e`, fallback `0x60d0b`, float pair at `0x146d1c`.

In each `train_impl`, `getenv` null or empty falls through to a doubled numerator `.5` (`0000003f` little-endian) and cached `.25` (`0000803e`). These checks establish compiled defaults, not a running process's environment.

## Falsifier and reproduction

Try fresh optimizer states from the same EMA, D0 throughout, ordinary sampling, independent seed blocks with matched assignment within each, identical full-horizon schedules. Change **only** `c=0` vs explicitly `.25`. Verify child settings and near-zero belief-only displacement in the off arm. Compare predeclared equal-step endpoints (e.g. 24.576M each) on a separate paired whole-game development panel, with both seats, late and timeout guards and both seeds reported. No score-based seed selection. If turning it off doesn't improve paired score reliably, don't spend more on the basis of parameter motion alone. A null short screen doesn't settle the long run. This analysis reports no gameplay, live or human result.

```bash
D=train/research/belief_probe
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 native/artifacts/rl/venv/bin/python -B "$D/probe.py" | diff -u "$D/report.json" -
```

Requires the exact archived files in `report.json`, not a fresh rerun. The script pins the SHA-256 of the sorted compact path→digest manifest and verifies sidecar identities, initial bytes, clocks, config pairing, layout coverage, finite weights and the logging schedule. It reads no games or native binaries. The binary inspection above is separate so a trainer rebuild does not invalidate endpoint reproduction.

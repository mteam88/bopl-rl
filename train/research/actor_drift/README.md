# Does the mature zero-delay policy actually move?

Yes on these histories. After 12.288M learner steps per D0 continuation, swapping **only the shared trunk** into the parent reproduces most of the observed distribution shift. Swapping only the final actor matrix produces much less. That is a statement about forward outputs, **not** proof that updates helped, that auxiliary gradients dominated, or that the bot beats humans.

[Report](report.json) · mean total variation from the 142B EMA on 4,144 decision starts (16,543 active ticks). The swaps use the same observations and masks. TV is half the L1 distance between probability vectors; these are not sampled disagreement rates.

| Seed | Joint TV: full | Trunk only | Head only | Full button TV | Button argmax flips: full / trunk / head |
|---|---:|---:|---:|---:|---:|
| 12201 | 0.12004 | 0.11766 | 0.01012 | 0.02895 | 116 / 110 / 8 |
| 12202 | 0.10320 | 0.10076 | 0.00700 | 0.02176 | 85 / 79 / 11 |

Trunk-only button TV exceeded head-only in every round for both seeds. The hold distribution barely budged: mean mass on anything but tap was 1.75e−19 for the parent, 1.23e−19 and 2.63e−19 for the two endpoints. Small training minibatch KL need not mean small cumulative drift. See the [weight audit](../belief_probe/README.md) and [actual simulator evaluation](../../../docs/ZERO_DELAY.md) for different questions.

## What was held fixed

- All 14 completed rounds of development session `20261211-204153` are **historically inferred D9**, not new D0 games ([clock audit](../mac_runtime/README.md)). Reconstruct with q32 Rust, `BOPL_RL_FORM_BODY=0`, recorded map and world seed, 240 neutral warmup ticks, both seats' recorded inputs. Rust source identity is not equated to the original Mac build: we permit placeholder hashes offline, validate replay metadata/checksums, require all forced packets to match without corrections and check natural end tick and winner. Matching endpoints do not prove identical intermediate observations.
- Use the Linux shim on P2, weight-identical `base0_12201` initialization. The D0 sidecar's `learner_delay_ticks=0` overrides `observation_delay_ticks=9`; assert native delay 0, repeat 4. Force recorded angle/buttons and hold index 0 every four ticks. No candidate chooses the next state. The replay itself does not store a hold index. Prior actions, including tap history, are fixed across networks.
- Blank observation `[4764:4812]` only, retaining geometry. Advance a separate zero-initialized MinGRU per policy per game with [X01](../rank_transfer/proxy.py); discard its value and belief. `trunk_only` pairs endpoint post-FFN `y` with parent actor matrix; `head_only` does the reverse. No training or model writes. These nonlinear swaps do not yield additive shares of an effect.
- Evaluate all legal button combos (96 decisions have a restricted mask) and each combo's own Fourier aim in float64. Forced shim aim logits are combo **zero**, not the recorded combo. Check all 16 aim blocks against native expansion at each opener, all actor rows against native matvec, and parent button/hold logits against the shim every decision (max absolute error <0.001 each).
- Joint means `p(button) p(aim | button)`; hold is reported separately by summing non-tap probabilities directly. KL is parent → candidate in nats; conditional aim KL is averaged under **parent** button probabilities. All means weight decisions equally. Per-round button TV arrays index `[seeds][swaps]` in report order. These histories are correlated and selected; no population uncertainty or significance is inferred.

## Reproduce

From repo root with the archived local artifacts enumerated in `report.json` (including `menu00/x01.so` from [build.sh](../rank_transfer/build.sh)). The script hashes inputs before and after; diff also checks the resulting manifest. Native builds and floating-point results may differ across machines. The two synthetic tests need only Python and NumPy.

```bash
set -o pipefail
d=train/research/actor_drift
py=native/artifacts/rl/venv/bin/python
export CUDA_VISIBLE_DEVICES=''
taskset -c 7 nice -n 15 "$py" -B -m unittest train.research.actor_drift.test_probe
taskset -c 7 nice -n 15 "$py" -B "$d/probe.py" | diff -u "$d/report.json" -
```

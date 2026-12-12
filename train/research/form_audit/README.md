# F01 independent readback · 2026-12-12 ET

**The Drill export changes play. Neither track establishes a net advantage or equivalence.** Measure transfer with the candidate's `FORM_BODY=0` input rather than assuming training-export results carry over. This [screen](../form_screen/README.md) changes only the 142B candidate input; the reactive S2 opponent always sees the stamped input on its own trajectory. Both frozen D9-trained EMAs ran at D0, repeat 4, on the **dedicated q32 Rust** backend. This is not a training ablation, a test of switching both players, or a Unity or human benchmark.

|Track|Score changes off → on|Maps with any change|Changed legs, simultaneous interval|Mean score on − off, simultaneous interval (pp)|
|---|---|---:|---:|---:|
|Generalist|3 L→W, 4 W→L|5/124|7/248 = 2.82% [0, 17.13]|−0.40 [−29.01, +28.21]|
|Drill stress|13 L→W, 18 W→L, 1 W→D|27/60|32/120 = 26.67% [6.10, 47.23]|−4.58 [−45.71, +36.55]|

Two seats averaged per map, no exclusions. Two-sided Hoeffding bounds use **maps**, not legs, with Bonferroni over the four primary means. Coverage ≥95% assumes independent scenario draws conditional on the selected maps and forced slots; it does not cover policy seeds or other kit distributions. The owner splits are descriptive: candidate Drill changed 15/60 scores (−5.00 pp), opponent Drill 17/60 (−4.17 pp). No post-exposure filtering.

- Only 14/124 generalist fixtures drew Drill. In generalist and stress respectively, 25/248 and 100/120 legs stamped; every such leg differed in actor inputs and logits at the first decision at or after the stamp, and eventually in decisions and packets (16 and 70 immediately). All 223 generalist collapses had no stamp and identical endpoints. All 12 no-Drill negative legs used separate paths and matched.
- Sudden-death incidence off → on: 103→105 generalist and 25→26 stress. Entry status changed in 4 and 17 legs, including 1 and 10 with unchanged scores. Mean ticks 4,106.95→4,116.45 and 2,813.23→2,690.01; 16 and 61 unchanged-score legs changed duration. Both generalist timeouts persisted, none in stress. SD is an indicator, not a causal diagnosis of intentional stalling.
- The service journal contains six policy observation truncation warnings (50–51 entities vs a 48-row budget). All were bracketed by progress markers in 1-based rows 41–50 or 111–120, exclusively no-Drill collapsed generalist cases. First warnings are **not** a census of affected ticks. No exclusions or evidence of differential truncation there.

From repository root with private inputs intact (omit `--journal` outside the original host or after journal rotation):

```sh
CUDA_VISIBLE_DEVICES='' nice -n15 python3 -B train/research/form_audit/audit.py --journal
```

Verified freeze manifest, all 17 pins, both source sidecars, every fixture and all reported summaries without importing the scorer. Ledger SHA-256 `8edf1599eebde61a23a8f209a6bce9bc296d0dbaff13acf5974fbe1ea8103717`, 2,578.76 process CPU s. The launcher's `bash -e` publishes the temporary report only after successful Python exit. Source inspection confirms seat/kit reversal, signed scoring direction, temporal assertions and ordered arm inputs; saved rows retain first-event times and final outcomes, **not** full traces, terminal bits, explicit seat IDs, or the temporary sidecars. Those runtime assertions cannot independently be replayed from the ledger.

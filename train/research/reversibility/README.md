# RV00 · Can a recently decisive trajectory find a different winner?

**Yes, often enough to test again on CPU. Not yet a training recommendation.** In fixed-policy P1 self-play, resampling one seat's choices reversed the winner in an estimated 2.31% of contrasts under prioritized starts versus 1.10% under matched random starts. The [preregistered](PROTOCOL.md) difference was +1.21 percentage points (lane bootstrap 95% interval +0.42 to +1.73); individual pools +1.45 and +0.97. Counting only flips ending before sudden death left +0.48 pp. Priority supplied 3.95 of eight auxiliary slots per barrier on average; the rest were uniform negatives. All prespecified gates for **independent CPU replication** passed. No learner ran and this says nothing about human strength.

P1 final EMA (1,000,046,592 learner decisions; trained D9, sampled D0 for both seats), 112 independent lanes × 20 boundaries, 371 source games represented, 182 positives, all positive and 524/2,058 negative roots forked. 2,824 fresh branches, 312,192 branch and 458,752 source joint decisions. All 140 identical-packet audits passed. The encoder logged 2,880 nonfatal truncation counts across measured source suffixes and fresh branches. Only 20/182 positives (19 lanes, 18 maps) and 4/524 sampled negatives had a flip. The interval is approximate with such sparse support. Sampled negatives get fourfold weight, so estimated outcome categories need not sum to exactly one. Observations, masks and hidden state were audited in the CPU evaluator, **not** GPU-packed training or the live shim.

**Exploratory checks, not gates.** Both continuations ended with a winner on 28.34% of priority edges versus 15.39% of matched edges. Conditional flip rates were 8.15% versus 7.15%. Much of the absolute gain comes from getting to observe endings; conditioning on post-action events is descriptive, not a causal correction. Re-matching within additional 256/128/64-decision age bins gave +1.12/+0.88/+0.72 pp; the latter two fall below the original practical threshold. Smaller strata also force selectors to agree more often. Using only the second half of barriers with the original matching gave +1.04 pp. A first-episode wave reaches sudden death soon after warmup.

Next: fresh D0-trained policy, stagger starts, simulate all negatives and compare against a cheaper time/SD-based selector. Change just a short initial action window, then recouple the tapes for the remainder. This tests whether near-term decisions provide leverage, not merely whether stochastic games can end differently over ~8 seconds. Existing PPO priority may already emphasize the same windows.

## Reproduction

[Input hashes](pin.json), [records](roots.jsonl), [result](report.json). Run from the repo root on the same CPU/build. Private binding, offline only. `--freeze` and `--pin` use exclusive writes. To regenerate, use the same repo-relative path in an independent checkout with the same historical artifacts. Omit `roots.jsonl` and `report.json` in the copy only; for exact original pin reuse, leave `pin.json` intact. No generated `.so` is installed. Results are guarded against mismatched pins.

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
D=train/research/reversibility
P=native/artifacts/rl/venv/bin/python
taskset -c 8 nice -n15 "$P" -B -m unittest discover -s "$D" -v
taskset -c 8 nice -n15 "$P" -B "$D/verify.py"  # closed run: verify hashes + independent scalar estimate
"$D/run.sh" --smoke
# In clean output location ONLY:
"$D/run.sh" --freeze  # omit if reusing the original pin.json
"$D/run.sh" --pin 32f62e472702a655cd8f66883c935592eee66904db53aec5ccccf0abc694d9c0  # or the new freeze hash
```

The independent checker pins the original path and manifest. A different compiler or source path can change the hash; do not silently substitute the new pin for the original.

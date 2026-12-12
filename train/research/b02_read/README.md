# B02 independent readback

From the repository root on CPU. Tests are synthetic. **Only after** `native/artifacts/rl/bridge02/summary.json` and the [original CPU verifier](../exact_panel/README.md) succeed, run the last line. The reader never selects another study or looks for abandoned rows.

```sh
cpu() { taskset -c 10 nice -n19 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONNOUSERSITE=1 python3 -B "$@"; }
cpu train/research/b02_read/test_audit.py -v
cpu train/research/b02_read/audit.py --closed e24f2db015aecd74f7f9d5ed77d6e54944bbbb4e7d298921b95c6dbe7b9b9024
```

Independent of runner, evaluator, fixture and scorer imports. Uses [D01 audit](../defense_audit/audit.py) stdlib PCG permutation and canonical JSON helpers. Rebuilds schedule including packed task bytes, role seeds, labels, reciprocal deals and all 64 batch paths. Rechecks actor files, action settings, exact preflight records, pin, input hashes, receipt, outcomes and compact row stream. Uses signed integer outcomes, computes all subgroups, growth, own-leg late sensitivity and 12 simultaneous scenario intervals across 124 map IDs; checks every summary field before emitting pooled estimates. Float comparisons allow absolute rounding error below `1e-14` in the report, **not** in model parity.

This complements rather than replaces upstream training checks and device log inspection. Receipts do not establish exact device execution. The 992 paired worlds are reused across recipes and checkpoints. Two seed blocks with overlapping worker streams and an interrupted legacy trajectory are not independent replication. Neither rule-set equivalence nor human ability is tested.

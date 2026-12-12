# Independent KX01 / TX01 close audit

Standard library only. No scorer, trainer, simulator or CUDA imports. From the repo root:

```sh
cpu() { taskset -c 7 nice -n 19 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 python3 -B "$@"; }
cpu -m unittest train.research.transfer_audit.test_audit -v  # synthetic only
# Only AFTER that protocol has published its complete summary.json.
# Supply the externally recorded pre-play pin, never a pin taken from an outcome file.
cpu -m train.research.transfer_audit.audit KX01 --closed "$KX_PIN"
cpu -m train.research.transfer_audit.audit TX01 --closed "$TX_PIN"
```

First artifact read: the selected protocol’s canonical summary. No cross-panel outcome reads. The audited D01 gate digest binds both response receipts and the parent; the D01 audit supplies checkpoint verification, PCG permutation, rate formatting and comparison helpers. Rebuild exclusions, attacks, physical seat assignments and native task bytes (including K2 writer bits), then check the pin, identities, block receipts, ordered rows and every published score. This verifies intended settings and file consistency, not device memory, numerical parity, live controls or human strength. Use the original source and artifact locations; paths enter the hashes.

Per protocol: 72 × 248 = 17,856 games on 496 worlds. KX01 random has 1,984 games per pilot; disjoint random has 1,072 (268 equally weighted worlds). TX01 novel has 3,968 per pilot. Each pooled effect and primary-minus-original interaction uses **124 matched maps**; `paired_deltas` are in map order 0–123. Positive interaction means higher lift on the changed stratum. Bounds are marginal one-sided 95% t screens, not simultaneous intervals. Splits and interactions are descriptive, not extra selection criteria. An audit success can report `transfer: false`.

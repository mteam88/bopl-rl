# FM01 Python integration test

Run from the repository root with no inherited `BOPL*` variables:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  taskset -c 6 nice -n19 native/artifacts/rl/venv/bin/python -B train/research/mix_model/test_model.py -v
```

Both arms go through `engine.train`, real `train.main()` argument parsing, checkpoint writing, pool routing and credit, then the progress callback, receipt and exposure replay. Check 101 boundaries over 100 updates, including the initial double collection and the final update without another collection. The synthetic schedule varies by bank and sometimes completes two games in a rollout. Nine worker faults must each prevent the witness; a metric with credit lagged to the optimized rollout must also fail offline in each arm.

This reuses the synthetic `challenger_route` harness. The seed assignment, parent (generated at delay nine), config reference (a dry pass), native banner, bindings, host arrays, counters, optimizer bytes and policy change are fixtures. The draw generator is shared with the audit, not an independent RNG oracle. The temporary dummy binding lives under this directory; logs and fabricated checkpoints are temporary. No experiment reads or writes. This tests Python integration only, not the release contract against real inputs, device symbols, packed bank contents, simulator dynamics, PPO or strength.

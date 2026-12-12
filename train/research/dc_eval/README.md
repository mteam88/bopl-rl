# DC01 evaluation adapter

Only the outer `dc_run` study may dispatch the prospective [DC01 design](../dc_panel/README.md). `freeze(training_pin)` returns a JSON spec; the caller must freeze `checksum(spec)` **before the canary**. It hashes historical checkpoints, static fixtures, sources, the seven strict-layout pilots and both panel schedules, not outcomes or future G endpoints. No standalone launch CLI. Prior studies and their guards are unchanged.

`launch(spec, pin, verify_train)` and `verify(spec, pin, verify_train)` both require an independently reconstructed, approved D01 gate and the outer closed-training verifier. `verify_train(training_pin)` must raise on failure or return exactly `{integer_seed: [weights_sha256, metadata_sha256]}` for the two G endpoints. Paths, lineage, seed, loadouts and zero effective delay are checked separately. A stored ring capacity of nine is not an applied delay. Only the same preloaded FP32, strided actors tested in the pilots play scored blocks. Any parity drift is fatal. Simulator diagnostics only; no live or human-strength claim.

Initial checks under the nonblocking research lock are fail-fast. During evaluation, **only between units of work**, a recognized compute-process conflict or free-memory veto may wait under lock for up to 120 seconds within the original 1-hour wall limit (10-minute per-stage alarm). Recheck full preflight including disk, PAUSE and GPU at two-second intervals. After a veto require two consecutive clean polls and a fresh full preflight; reset on another veto. Unknown telemetry and all other errors are fatal. No lowered floor, service exemptions beyond the shared guard, or guarantee of exclusivity during a block.

Output `native/artifacts/rl/dc01/panel/`: immutable `plan.json`, 124 raw batches, `receipt.json`, then `summary.json`. No resume or retry of a reserved panel. `verify` refuses unclosed panels and returns the reconstructed report only on byte agreement. For offline synthetic tests from repo root:

```sh
taskset -c 7 nice -n19 env CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 native/artifacts/rl/venv/bin/python -B train/research/dc_eval/test_run.py -v
```

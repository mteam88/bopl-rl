# FM01 · evidence for each training job

Prospective engineering only. No device evidence or authorization. See [assignment](../mix_panel/README.md) and [geometry](../mix_design/README.md). Never launch from a training command in the manifest: that bypasses the witness and checks below.

- `engine.Job` derives the command, exact config, clocks and physical checkpoint suffix from the assigned arm, seed and duration. `resolve.py` loads the private FP32 binding in a CUDA-hidden subprocess, exercises the real parser and native pool initialization, and stops at the initial config write **before** trainer creation. All fourteen predicted configs and serialized styles agree. Native lineup, kit and weight overrides must be empty before vector creation and after routed reset.
- `engine.train` checks the two loads of the D0 step-zero snapshot against B and the exact pool at every update. Both seats have zero added delay, repeat four. The bank tables use 1 for explicit D0 and 1 for no action flags; writer 0 inherits 112. Save one enriched record at reset and each rollout. The last optimizer update does not collect. Historical totals follow **collection**, not the optimized batch. Self games contribute two learner terminals, no historical credits.
- `audit.receipt` replays all boundaries, checks clocks and map totals, reconstructed integer bank W/L/D and their monotonicity, final pool and sole ledger, loaded style, learning-rate/entropy/priority schedules and hold-derived free fraction. The logged episode delta covers the last optimized rollout, not the entire logging window. Require exact checkpoint sizes and metadata, finite motion and optimizer arrays with two minibatches per update, and the expected native startup banner. Preserve overflow diagnostics even when nonzero; last-forward counters cannot certify zero truncation. There is no device bank readback or packet-level latency measurement.
- [Modelled integration](../mix_model/README.md) uses the actual trainer's Python path but invented native behavior. The synthetic audit includes previously accepted bad schedules, assignments, counters, outcomes and a rehashed endpoint with an extra byte. Also checked the metric, episode and credit arithmetic against 204 records from closed DC01 (same historical geometry as F, not evidence for M). No FM01 results. Require both true excluded device canaries under a separate release, then a complete group or no comparison.

Offline from the repo root, use the RL venv with `-B`, CUDA hidden, `NVIDIA_TF32_OVERRIDE=0`, `PYTHONNOUSERSITE=1`, numerical threads one and no inherited `BOPL*` keys. Run `train/research/mix_run/test_audit.py` and `train/research/mix_model/test_model.py`. Only for `train/research/mix_run/resolve.py` set `PYTHONPATH` to the absolute `native/artifacts/rl/response_debug01/build-fp32/dependency` directory.

## One stage per release

This supervisor is prospective, **not a release**. `study.BR_CLOSURE` and `BR_SUMMARY` bind the externally sealed [BR01 result](../br_oracle/RESULTS.md) after official and independent reconstruction. The positive `review_mix` permits design review, not a launch. `check` refuses missing seals before opening the panel. Record the final source commit and both pins outside the reservation. After pinning, changing these sources (including tests and READMEs) can invalidate the study.

From the repository root use the same clean CPU environment above plus `RAYON_NUM_THREADS=1`. Start with an empty inherited environment (`env -i`, explicitly supply HOME, PATH and required flags), no loader overrides or PYTHONPATH. Only supervised launch modes have `CUDA_VISIBLE_DEVICES=0`; the supervisor supplies the worker's private dependency path. `native/artifacts/rl/venv/bin/python -B train/research/mix_run/run.py MODE` takes the following arguments:

| Mode | Required evidence |
|---|---|
| `check` | CPU only. Reconstruct BR01, configs and task fingerprint. Print training and panel pins and the prospective canary plan digest `canary_allocation` (CA). |
| `canary` | `--pin TRAIN` only. Excluded F and M, 100 updates each. |
| `verify-canary`, `run` | `--pin TRAIN --canary-sha256 C` |
| `verify` | `--pin TRAIN --canary-sha256 C --training-sha256 T` |
| `panel` | `--pin PANEL --canary-sha256 C --training-sha256 T` |
| `verify-panel` | panel arguments plus `--receipt-sha256 R --summary-sha256 S` |

Freeze the [independent training check](../mix_oracle/README.md) separately. Record CA before the canary. Successful `verify-canary` emits the prospective full plan digest `training_allocation` (TA) on stderr without changing endpoint JSON on stdout. Record TA before training. Neither digest authorizes a launch.

Keep the same service CPU mask `0-2,4-8,10-11` across all FM stages, excluding CPU9 and its sibling 3 for the separate QM01 CPU diagnostic, even after it ends. Do not co-run with Unity or any other training or evaluation service. Shared-host contention may affect throughput; report overlap and timings, not a controlled hardware speed claim.

C/T are externally recorded hashes of the two `complete.json` files, R/S of the closed panel receipt and summary. Record hashes after successful process exit; use CPU-only verification and independent review **before** interpreting a result or releasing another stage. No automatic chaining. Pre-reservation vetoes spend nothing. After reservation, any abort invalidates that stage: keep every attempt, no restart, resume, alternate seed or partial result.

- Exclusive research lock and upstream PAUSE/resource rules plus FM01 pause markers. Locked caps 30 min / 8 h / 4 h; individual workers 360 s / 2 h; panel alarms 600 s, 1,800 s for participant checks. Allow only the upstream 120 s contention grace at boundaries. Check verification costs, GPU headroom and disk before release. These caps are not throughput predictions.
- The worker verifies an inherited exclusive Linux flock and the exact allocation, including its BR01 proof and (for full jobs) canary closure. It requires an otherwise fresh directory and empty new log, then exclusively publishes `attempt.json` **before** trainer setup. Receipts bind that marker. Rebuild all receipts before group closure and on verification. No process signature or device-memory proof.
- Panel: verify 21 distinct actor identities, routing, 38 off-panel strict parity pilots, then all 480 batches × 248 games per the [assignment and decision](../mix_panel/README.md). Publish by no-replace link from `.partial`; unfinished attempts fail verification. Recheck participants and score only the complete validated stream. Raw clocks check decision accounting, not actual per-packet delay. Synthetic CPU supervision and panel tests (`test_run.py`, `test_panel.py`) do not establish that all actors fit or pass on device.

## Packing telemetry, not a change of recipe

`packing.bin` retains the existing final-forward counters on each update without another device read. One little-endian 13 × int32 row per update (520,000 bytes for 10,000 updates): four dropped, four retained, sampled slot count, four cut counts (must be zero). In set order, budget per slot `(6,12,18,8)`, individual limits `(6,24,48,32)`. Replay checks capacity and the sparse instantaneous, cumulative, affected-update and rounded mean metrics, and binds the parsed bytes to the file digest. Only the **second** of two 12,288-slot minibatches is observed. For E dropped entity rows in an observed minibatch, prefix packing implies between `ceil(E/48)` and `min(E,7680)` affected sampled slots. Sum these bounds, not unique states. Never double to estimate both minibatches. This is not environmental nearest-48 truncation.

Sparse checks do not authenticate every intermediate value: e.g. redistributing two unlogged drops 48/48 to 95/1 could preserve logged totals but change the peak and bounds. The native counter copy does not check its CUDA return status. Report as descriptive evidence only, not a selection rule or causal effect.

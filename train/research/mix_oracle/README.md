# FM01 · independent closed-training check

Prospective, read-only, CPU-only. **Synthetic tests only; no FM01 data tested.** This is a second implementation of training checks, not a launcher, release gate by itself, panel reader or strength test. It imports NumPy and the Python standard library, not the trainer, study, evaluator or simulator. Freeze this directory independently before use: the study pin does not attest to the reviewer.

## Use only after a clean close

First keep the official verification and independent review requirements in [mix_run](../mix_run/README.md). No resuming, substituting jobs or accepting a partial group. Keep trusted lowercase SHA-256 values **outside** the reservation:

* `TRAIN`: prospective **training** pin, not panel pin. This hashes the canonical `spec` (sorted compact JSON, no nonfinite numbers, trailing newline).
* `CA`, `TA`: exact byte hashes of `plan.json` in `native/artifacts/rl/fm01-canary` and `native/artifacts/rl/fm01`, respectively. Record at allocation before observing outcomes or independently derive from the frozen inputs. These bind the upstream proof too.
* `C`, `T`: exact byte hashes of the corresponding `complete.json` files, recorded only after successful supervisor exit. Never generate the expected seals from the untrusted files being checked.

From the repository root on the research host:

```sh
oracle() {
  local file=$1; shift
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES='' NVIDIA_TF32_OVERRIDE=0 \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
    taskset -c 5 nice -n 19 native/artifacts/rl/venv/bin/python -B "train/research/mix_oracle/$file" "$@"
}
oracle test_training.py -v
# After excluded canary closure and official verify-canary:
oracle training.py canary --pin "$TRAIN" --canary-allocation-sha256 "$CA" --canary-sha256 "$C"
# Separately, after full training closure and official verify:
oracle training.py full --pin "$TRAIN" --canary-allocation-sha256 "$CA" --canary-sha256 "$C" \
  --training-allocation-sha256 "$TA" --training-sha256 "$T"
```

Success emits one JSON object to stdout. `full` rechecks the canaries and the dependency on their exact closure. PAUSE, any nonzero exit or disagreement with the official reconstruction means stop for review. There is no implicit authorization for another stage.

## Independent reconstruction

* Redraw the excluded pair (seed 57135, F then M), six paired full seeds and assignment order. Check job paths, key arguments, normalized commands and configs, attempts, receipt and output hashes, startup logs, 142B step-zero identity, sidecars, finite checkpoint motion and optimizer arrays/step count. Reject reused endpoints. Canary jobs optimize 100 updates on the full schedule; full jobs optimize 10,000 each.
* Sort physical slots by role per buffer to reconstruct learner, live bank and unused indices. F has 192 historical workers, 96 per bank. M has 64 self and 64 historical, 32 per bank. That makes **two thirds of M learner decisions self-play**, not half. Four buffers × 48 learner rows × 128 decisions give 24,576 learner decisions/update in both arms. Physical/padded decisions per full run: F 491,520,000/737,280,000; M 327,680,000/409,600,000. These are not game counts.
* Regenerate per-worker map, seat and kit draws by ordinal, including the discarded reset. Check every recorded boundary against routing and the 128-decision clock, reset-gap feasibility, explicit zero-delay bank codes, no action flags and inherited writer. Check learner D0 and repeat four in config. Independently place each completed ordinal into its first subsequent boundary, separating witnessed deals from intervening draws reconstructed only. Refuse ordinals above 65,536 for memory safety; review rather than truncate.
* Rebuild map totals, role-specific ability counts, matches and terminals. Self-play contributes one match, **two** learner terminals and **no** bank credit. Sparse metrics report only the optimized rollout's episode delta; overlapped collection credits advance to `min(update + 1, final_update)`. Check historical W/L/D counts, monotonicity, final pool and ledger against this clock.
* Parse each 13-int32 packing row independently. Check demand, capacity, cuts and sparse instantaneous/cumulative metrics. Only the second 12,288-slot minibatch per update is observed. For E dropped entity rows, sum per-update bounds `ceil(E/48)` to `min(E,7680)` on affected sampled slots. Do not double, count unique states, infer environmental nearest-48 truncation or use this as a selection metric. Redistributing 48/48 drops to 95/1 between sparse observations can preserve totals but change the peak and bounds.

## Evidence boundary

This checks consistency, not execution authenticity. It checks the BR01 pin constants, upstream proof structure, roster and parent identity, not BR01 results or authorization. It rehashes the spec's regular non-symlink `.py`, `.md`, `.c` and `.toml` sources under `train`, `eval`, `league` and `styles`, requiring core mix and training sources. It reads the training map list and FM01 training files, not original parent weights, native libraries or any panel contents. Other inputs rely on the official verification and external pins. Checks on arguments and metadata cannot prove parser behavior or which bytes actually ran.

No device bank readback, packed-actor proof, per-packet delay measurement, direct world-seed or intervening-reset observation, optimizer recomputation, process signature, timing or independent retry history. Consistently fabricated evidence may pass. No claim about gameplay or humans follows.

The tests use a separate scalar synthetic producer and temporary files, including both 100-update arms with model-sized fake checkpoints and optimizer data. They exercise full assignment construction but not twelve full traces, device behavior or genuine schema compatibility. Faults include role/credit crossover, clocks, routing, packing, source/assignment drift, broken seals and a re-sealed wrong optimizer step.

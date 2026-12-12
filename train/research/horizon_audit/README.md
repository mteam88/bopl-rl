# H01 · independent, post-close audit

From the repository root **only after H01 finishes**, run the saved-generation reconciliation and check all eight training logs for nonfinites, bank-load failures and CUDA errors as specified in `STATUS.md`. Then run:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n15 taskset -c 9 native/artifacts/rl/venv/bin/python -B train/research/horizon_audit/audit.py
```

Read-only; JSON to stdout on success. Requires the atomic `summary.json`, no `PAUSE`, and the exact 48 receipt/game pairs plus preflight. Keep reports **outside** the panel directory. For synthetic tests only, replace `audit.py` with `test_audit.py -v`. Neither imports the evaluator or training code.

**Reconstruction.** Check pinned protocol, manifest and scorer; independently bind the final EMAs, factors, budget, seeds, opponent fingerprints, preflight identities and zero-delay settings. Check every JSONL digest, project all tasks back to their frozen schedule hashes, and check the seat/kit swaps, mirror settings, map balance, outcomes and direct control restrictions. Rebuild W/L/D, cutoff and loss summaries and compare all block/arm summaries, contrasts, confidence limits and advancement gates to the panel (absolute tolerance 1e−12 for continuous summaries; gate values exact). Receipt checks cover scoring counts, score, cutoff and delay, not ancillary behavioral or throughput metrics. This does not rerun inference, verify the tensors behind the preflight receipt, or substitute for `horizon/reconcile.py` and the training log review.

**Primary.** Average seats before contrasts. Each main effect averages the two simple differences; interaction is the direct difference at long discount minus that at standard discount. Use the fixed-cell variance of each paired contrast and simultaneous Bonferroni intervals over the three effects per `horizon/PROTOCOL.md`. `replicate` never means promote. Units are fractions (0.01 = 1 pp); axes follow `seeds`, `opponents`, `tracks` in the output. `simple` and each `simple_by_seed` row order the *other* factor off, then on.

**Secondary only.** `descriptive_only` groups every repeat, opponent, kit track and training block by actual map ID (0–123; 48 paired scenarios/map/arm). `map_ci95` is an uncorrected normal sensitivity interval using the sample SD of the 124 map deltas divided by √124. It asks how much a different mixture of independent, exchangeable maps might matter; these maps are a fixed catalogue, not a random sample, and related layouts could be correlated. `lowest_13_mean` uses the 13 smallest observed effects, not the 13 training-excluded maps (`excluded_delta`). Tail selection is noisy. Reversal flags require opposite signs, not a zero. The frozen gate still tests nonnegativity of both *pooled* simple effects, so a within-seed reversal can coexist with a pass. No secondary diagnostic changes a gate.

All estimates condition on these policies. Two matched training blocks with overlapping environment streams cannot establish training-seed reliability. These are simulated games, not a human benchmark or proof of live equivalence.

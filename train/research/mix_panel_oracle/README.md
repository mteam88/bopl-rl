# FM01 · second implementation of the closed panel check

Prospective and read-only. No dispatch, retry, partial scores, endpoint selection or advancement. Only synthetic cases have been exercised here. This oracle is **not** part of the launch pin: record its source revision separately before interpreting results.

## Usage

From the repo root on Linux, using system Python 3.14 (no venv, third-party packages, official verifier, trainer or simulator imports):

```sh
oracle() {
  env -i HOME="$HOME" PATH=/usr/bin:/bin CUDA_VISIBLE_DEVICES='' NVIDIA_TF32_OVERRIDE=0 \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 6 nice -n 19 python3 -B "$@"
}
ORACLE=train/research/mix_panel_oracle
oracle "$ORACLE/test_verify.py" -v
```

Tests use a temporary synthetic tree, including fake historical seals and tiny fake models. The end-to-end example generates all 119,040 rows. It checks the analytic B-loss/F-draw/M-matched-win/G-win example from `mix_panel/test_panel.py`, plus clock, seal, task, corruption, registration and gate faults. It does **not** run the official scorer; round-tripping its own invented summary alone is not evidence of agreement with real archives.

Only after successful panel exit, external recording of both final digests and completion of the separate training checks, with the study quiescent:

```sh
oracle "$ORACLE/verify.py" --pin "$PANEL" --trainer "$TRAIN" \
  --canary-sha256 "$C" --training-sha256 "$T" --receipt-sha256 "$R" --summary-sha256 "$S"
```

`PANEL` and `TRAIN` are **prospectively recorded** panel and training spec pins, not allocation digests. `C` and `T` are the canary and training `complete.json` digests; `R` and `S` are the panel `receipt.json` and `summary.json` digests. Use the independent release record, never take these six values from the files being checked. Root is fixed to the containing checkout, with artifacts under `native/artifacts/rl`. A success writes the independently reconstructed canonical summary to stdout (its SHA-256 must be `S`), with exit 0. Any failure is nonzero and emits no report. Do not run on an open study.

## Checks and limits

- `assignment.py` regenerates the six-unit assignment, worker state and stream metadata, 38 parity probes, scored role kits and map permutations, actor paths, observation writer bits and packed 36-byte tasks. The stdlib PCG64 implementation follows the constants and word order in `defense_audit`; only the digest of pre-DC historical reservations is transcribed from `br_design/draws.json`. The resulting full fingerprint must equal `1e20e3b572df4f0c171471bee75373dcb9f33bed95f0abc48115bbaa23de6d66`. This does not re-audit all prior RNG streams or guarantee independent training seeds.
- `verify.py` follows the pinned BR01 summary → receipt → allocation to the nine returning actors, and both FM01 closure → allocation and receipt chains to the twelve new actors. It checks every panel model and sidecar hash, unique weights, canary exclusion, all parity receipt shapes, complete batch inventory and raw digests, then re-reads all bound inputs before output. The optional `logs/` directory is not evidence. This does not reconstruct training, BR01 outcomes, binaries, device memory, process history or the environment. Use the separate `mix_oracle` and official checks as well.
- `scoring.py` validates ordered map/seed, physical seat, both kits, actor paths, outcome/draw, repeat-four clock and W/L/D for each batch. It reconstructs the exact scored-stream digest and takes block/rival/seat slices of signed half-points. It uses rational contrasts, six paired training units for the t bounds, M−F before M−B and an absolute-only upper-bound veto. G enters only on blocks 0, 1, 6, 7. Every count, opening tally, conditional gate, descriptive split and digest must reproduce the sealed summary byte-for-byte.
- Hashes bind bytes, not authenticity, chronology, or simultaneous malicious replacement. Assignment proves intended D0, not observed latency; parity receipts are not a device rerun. Raw outcomes are not regenerated from trajectories. Ancillary behavior and death telemetry are not independently audited. The two fixed historical rivals are not held-out people. Even a verified positive gate permits **review only**, not promotion or a human-strength claim.

## Pre-panel differential · December 12, 2026

Separate CPU review compared production `mix_run.panel.reconstruct` with this verifier on three **synthetic** complete panels (357,120 invented games). Canonical summaries agreed byte-for-byte, including an adverse case checked across Python 3.11 and 3.14 where pooled gains did not override R2 and timing failures. All 5,000 randomized decision comparisons agreed across the eight combinations of primary, absolute and margin booleans. The reviewer stubbed Torch and dependency discovery and used fake allocations and models. This checks compatibility of the two calculations, not the device, the real training or panel archives, or the scientific adequacy of the common decision rule.

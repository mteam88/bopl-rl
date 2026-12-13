# CL01 · can the scratch recipe exercise a real change of opponent?

**Yes in the host model. No training or launch authorization.** The [scratch proposal](../proposals/CLEAN_LINEAGE.md) needs both a changed opponent and a reload control, at the same learner and collection clocks. The code here uses the installed private exposure build's parser and configuration, then models a full 1,000-update host run. It reads no historical weights by design. It does not prove which files an actual worker would read or which parameters a device would use.

From repo root on the study host:

```sh
cpu7() {
  env -i HOME="$HOME" PATH=/usr/bin:/bin CUDA_VISIBLE_DEVICES='' NVIDIA_TF32_OVERRIDE=0 \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 7 nice -n19 \
    native/artifacts/rl/venv/bin/python -B "$@"
}
cpu7 train/research/clean_swap/resolve.py
cpu7 train/research/clean_swap/test_swap.py -v
cpu7 train/research/swap_credit/test_credit.py -v
```

`resolve.py` intercepts `create_pufferl` before allocation. CPU recipe SHA-256 `bb7afa3827788ae1ff58ef72b3a261aa4a37200a9fb7ac1011abbd5a3bcd1c10` covers normalized arguments and config, modeled input and allocation environments (only output path templated), build receipt, Python, NumPy and private Python/ini tree fingerprint. The empty NCCL bytes are checked separately. This is **not a launch pin**: CUDA hidden, seeding and device setup stubbed, no freeze of the entire executable/input set. Require no evaluation opponent manifest even under `--no-eval`: the trainer reads that argument before allocation. No initial checkpoint, registry, teacher, resume, external opponent or elastic input. The saved config later comes to name the run's own first checkpoint as evaluation baseline.

## Expected chronology

- Disposable seed 99085, legacy v4, shaped reward, all-1 with replacement (35 abilities), training-111, repeat four, both seats D0. With 128 workers (64 self, 32 per frozen bank), horizon 128, each batch counts 24,576 learner, 32,768 physical and 40,960 padded decisions. Never compare checkpoint and pool filenames as if they shared a clock.
- Both banks load the new learner's step-zero file before one explicit reset and collection 1. At learner update 600, collection 601 is finished. Save `pool/0000000024576000.bin` at that boundary. Save `checkpoints/policy-019660800.bin` with collection 602 **in flight**, before update 601. Require identical master bytes, distinct from step zero. Both banks are pending at 600. With the fixed pool seed and exponent zero, the first draw is the new snapshot, the second the initial file.
- After update 601 and collection 602, each bank must be aligned, load its draw, then clear alignment. With this model the new bank 0 first serves collection 603; bank 1 reloads its original bytes. The last 398 collections give 1,630,208 bank-0 slots. Final checkpoint `policy-032768000.bin` at update/collection 1000. Neither a new master nor alignment implies clean episodes: ongoing matches and recurrent state can span loads. [Native credit checks](../swap_credit/README.md) exclude the first finish per affected worker from pool credit, **not** from learner experience.
- Host delay codes stay `[1,1]` (explicit D0, nonzero fallback nine). The action codes change from `[1,1]` to `[0,1]` because the raw pool snapshot lacks a sidecar; inheritance here means the unconstrained learner. Both writer codes stay zero (inherit 112).

## What was tested

Five tests use the real parser, control loop, checkpoint and pool logic with an invented [binding](../challenger_route/test_route.py), two synthetic changes to learner bytes, synthetic clocks, one terminal per worker per collection and placeholder metrics. Assert the save times separately from the bytes, both initial loads before reset, all 1,000 starts and ledger steps, ten simulated bank reads, and rejection of external inputs, an ignored load and inherited delay. The 64 skipped finishes in this run are specific to the model. The separate C test checks irregular finishes and actual delay decoding with negative controls; it does not simulate games.

Still required: whole-process input accounting, random initialization and optimizer checks, a real dependency and environment freeze, device readback, a behavioral stale-bank control, per-worker deal/credit evidence and independent reconstruction. Nothing here clears anonymous prior human exposure, establishes simulator strength or supplies human evidence.

# Independent QM01 receipt reconstruction

`audit.py` uses only the Python standard library. It imports neither the runner nor its assignment/scoring code. Do not open an in-progress run. After successful service exit, external recording of the **scored receipt** digest `R`, and production verification, run from the repository root:

```sh
env -i HOME="$HOME" PATH=/usr/bin:/bin CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  taskset -c 5 nice -n19 python3 -B train/research/qm_oracle/audit.py \
  native/artifacts/rl/qm01-smoke native/artifacts/rl/qm01 --receipt-sha256 "$R"
```

Do not compute `R` from the object being checked during verification. The CLI fixes the release pin, both invocation IDs and smoke seal from [STATUS](../../../STATUS.md); synthetic tests use a private in-process reference instead. The only input files are `plan.json` and `receipt.json` in each explicit directory. Exit 0 prints one reconstructed JSON report on stdout. A failure prints no score. For synthetic tests only, replace `audit.py` and all subsequent arguments above with `test_audit.py -v` in the same directory.

- Checks both reservations against their published plans, the external seals and canonical JSON bytes. Rebuilds the two schedules from the QM01 domain, rejects cross-deal start collisions, compares every assignment and physical actor, and checks that B/B controls differ only in seat assignment. All 12 pilot rows and both controls must reproduce exactly in the scored receipt; none count toward the score.
- Requires 744 ordered mirror pairs (1,488 games) with terminal clocks, winner bits, trace hashes, first-warning triples and per-seat decision histories. Reconstructs doubled points in G's direction, the pair histogram, units, seats, tick-600 counts per start, late and overflow sensitivities and the four conjunctive gates. Uses rational unit rates before taking the sample SD. Only the four primary floating-point moments allow rounding differences (absolute tolerance `1e-14`); gate booleans must agree exactly.
- `disclosures` additionally separates equal winner bits from timeouts, counts disagreement between late definitions, and maps observed dropped-count channels to G/B. Decision totals are **implied** by terminal ticks and repeat four. Entity/slime channels saturate at 48/32; maxima are capped drops, not peaks in live object counts. As an additional consistency check, each seat with a nonempty history requires at least one distinct warning line. First warnings have no actor labels and can include slot overflow or another encoding. Trace uniqueness is descriptive, not a gate.

This verifies consistency, not authenticity. The plan hash binds the recorded actor and input identities; this tool does not read model, source, binary or training files, replay trajectories, verify actual D0 execution, or inspect logs, timings, service exit, retries or guard history. The smoke's in-memory second pass is not serialized. An external seal is necessary to detect coherent rewrites, and cannot attest to what happened before sealing. This is a simulator diagnostic against the training opponent, never a promotion rule or human benchmark.

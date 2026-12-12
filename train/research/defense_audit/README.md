# Independent D01 response gate audit

Stage 1 only: Close Brawl, two responder seeds against 142B, and a same-kit 142B control. No separate random/mirror tracks, student eval, or invocation of the original scorer. Run from repo root **only after** the original `gate/summary.json` has closed and the trial owner authorizes the audit. The read-only CLI checks the close marker before any other trial read. It emits JSON only after verification. No outcome or progress log reads outside this gate; the additional inputs are the two plans, checkpoint bytes and metadata, response receipts and lineup tables.

```sh
nice -n19 taskset -c 8 /usr/bin/python3 -B -m unittest train.research.defense_audit.test_audit -v
# Post-close, after explicit go:
nice -n19 taskset -c 8 /usr/bin/python3 -B -m train.research.defense_audit.audit --closed 9eb47b28ea869d55d18961ae81c08de4ef3515f27954ad220827469222b1289c
```

Pins are from the [fresh D01 amendment](../response_debug/README.md). Regenerate ordered gate assignments, including PCG64 map permutation, world seeds, restricted defender draws, and seat reversal. Match 48 raw hashes, D0 block receipts, participant files, compact stream SHA and all summary fields (absolute float tolerance 1e−14). This checks D0 as recorded, not runtime behavior or training logs; use alongside the original verifier, not as its replacement.

Effects are fractions, not percentage points. Pool responders within map before marginal one-sided t bounds. [All four gates](../defense/SCORING.md) must pass. Late and timeout rate effects are descriptive at stage 1, as are individual kit and seat splits. No inference about kit permutations, students, or people. Valid rejection exits zero; missing evidence or any disagreement fails closed.

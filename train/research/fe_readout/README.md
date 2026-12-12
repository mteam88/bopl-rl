# FE01 · independent development readout

[Design](../first_effect/PLAN.md) · [audit.py](audit.py). No imports from the generation or scoring code. No game execution, accelerator or model fitting. The test suite uses synthetic data, including a complete dummy schedule, protected rows that cannot be decoded, uneven sharing of first-only paths, prefix failures and a paired-map interval with known endpoints.

From repository root:

```sh
cpu7() { taskset -c 7 nice -n19 env CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 native/artifacts/rl/venv/bin/python -B "$@"; }
cpu7 train/research/fe_readout/test_audit.py -v
```

**Only after successful closure** and reconciliation of the external journal `seal` with the on-disk receipt, set `SEAL` to that journal SHA-256. Pass the original verifier's complete JSON output on stdin (strict comparison including all confidence intervals; absolute float tolerance 1e−13). Omit `--compare-stdin` for a standalone reconstruction. Never write into either study directory.

```sh
cpu7 train/research/fe_readout/audit.py --seal "$SEAL" --compare-stdin < "$VERIFIED_JSON"
```

The audit checks the seal **before** opening ledger or plan, binds the FE01 plan to its pre-run pin, source hashes and bootstrap specification, and verifies the three T01 file identities. It trusts the immutable T01 input schedule, filtering the 80 development maps by schedule position **before** decoding outcome rows. It reconstructs the trajectory join by first selection and second eligibility, verifies replay-control identities, ordering, terminal accounting, forecast permutations and logged choice prefixes, and requires all 1,280 groups, 16 controls, 298 T1 and 381 distinct new paths. No RP or T02 inputs. It checks commitment formats, not the unavailable per-step states, actual unseen forecasts or runtime policy identities. Use the original build verifier as well. File seals detect ordinary drift, not malicious forgery.

Whole-map resampling is shared across arms. The audit first aggregates and resamples the five arms, then applies the contrast vectors. `report` matches the original verifier. Supplemental `transitions_before_after_LDW` counts, over **all** groups, how often each score category changes: for X−Y, rows Y loss/draw/win and columns X loss/draw/win. This distinguishes genuinely stable outcomes from gains and regressions that cancel. Scores and intervals are fractions; multiply by 100 for percentage points.

## What it would tell us

- T1−R measures the value of one *privileged* intervention followed by reactive raw play. T1−U1 tests the extra value of forecast ranking at the same initial opportunity, not whether a learner can detect the opportunity. U1 can select a forecast loser; this does not compare ranking to a random **safe** choice.
- T−T1 and U−U1 include all subsequent course corrections and their trajectory changes. A large T−T1 suggests that optimizing a one-step classifier alone could miss much of the available benefit. It does not isolate the value of a single later decision. Compare the first and repeat components directly, not via two separate significance decisions. A wide interval including zero cannot establish equivalence.
- Compare actual 24-tick losses to terminal score: delaying death can look like a rescue. Rankings that avoid early losses without raising terminal score may point to poor post-rescue continuation or a deficient forecasting horizon; they do not prove either. Any learned alternative needs a separate legal-input, reacting-opponent test including false interventions on ordinary states, not only imitation accuracy at selected privileged roots.
- Reused development maps, hidden state, future random stream, fixed opponents and two tracks: none of the intervals measures training-seed reliability, legal observability, live parity or human strength. No promotion or follow-on fitting is authorized by this readout.

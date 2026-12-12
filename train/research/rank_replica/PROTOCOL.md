# R02 · Does the ranking beat random exploration?

Prospective **offline** replication after R01, not a human test. No live play, training, or teacher promotion authorized by this result. Exact simulator state, both players' rows and the privileged critic are unavailable under a fair live contract. All checkpoints trained at delay 9; **zero artificial delay for both seats throughout evaluation**. Existing weights are related, not unseen; no players or replays selected by outcomes.

## Intervention

Reuse R01's frozen `rank.so`, `rank_next/play.py:play` and `gate.py:Gate.choose` without source edits. Same 142B EMA, four-tick decisions, T=1, v4 writer 112, AR aim, legacy masks, 10,800-tick cap, independent role-specific policy streams `(seed << 32) | (candidate_seat << 6) | (32 + role)` with candidate role 0. R draws raw every decision. D and U draw that same policy sample; at current pre-choice candidate value ≤ −0.10971687138080596 both compute the identical diverse-menu procedure (raw first, legal idle when applicable, shuffled single-slot alternatives, joint Gumbel fill), four distinct tuples, one coupled six-decision continuation each, exact R01 scoring. Only the candidate searches, approximating its rival with its **own** weights. The actual rival acts after commitment.

- D chooses the first highest search return. U draws **before** search, uniformly over indices 0–3 from the low two bits of the first BLAKE2s digest byte of the unsigned 8-byte big-endian decision key `(seed<<32)|(decision<<8)|(seat<<6)`, personalization `R02U-v1`. These are independent of real, proposal, and rollout RNG. U computes and verifies the real returns but discards them for selection. Its one-hot preference vector is only for the runner's argmax contract, never recorded as returns. No reroll if U picks raw. R does not search.
- Match compute **per trigger**, not per realized episode. D−U tests ranking versus uniform choice, not the pure value of information: different override rates, raw retention, state visitation, recurrence and subsequent triggers are part of each policy. U−R measures random exploration with this menu and gate. The point split D−R = (D−U) + (U−R) is descriptive, not a mediation analysis.

## Panel

NumPy PCG64 seed 81452000, exact algorithm and model pins in `panel.py`. Permute all 124 maps, two draws per map, tracks interleaved; world reset seeds 81452000–81452495. Both seats carry the same policy-specific ordered kits across swaps. Three arms, **2,976 games, 992 per arm**, 496 per arm/track. Generalist: 16,418,930,688-step S2 EMA; shuffled passes through the 21 authored human-mix kits for each role conditioned on unequal unordered kits; independently shuffle each selected triple. Stress: shuffled cycles over **all three available W4** specialists (close-brawl 83, magnet-pull 82, missile-curve 83 fixtures), shuffled cycles over each one's four listed ordered kits; candidate draws three independent IDs with replacement from 2–38 excluding 12 and 15. All kits concrete (1 = Random). W4 close and magnet reuse W5's eight listed kits; six rival kit × map assignments overlap R01, no complete stress kit pair × map or seed repeats from R01. New opponents and altered match mix test robustness, not a direct rerun of D−N.

## Integrity and scoring

Check the input lock before launch and after play. Copy the exact private R01 library. Require the R01 preflight on existing trajectories, then off-schedule R/U/D discarded interventions versus W4 missile-curve both seats on seed 81451949 (force first four decisions eligible in smoke only). Check raw samples, values and rival draws match through the first differing action, joint action/telemetry hashes until then; also compare D/U menus, keys and real returns through that choice. Save decision/index pairs, regenerate U draws in scoring, check actions, forward counts, masks, winner flags, zero-override histories, file hashes and complete assignment. Report overflows, never exclude. Random opaque IDs and order within each seat/trio, key sealed procedurally, not true blinding. No viewing records or timing by arm until `done.json` and validation. No selective reruns, exclusions, interim inference or extensions. New outcome-exposed attempt requires new seeds and freeze. One nice-15 CPU, no GPU/cloud, 14,400 process CPU seconds hard stop including discard smoke, plus separate unscored R01 preflight. R01 consumed 4,164 CPU seconds; doubling estimates 2.31 h before changes in state visitation.

Sole primary: **both** D−R and D−U must have positive lower bounds of paired two-sided 95% percentile intervals **and** positive point differences rescoring every game reaching 6,960 ticks as a draw. Win = 1, loss = 0, tie or timeout = ½. Average all eight paired differences per map equally, then weight maps equally. Resample 124 whole map clusters with replacement, 10,000 common draws, PCG64 81452999. Conjunction only, not two chances to pass. No inference across training seeds. Failure to pass means not established, not equivalence. Separately flag stall caution unless D's late-rate increase has upper paired 95% bound ≤ 5 pp and timeout increase point ≤ 1 pp against each control. This is a deployment caution, not a score veto. Report full W/L/D, timeouts, late rate, duration, interventions, button requests, activations, deaths and credited kills, plus D−R, D−U and U−R on each track and combined. Track effects, U−R, and non-score intervals descriptive. Never condition on triggering.

## Commands from repository root

```sh
py=native/artifacts/rl/venv/bin/python
d=train/research/rank_replica
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
nice -n 15 "$py" -B "$d/test_replica.py"   # synthetic only
nice -n 15 "$py" -B "$d/panel.py"          # inspect and retain this input pin in advance
# Set PIN to that retained literal; never refresh it to rescue a run.
"$d/run.sh" --out native/artifacts/rl/rank02 --pin "$PIN"
nice -n 15 "$py" -B "$d/analysis.py" native/artifacts/rl/rank02 --pin "$PIN"
```

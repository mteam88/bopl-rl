# F01: does the Drill export change a reactive game?

Preregistered development screen, 2026-12-12. **No results here.** The estimand is the change to one frozen policy's game score when its *input* includes the Rust Drill form body rather than omitting it. Not a policy comparison, training ablation, Unity parity test, estimate of human strength, or test of whether the simulated velocities are correct.

## Fixed design (before any scored rollout)

- q32 Rust, native CPU FP32 agent shim, no search, 240 neutral warmup ticks, 10,800 episode cap, 2 players, 3 slots, stocks/mode 0, periodic ability spawns off. Use the 142B EMA as candidate and S2 16,418,930,688 EMA as opponent. Both historically trained at D9; temporary weight copies with just two sidecar delay keys changed to D0. Both use writer 112, action repeat 4. No re-training, delay, knob search or replacement opponent. Input pins in `pins.json`.
- `F01-20261212-v1` SHA-256 domain-separated draws; see `schedule()` for the exact deterministic generator. Within each scenario play both candidate seats, ordered kits follow the policies. Reuse world and sampler seeds across both seats and treatments; shim stream is `7*sampler + seat`. One cluster per map **within** each track. Worlds and kits are distinct draws between tracks. Don't pool tracks, or treat the two seats as independent.
- **Generalist:** all 124 maps once, 248 paired legs. Six independent slots, uniform with replacement from the 35 concrete bot IDs (2–38 except 12 and 15). No Random tile. Not the training mix, actual human picks, or necessarily unseen situations.
- **Drill stress:** first 60 maps of a separate hash permutation, 120 paired legs. Assign exactly one Drill (26), evenly across 2 owners × 3 slots, 10 maps each; all remaining slots uniform with replacement from the other 34 IDs. Report owner strata descriptively, not as separate discoveries. Do not require the actor to deploy Drill for inclusion.
- **Negative control:** separate hash permutation, first 6 maps, 12 paired legs, no Drill in either kit. Run both complete and independently reset agent paths, require no stamps and exact equality of states, observations, masks, logits, actions and outcomes. Never score these in either track. Smoke uses separate seeds, fixed maps and kits; never in the experiment and no scores emitted.

## Identification and failure rules

Each path has actual stamped and unstamped worlds advanced with identical packets at every tick, including a comparison at the terminal state. Only form flags (bits 24/25) and the corresponding row's rotation and angular velocity may differ. No patched packet enters a policy. Opponent **always** reads the stamped world on its own path, including after divergence. Across paths, compare both wire formats up to and including the first differing applied packet; opponent observations, masks, logits, decisions and packets must remain identical to that point. Candidate masks must match until the first different decision including latch choice; first actor-visible observation change must occur at a stamped decision. Require matching logits until that observation change, matching decisions until a logit change, and matching packets until a decision change. Differences can persist in recurrent state. Only compare actions under a common past, not after paths split.

Generalist optimization only: run the two export worlds with a single pair of fresh agents while their input bytes match. A full identical wire history, common seeds and deterministic shim imply identical policies by induction; count these as *zero* effects. On **any** different wire, restart the leg with four fresh agents, verify the prefix digest and first differing tick, and run both responsive paths. Never skip by requested kit, whether a button was pressed, or realized winner. Stress and negatives always use full independent paths. Require actual candidate observation changes for **both** stress owners in aggregate. Abort without a report on pin, integrity, control, coverage or CPU failure; no partial reads, filling or adaptive extension.

## Locked scoring

Win 1, loss 0, every draw including timeout ½. For each track report the mean of each map's two paired differences (on − off) and fraction of legs changing score, plus transitions, first stamp/actor/logit/decision/applied-packet changes, SD flag, timeouts and episode lengths. Report stalls even on unchanged scores. Neither exposure nor divergence is an eligibility criterion. Positive and negative changes can cancel; a score flip establishes path sensitivity here, **not** a systematic advantage. Primary effects are both tracks' net and changed-score means. Simultaneous ≥95% two-sided Hoeffding intervals (Bonferroni over four, bounded map means, independent draws conditional on maps/slots, not assuming same probability across maps). Also show a separate one-sided 95% upper bound per track on probability either seat changes score if zero clusters change (`1−.05^(1/n)` by AM–GM). Bounds concern repeat draws on this design conditional on the frozen policies and selected maps, not model-seed or human variation. If zero changes, call it inconclusive below that bound, not parity. No ranking or checkpoint selection.

## Invocation from repository root

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
run_f01() { nice -n15 taskset -c 11 native/artifacts/rl/venv/bin/python -B train/research/form_screen/screen.py "$@"; }
run_f01 --smoke
# Only for a separately launched scored run, never overwrite a result:
(set -C; run_f01 --full > train/research/form_screen/F01.json)
```

Single CPU, 3,300 s process CPU limit. Only a successful exit with complete JSON counts; interrupted stdout may leave an empty file. No GPU, network, training artifacts or user device writes. File SHA-256s and schedule digest in the completed report.

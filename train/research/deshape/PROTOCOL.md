# J01 · Does one isolated recipe change beat the standard generalist?

Conditional development protocol, December 12, 2026. Written before H01 scoring. No live, paid or automatic launch. The directory name reflects the fallback, **not** a decision to run all three treatments.

## One question, one reservation

Take the closed [H01 independent audit](../horizon_audit/README.md), not the best cell. If any passing factor has an opposite-sign simple effect across the other factor within a training block, or across blocks within a stratum, **stop**. Otherwise use `direct` if it passed, else `long` if it passed, else `outcome`. No picking by effect magnitude or switching treatments after launch. Before spending the local GPU require verified H01, teacher and D01 gate receipts, clean training logs, and a review of throughput, noise, feasibility and competing evidence. We may decline to run this study; changing the experiment requires a new protocol. D01 performance is not a selector.

A is H01 legacy at γ=.995, from scratch. B changes exactly one recipe factor:

- `direct`: one slot at a time, renewed or released every decision instead of precommitting. A joint action-interface intervention, not an attribution to either component.
- `long`: γ=.9995 instead of .995, legacy controls unchanged.
- `outcome`: remove kill/death payments and the early-kill style program together. Retain the original win/loss, mutual loss and −1 timeout conventions and discount. **Not** equivalent to maximizing undiscounted tournament points. [Credit audit](../incentive/README.md) and [raw advantage geometry](../reward_geometry/README.md) motivate this ablation; neither predicts an improvement.

For the first two branches this tests a **simple effect against standard legacy** on a changed panel, not a repeat or refutation of the H01 factorial main effect. A zero simple effect here and a large improvement in the other H01 stratum could have passed the H01 screen. Opponent and curriculum responses can co-adapt. No branch identifies an isolated optimizer mechanism.

## Design

Use [trial.py](trial.py) for exact commands, identities and order. Six blocks `16403,16659,16915,17171,17427,17683`, disjoint worker initial stream sets. Within each block require the same initial weights, different across blocks; three AB and three BA in a fixed shuffle. No assumption that paired games or trajectories stay synchronized. Each fresh h512 v5 learner runs 40,000 updates, 983,040,000 learner decisions (1,310,720,000 physical player decisions). Fixed 111 training maps, 30% authored mixture, same scripted and historical pool machinery. D0 learner and neural rivals; capacity for delayed observations is not effective delay. Four ticks per decision, no ability spawns, Rust training backend with form export on. Final EMA .9999 only. No within-run selection, stopping for performance or dropping seeds. Report elapsed times and learner throughput per arm, as well as sampled row overflows. Equal decisions, **not** equal time.

After all 12 runs, [anchor panel](../anchor_panel/README.md) exactly as frozen: each block pairs A and B on identical draws, historical B2, le1 and opt2 at D0, four scenarios, 124 map pairs each, 35,712 games total. Preflight each candidate × opponent on separate randomness with sampler masks, FP32 logits and recurrence checked; no preflight results enter scoring. Keep every leg. Opponents are historical development anchors trained with delay, not independent target players. No claim of render parity, unseen humans, exploit resistance or a deployment upgrade.

## Decision and uncertainty

Use [paired_score](../paired_score/README.md) in full. Equal opponents, scenarios weighted 2:2:1:1, equal paired training blocks. B−A, draws worth half. Require all nine gates: ≥+2 pp mean, two-sided exact sign-flip p≤.05, paired t95 lower >0, no >3 pp regression in any kit family, external ownership role or opponent, ≤+5 pp late incidence (≥6,960 ticks), ≤+1 pp timeout, nonnegative late-as-draw difference. Show individual seed estimates, W/L/D, timeouts and engagement. A pass earns further testing only. Failure is not equivalence. No pooling with H01, no substitution of exploratory subgroups or earlier checkpoints.

All 64 flips assume joint sign symmetry under the null; **not** a randomization test of the 20 balanced execution orders. The t interval assumes normal independent block differences. Small n, adaptive development and fixed panel limit inference. [power.py](power.py) simulates 250,000 cohorts with imposed Gaussian whole-block SD, not a variance estimate. At SD 1/1.5/2/3/4 pp the three primary gates alone pass with probability .481/.386/.280/.152/.097 for a true +2 pp, and 1.000/.977/.867/.549/.339 for +4 pp. The six guards can only lower those probabilities. Design for large effects, not detection at the practical boundary. H01 has only two blocks and overlapping worker streams.

## Operations

From repo root with `P=native/artifacts/rl/venv/bin/python` and `D=train/research/deshape`, use `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$P" -B "$D/trial.py" check FACTOR` for a CPU pin. Use the externally recorded digest, not a newly computed one, for `run FACTOR --pin PIN` and CPU `verify FACTOR --pin PIN`. Require an isolated local systemd unit, clean environment, `CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0`, single BLAS threads, MemoryMax=16G and RuntimeMaxSec=20h. Keep the shared GPU lock, PAUSE guards, >28 GiB initial disk, >20 GiB throughout and >7,600 MiB GPU memory before each arm/cell. Alarm at two hours per learner, ten minutes without progress or per evaluation block. Stop on errors, nonfinite tracked metrics, bank-load alerts, mismatched exposure, input drift or broken receipts. Clean logs alone cannot prove device bank identity. Preserve partial evidence; no automatic restart, resume or second reservation. Require a clean offline verification and independent review before interpreting results.

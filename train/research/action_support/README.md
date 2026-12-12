# Which recorded controls could the bot have produced?

The 142B policy's duration head has effectively stopped exploring **at the sampled starts**. The committed interface also can't express many recorded release times. These are different problems. Older policies did use sustained inputs, and allowing renewals doesn't make them likely. Neither observation establishes which controls win more games.

[Aggregate results](report.json) · [Probe](probe.py) · [Exact solver](support.c) · 2026-12-12

## Two checks on the same states

1. **Is a trajectory expressible?** Minimize the number of ticks on which any of the low four button bits differs. Hold the recorded controlling body and its Bow slot mask fixed at each four-tick boundary, even after a hypothetical input change. The DP node is a free decision and the previous four bits: the actual mask needs only positive run length, not its value. Each legal button and duration choice advances 1/2/4/8/16 decisions; the last latch may extend beyond the observed round. Verify the recovered path with the [trainer's mask and latch](../../bopl_puffer.h#L1329). Flags 0/1/4/5 = legacy, single committed, renewable chords, direct single. Renewable chords attain the unconstrained per-window mode floor. Independent angle and joint packet mode floors are byte errors, **not** errors in position or aim; see [four-tick simulator forks](../aim_support/README.md).
2. **Would the network choose it?** On recent recorded states only, feed a private delay-zero sidecar and the original 142B weights through the Linux shim, forcing each seat's recorded first packet per window and shortest duration. No DP choices or simulated alternate histories. The legalizer changes 182/4,144 human decisions and 0/4,144 bot decisions. At the boundary containing a completed run's **press onset**, take the five unmasked duration logits. They don't depend on the sampled button or aim. The test slot is legal at 22/22 human and 24/24 bot onsets. The human history is a projection, not human behavior under this controller. This is not how the archived bot played: [the original session matched D9](../clock_residual/README.md).

## What the recordings say

Recent: all 14 local games, P1 human and P2 one policy, 16,543 post-warmup ticks per seat. Historical: 337/371 distinct eligible older games (34 mismatched endpoints excluded), 306,521 ticks per seat. Verify neutral 240-tick warmup, metadata, natural end tick and winner; form export off; dedicated q32 for recent, training build for older. A matching endpoint does not certify every older state. Higher button bits ignored (727 older human ticks, zero elsewhere).

| Seat | Legacy errors | Single committed | Direct | Free floor | Runs >32 ticks | Legacy edges | Renewable edges |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recent human | 471 | 471 | 375 | 375 | 18/22 | 5/22 | 22/22 |
| Recent bot | 0 | 1,718 | 1,718 | 0 | 0/24 | 24/24 | 24/24 |
| Older human | 8,819 | 8,821 | 6,616 | 6,614 | 431/528 | 102/528 | 528/528 |
| Older bots | 0 | 68,548 | 68,548 | 0 | 340/775 | 775/775 | 775/775 |

An edge test isolates one continuous slot-button run spanning an activation in a Bow slot as identified at that decision. Require both press and observed release within ±2 ticks, ignoring all other inputs. Exclude censored runs (recent human 4, bot 0; older human 12, bots 33). Count the entire button run, unlike [activation-forward lengths](../human_audit/README.md). Matching edges doesn't guarantee activation, charge or outcome. Of older bots, 267 games had 17 distinct policy hashes (273/630 long runs), 60 had named scripts and 10 had unhashed remote agents. Those are not matched policy comparisons.

- All 1,718 recent direct bot mismatches were chords. Human ability-bit presses by tick modulo four: 16/16/18/19; releases 14/19/15/17. Every one of 278 bot presses and 261 releases was phase zero despite 10/73 activations off-grid. Activation timing is not decision timing.
- Maximum ideal softmax probability of **any non-tap**, across the 24 bot starts, was 6.30e−23; across the 22 projected human starts, 1.63e−27. The report gives min/median/max, not confidence bounds. In a sequential IEEE port of [inverse-CDF sampling](../../bopl_agent.c#L447) (float32 differences, double exp and additions, largest possible 53-bit uniform), even that largest uniform selected tap at every onset. This is not a Mac binary or CUDA sampler measurement, a census of other states, or evidence that long holds are always useful.

Reproduce from repo root with the private [local assets](../mac_runtime/README.md), older archive, compiler and no external BOPL overrides. Synthetic tests compare an independent residual-lock recursion, edge enumeration, partial windows and sampler arithmetic. No training, user-facing game, or new match scoring.

```bash
set -o pipefail
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=native/artifacts/rl/venv/bin/python d=train/research/action_support
nice -n15 taskset -c 8 "$p" -B -m unittest discover -s "$d" -v
nice -n15 taskset -c 8 "$p" -B "$d/probe.py" | diff -u "$d/report.json" -
```

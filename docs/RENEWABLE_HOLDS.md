# Fresh generalists: explicit slots and renewable holds · 2026-12-12

**Don't promote this version.** Letting the policy choose a single ability every four ticks produced more credited kills but a lower score against both controls. This is an early learning test, not a comparison with the mature 142B checkpoint or a measurement of eventual strength.

## What changed

| Arm | Ability input | How long buttons stay down |
|---|---|---|
| Legacy | Any combination | Commit for 1, 2, 4, 8 or 16 decisions; Bow must then release |
| Slot-only | None or one slot | Same commitment and release rule |
| Direct | None or one slot | Repeat to continue, switch or release on any decision, including Bow |

Jump can accompany any choice. Direct can change jump without ending an ability hold. All arms can aim every decision. Direct uses `--single-slot-only 1 --renewable-hold`: the shared mask allows eight button states and only duration index zero before sampling and PPO. The tensor layout stays `[256,16,5]` for compatibility and matched initialization. The native player, trainer, frozen banks and evaluators read the rules per player; scripts keep their own timing. These rules are opt-in.

Six local FP32 runs from random weights. Within each seed (12401, 12402) all three initial weight files had identical SHA-256 digests. Each run trained for 1,000 updates × 24,576 learner decisions = 24,576,000, or 147,456,000 total. Same hidden-512 network, optimizer, entropy settings, existing `offense_kill_12_fast` reward, 111 training maps, 30% human-mix kits and otherwise random kits, self-play with snapshots and six adaptive scripted opponents. No EMA. Zero artificial observation delay for learners and for both sides of evaluation, following [the delay experiment](ZERO_DELAY.md). No added reward for longer holds or human-like inputs.

## Results · 32,016 evaluation games

Score = (wins + ½ draws) / games for the first policy. Each seed contributed 1,000 paired scenarios per head-to-head matchup, swapping seats and kits on the same map and game seed. Random kits sampled with replacement, all 124 maps, 10,800-tick cap. SD denotes the evaluator's sudden-death cutoff (episode tick ≥6,960). Counting all such games as draws is a sensitivity check, not a different training reward. Approximate 95% intervals use scenario-pair means or matched differences, conditional on these checkpoints; they do not measure variation across new training runs.

| Matchup | W / L / D | Score (95% interval) | By training seed | SD | SD as draws | Median |
|---|---:|---:|---:|---:|---:|---:|
| Direct vs legacy | 1,759 / 2,211 / 30 | 44.35% (42.87–45.83) | 43.30 / 45.40% | 28.45% | 42.61% | 44.2 s |
| Direct vs slot-only | 1,761 / 2,207 / 32 | 44.425% (42.98–45.87) | 44.20 / 44.65% | 29.53% | 43.58% | 45.5 s |
| Slot-only vs legacy | 2,138 / 1,822 / 40 | 53.95% (52.54–55.36) | 52.775 / 55.125% | 62.98% | 50.125% | 119.7 s |

- **Survival:** Direct vs legacy had 264 vs 99 credited kills before SD, but 1,909 vs 1,409 losses with a self or environment death. The latter counts distinct lost games, not events; a death classification doesn't establish what caused a mistake. Direct vs slot-only showed the same split: 245 vs 97 kills and 1,915 vs 1,404 such losses. On the 13 excluded training maps, direct still scored just 42.94% vs legacy and 41.87% vs slot-only (418 games each, subsets of the above).
- **Inputs:** In 3,580,035 decisions per side vs legacy, direct had zero locks and zero multi-ability presses. It started 1,485,056 runs of an ability button vs 129,688 for legacy. Only 45,690 (3.08%) reached four consecutive decisions vs 99,174 (76.47%). These are applied inputs, not casts. Legacy was locked for 3,214,899 decisions (89.8%); this early behavior is the opposite of the mature policy's near-exclusive taps.
- **Slot-only:** 306 of its 316 net wins came in SD (1,407–1,101 vs 731–721 before SD). This isn't evidence of better early offense. Long games don't prove intentional stalling.

### Transfer and kit checks

- Against held-out learned opponents K2 and R2, each arm played the same 4,000 games (500 pairs per opponent per training seed). Direct scored 7.075% (251 W / 3,685 L / 64 D), legacy 6.50% and slot-only 6.5125%. Direct minus legacy: +0.575 percentage points (−0.42 to +1.57). SD rates: 16.70%, 34.90%, 34.22%, respectively. These opponents beat all three badly; shorter games alone don't indicate improvement.
- Exploratory, added after seeing the skill gap: against `evasive-v2-easy` on non-space maps, 2,000 games per arm, direct scored 20.95%, legacy 16.375%, slot-only 16.225%. Direct minus legacy: +4.575 points (+2.21 to +6.94). The script kept its authored kit; each learner kept its sampled kit across seats. One script isn't a general win.
- Roll/Beam/Platform mirror: both sides had the same order, all six permutations equally represented. Direct vs legacy scored 55.38% (53.12–57.64) over 2,016 games, but 45.24% treating SD as draws, with **0 vs 33** credited pre-SD kills. Seed scores were 50.25% and 60.52%. Not a reason to replace the Mac bot.

**Next hypothesis:** test a learned continue/change choice for the ability, initially biased toward continuing. Keep jump and aim free and allow immediate interruption. That would make sustained actions easier to sample without forcing the old lock. Compare to both direct and slot-only at matched budgets before scaling. The current data don't prove that rapid switching caused the losses.

## Reproduction

From the repo root with the local Rust game library, CUDA training dependencies, and `benchmarks/{k2-s912,R2-s7211}` checkpoints installed:

```bash
A=$PWD/native/artifacts/rl
P=$A/venv/bin/python
D=$A/renew_repeat  # new directory; training refuses to overwrite a run
export PYTHONPATH=$PWD:$(realpath "$A"/dependencies/Puff*):$PWD/eval OPENBLAS_NUM_THREADS=1
export BOPL_RL_BACKEND=rust BOPL_RL_FORM_BODY=1 BOPL_QUIET_OVERFLOW=1 BOPL_RL_GAME=$A/libbopl_sim.so
"$P" train/build.py --device cuda --binding-only
make -j3 research agent gpu-eval AGENT_EVAL_CPU= AGENT_EVAL_FAST=
bash train/research/renewable.sh "$D"
"$P" train/research/renewable_eval.py "$D" 12401 12402
```

Local results: `native/artifacts/rl/renew_ab/summary_12401_12402.json` and per-game JSONL. The evaluator reuses completed matchup files in that directory; use a new directory for new weights. It verifies initialization, budgets, reward, delay, action flags, paired schedules and applied control constraints.

Checks: 74 training and 43 evaluation unit tests passed, plus `train/check_bank_kits.py`. `eval/test_action_controls.py` traces a Bow hold across a jump change, switch, release, ignored duration, legacy lock and reset. `eval/check_agent_fidelity.py sim` on maps 0–6 for each seed-12401 arm found zero native Linux/simulator mismatches across 4,337 decisions in 21 games. No Mac deployment or human evaluation.

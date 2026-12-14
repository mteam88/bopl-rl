# What makes the actor keep requesting Beam?

Diagnostic on the already analyzed [KB03 triggers](opportunity.json), before opening KQ02. The first blanket release cost one point over 992 starts. Of the 47 triggers, 41 pairs were still playing after four ticks. Both sides of all 41 still showed Beam active then. That gives a chance to distinguish a change in the bot's previous input from a later change in the visible ability state.

Reconstruct both trajectories from the sealed tapes. At all 47 roots, use the recorded observation history from tick zero and a separate recurrent state per policy. Test KC03, the policy that produced these triggers, the BR01 founder and the KS04 Roll specialist. Hold the incoming state fixed and remove only the visible rows matching the nearby box criterion for this decision. Compare the probability assigned to omitting the Beam button. This probes immediate sensitivity to those rows. The recurrent state and other observation features can retain information about the threat.

At the next decision, take all pairs with both games still running. Use the same post-root recurrent state and compare the two resulting actor observations. Cross the previous-action features of each with the rest of the other's observation, retaining the latter's legal mask. Compare both substitutions and average their marginal contributions, so the two contributions add to the observed change. Check which features actually differed. Include an additional swap of just the previous Beam bit and its run length, leaving the other buttons in place. Count the next sampled Beam requests on the real KC03 tapes as a separate cross-check.

Report probability differences in points, sensitivity in absolute points and paired map-cluster uncertainty. Include counts for gates and exclusions. Inspect the distributions before proposing a new experiment. The hybrids can be out of distribution. This exploratory readout identifies how given inputs affect button probabilities on these prefixes. It cannot determine what should have been played or how often a different actor would reach these states. No training targets, decisions about teachers or overrides follow from this diagnostic.

## Result · previous buttons strongly affect the next choice

[Raw probabilities and summaries](cues.json) · [Paired analysis](cues.py) · [Original film](cue_film.json)

KC03 sampled all four buttons at every trigger. All 47 preceding inputs were also all four buttons. All 16 choices were legal. On 41 pairs still playing four ticks later the original policy sampled all four again in 41/41. After the forced one-decision release it sampled none in 38/41 and all four in 3/41. Legal masks agreed across each pair. The visible Beam flag was still on for both arms in all 41. Six pairs ended on at least one side before the comparison.

The policies saw the same recorded inputs up through the decision where KC03 was edited. Each processed its own recurrent state. Only KC03 played these games. The other policies were queried on the same histories. The table gives the change in probability of omitting Beam at the next decision, in percentage points. Widths are 1.96 standard errors clustered by map, 41 pairs on 37 maps. Selection and training uncertainty are outside these widths.

| Actor | Release minus keep | Previous action contribution | Rest of observation | Clear only Beam history on keep | Restore only Beam history on release |
|---|---:|---:|---:|---:|---:|
| KC03 | +92.24 ± 7.71 | +91.71 ± 7.89 | +0.53 ± 1.91 | +2.48 ± 4.65 | −71.88 ± 12.20 |
| Founder | +87.73 ± 9.29 | +88.44 ± 8.68 | −0.70 ± 3.33 | +1.01 ± 1.39 | −73.59 ± 11.93 |
| KS04 Roll | +85.77 ± 9.93 | +88.69 ± 8.34 | −2.91 ± 3.39 | +2.78 ± 4.35 | −72.27 ± 11.89 |

The only differences in the previous-action block were the four button bits and four hold lengths on every pair. The contribution columns average the two orders in which the input blocks can be replaced. For KC03, substituting only the release history on the keep observation increased the probability by 91.18 ± 8.52 points. The reverse substitution reduced it by 92.24 ± 7.71. The final two columns show why a single average for Beam alone is misleading. The other held buttons strongly condition the effect.

## What about the incoming threat?

At the original 47 triggers on 39 maps, hiding the nearby box rows from KC03 shifted its probability of omitting Beam by +0.030 ± 0.059 points. The absolute change averaged 0.030 points for KC03 and 0.00050 for KS04 Roll. Small probability changes here can mask large shifts in logits. Hiding the rows increased the odds of omitting Beam on 43/47 and 44/47 respectively. Both actors were already extremely confident in holding Beam. The entity features carry information, and the recurrent state can retain earlier sightings.

After seeing the paired result, I ran an exploratory check at the trigger itself. I cleared subsets of the latest button bits and corresponding run lengths, with aim, earlier inputs, state and world held fixed. All four cleared together raised the probability of omitting Beam by 89.66 ± 8.34 points for KC03 and 81.35 ± 9.92 for Roll. Clearing Beam alone raised it by 4.03 ± 5.47 and 2.07 ± 4.07. After clearing all four, removing the box rows shifted the probability by an average **absolute** 12.38 and 20.57 points. The JSON stores all 16 subsets indexed by the mask of removed buttons, and contributions averaged over all 24 removal orders. These artificial inputs can contradict the rest of the game state.

On the [original film](cue_film.py) at tick 2,220, the Roll specialist assigned 1.84e−8 probability to omitting Beam. Clearing only the previous Platform bit and its run raised that to 98.24%. This dramatic example failed to identify useful rescues. Across KB03 that same edit took Roll above 50% on just one trigger, where the two actual continuations scored equally. KC03 crossed on two, also both ties. A second retrospective split took cases where seeing the box raised the probability of omitting Beam. It found four for KC03, six for founder and three for Roll. Each subset had one improvement, one regression and zero net points from the original KB03 release. [Split code](cue_splits.py) reports support, improvements, regressions and net points.

**Decision.** Keep the original negative KB03 result, −1 point across 992 starts. Breakdowns of the input features cannot justify clearing history in play. For future training, distinguish starting a button combination from continuing one. Measure teacher probabilities at transitions on student histories before upweighting them. Retain a control for useful sustained presses, including the 15 quick wins lost by the release. Require fresh paired games under the one-actor rule.

[De Haan et al.](https://arxiv.org/abs/1905.11979) motivate interventions on information that predicts past behavior. These policies also trained through RL, so the experiment cannot assign blame to imitation. The [RSL-RL implementation](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/distillation.py#L123-L160) records teacher outputs on student observations and resets both on done, a useful precedent for a transfer check. The [Faynt announcement](https://x.com/coatol5/status/2110093868658205184) describes a shared checkpoint across characters. Its [paper](https://arxiv.org/abs/2610.02144) reports restricted mirror RL and differing action delays in its main comparison. It gives no evidence for a particular history intervention here.

## Reproduce

Single CPU thread in the artifact venv, CUDA hidden, TF32 disabled, no inherited BOPL settings. Both tapes replay to their recorded winners and terminal times. All root observations match the earlier hashes. Repeated runs reproduced both JSON files byte for byte. Independent review checked the original paired calculation and button counts. Five synthetic tests include the exploratory subset arithmetic.

```sh
d=train/research/kit_cycle
python -B "$d/test_cues.py"
python -B "$d/cues.py" | cmp "$d/cues.json" -
python -B "$d/cue_film.py" | cmp "$d/cue_film.json" -
python -B "$d/cue_splits.py"
```

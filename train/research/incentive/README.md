# C1 · What actually gets rewarded?

**Base credit works; the early bonus has a narrower definition.** No production, live shim or training changes. Development diagnostics only. Keep current comparisons locked; do not infer a policy improvement from identifying a payout difference.

## Fresh native pilot

The predeclared `PROTOCOL.md` run completed 80/80 games (147,085 joint decisions, zero observation overflows). `pilot.json` stores source hashes and every death, nonzero reward or terminal decision. `report.py` reconstructed each recorded outcome, kill, death and summed reward and both independent VM tallies within 2e−6. The 80 deaths included 14 raw opponent kills (8 early) and 2 creator-only opponent kills, **both late**. One game timed out and one had both win flags; both players received −1 outcome for each of those games. No evidence here about the prevalence of missed early bonuses.

- Seed 81273003: tick 2476 P1 received +.288 kill and +.37466669 style; +1 arrived on the next decision (tick 2477). Pay attention to the event decision, not just the terminal tick.
- Seed 81273034: tick 7324 actor 0, creator 2, subject 1; P2 received +1.288 including the kill. The premium had already expired.
- Exploratory follow-up after the null on early creator events: `fixture.sh` generates a **synthetic** two-player death at tick 1800 using native counter/credit and compiled style functions. Actor and creator-only attribution each yielded +.288 base, but +.600 vs 0 style. This isolates the mechanism, not natural event frequency. It does not run the full step or PPO.

## Archived development blocks, not pooled with pilot

`zero_ab/base0-0_vs_parent-0_{12201,12202}` (zero delay on both seats; 2,000 pairs, 4,000 games). 1,577 evaluation credits minus 1,509 raw opponent deaths = 68 additional credits. In 67/68 the credited seat carried Missile or Spike. At least 45 ended before tick 3600; the total omitted style relative to all-credit parity would be **at least 35.0396 undiscounted units** at scale one, using terminal ticks as the *latest* possible decision ticks. These are retrospective proxies, not actual learner payouts. No cause-by-ability labels inferred from kit membership.

2,435/3,943 decisive winners had no credited kill. 53/1,561 seat-games with credit did not win. The other 57 games were 42 both-dead and 15 timeouts. Nine games had a seat with >1 credit; all nine included Duplicator. Example: seed 1285286, A in seat 1 won despite 8 deaths, B got 6 credits and 1 death. Ignoring style and discount, applying the reward formula gives A −1.304 vs B +.440. This rare inversion does not show that PPO saw a negative winner target or that the bot exploited it.

## Where the definitions diverge

- `native/src/rollout/events.rs` emits raw actor plus creator; `eval/kill_credit.py` and `eval/gpu_eval.c` give creator fallback. `train/bopl_puffer.h` (`bopl_credit_from`, `bopl_step_finish_with`) adds the fallback to base credit under writer bit 16, active in 112. Neither function rewrites style events.
- `styles/offense_kill_12_fast.toml` requires `ev.actor == self` and a different subject. `train/bopl_style.h` reads raw actor. In this configuration a credited opponent death pays +.288; every death costs .288. Draws are −1 outcomes for both, not the evaluation half-point. Event-only premium is `1.2 * max(0,1−episode_ticks/3600)` per qualifying event. These environment rewards are not discounted returns, critic targets or advantages.

**Next:** record outcome, raw/fallback credits, deaths, time and actual premium separately in the next study. Don't prioritize a parity patch as an explanation for broad weakness. To test incentive alignment compare a frozen outcome-only arm to existing shaping (same draw convention, budget, starts and seeds); evaluate wins, draws, duration and per-kit effects on held-out pairs, not shaping totals. Isolate creator parity separately if testing that mechanism.

From repository root, with the original local simulator, model and development artifacts:

```sh
d=train/research/incentive
nice -n 15 python3 "$d/report.py"    # prints receipts and checks the archived pilot
"$d/fixture.sh"                       # synthetic post-pilot test
"$d/run.sh" --out /tmp/c1-repro.json # fresh copy, refuses an existing output path
```

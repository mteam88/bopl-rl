# Round 1 · release Beam at tick 2,220

**One legal decision rescued the bot in this exact state.** Keep aim 95, change buttons 15 to 0 for ticks 2,220–2,223 after warmup, then return control to the policy at 2,224. All 48 continuations lasted over 180 more ticks. They ended in 25 wins, 3 draws and 20 losses (26.5/48 points). Unmodified policies and a forced replay of the single recorded decision each lost 48/48, with a missile death event at 2,230. Each of the four actors put over 99.999% of its button probability on keeping the Beam bit set in this state.

**The strongest objection is timing.** In a separate 32-seed test across the same four pairings, the release survived the 84-tick check 32/32 at 2,220, 0/32 at 2,216 and 0/32 at 2,224. Let the opponent take over at 2,216, keep the bot's filmed 98/15 for four ticks, and do the same 95/0 release at 2,220. It lost 32/32. All 224 timing branches began with the opponent releasing its missile control. Moving that decision also changes the incoming trajectory. These are sampler replications on one map, one pair of kits and one recorded prefix. A human, another opening or a new live game could easily differ.

## What the buttons actually did

[KC01](../consolidate/film.py) identified an edit one tick inside a repeat. The original legal packet at 2,172 is 255/15. Roll is already active. The jump bit exits it, then the simulator counts the next ability at 2,173. Buttons 15 activated Beam in 32/32 full trials, 11 activated Platform in 32/32. Platform scored 10 wins and 2 draws (11/32 points), Beam 17 wins and 4 draws (19/32). Five paired results improved and twelve worsened with Platform. Half the trials used a D0 student facing a D0 parent, half used the original nine-tick delay on both sides. The same 16 seeds were used in each pairing. Unforced D0 chose neither in the first 20 ticks in all 16 trials, D9 activated Beam in all 16.

At 2,220 the filmed bot is already in Beam. The decision is whether to keep holding it. Each cell below gives wins/draws/losses out of 12 at matched seeds. D0 means zero observation delay. D9 uses the same weights as the parent with nine ticks of delay. The opponent acted from the branch onward. Only the bot's first decision was overridden. Comparing full release against unforced play, opponent packets differed in 0/48 pairs at 2,220, 0/48 at 2,224 and 36/48 at 2,228.

| Bot vs opponent | Unforced | 95/15 | 95/11 | 95/0 |
|---|---:|---:|---:|---:|
| KC01 student vs parent D0 | 0/0/12 | 0/0/12 | 7/1/4 | 7/1/4 |
| KS01 specialist vs parent D0 | 0/0/12 | 0/0/12 | 7/1/4 | 8/0/4 |
| Parent vs parent D0 | 0/0/12 | 0/0/12 | 4/0/8 | 6/0/6 |
| Parent vs parent D9 | 0/0/12 | 0/0/12 | 0/0/12 | 4/2/6 |

The same one-bit edit, 15 to 11, had different consequences. D0 resumed with no Platform activation in the next 20 ticks in 36/36. D9 actually activated Platform at 2,228 and died at 2,229 in 12/12. Both seats' delays change here. Full release avoided early activation across all pairs. This follow-up used the same seeds as the one-bit experiment after seeing that failure. The pairing blocks use different seeds, so differences between actors are descriptive.

In a separate 44-seed panel, 129/0 for one decision also rescued 44/44 beyond 180 ticks (19 wins, 2 draws). Two such decisions then 129/8 activated Platform at 2,228 and lost 44/44. Three then 129/8 activated it at 2,232 and survived 44/44 (12 wins, 2 draws). Four 129/0 decisions gave exactly the same 13/44 points as the late cast (11 wins, 4 draws), with 11 paired improvements and 10 regressions from adding Platform. Evidence favors interrupting Beam and avoiding a premature cast. There is no measured advantage to adding the late cast.

[Independent traces](traces.jsonl) use the journal seed and native sampler without realigning draws. The slot counters and spawned entities are separate checks. At 2,172 the 11 edit produced an active type-2 entity with source ability 14 at 2,197. The delayed 2,232 cast produced one at 2,256. The early 2,228 cast incremented the activation counter and died before creating one. A chord alone would be a misleading training label.

## Method and reproducibility

- [Plans](plan.py) and [receipt](report.json) cover 2,193 exploratory branches. Of these, 552 were scheduled for full resolution (base, full, bit and release), with a 10,800 episode-tick cap and zero timeouts. Short screens mark surviving branches as cut. None count as wins. The 28 held-aim alternatives at 2,172 produced no quick wins in 56 screens. Neither did the 60 jump or Platform then Beam combinations. The later sweep led to the release test. No independent map holdout or statistical promotion test.
- [Runner](react.py) verifies the KC01 inputs and round metadata. It uses q32 with FORM_BODY off and the native CPU shim. Replay identity checks use archived hashes because Rust reports placeholder metadata. Each parent process also completes the original film to the recorded loss with activation totals 3/3/0. The world follows both recorded packets every tick before the fork. Both policies see the true wire each tick. For the former human seat only, the shim's own action history approximates within-repeat changes using the first packet of each four-tick interval. Forced durations are tap. The recorded bot packets must match tick for tick.
- The fork copies both recurrent states and the Rust world. Each agent sees the resulting observations and is stepped even during interventions. No subsequent recorded opponent inputs are used. All interventions must pass the shim mask, match the requested packet, have no repairs and hold for the repeat while alive. Paired native draws align by seat and decision, even when forcing skips sampling. A temporary C helper reads the sampler offset from the pinned shim source. The process-local stream is checked against native reset and post-decision draws. Both-team win flags count as a draw. Terminal results use wins plus half draws.
- [Scorer](score.py) checks every planned cell, matching first opponent packets, hashes, activations and deaths. It stores per-seed outcomes and canonical hashes including both action-stream digests. Roles in JSON are opponent first. Seed strings follow ascending seeds per pairing, pooled in lexical role order. Six complete branches for seed 8000 replicated identically with two workers instead of five. [Diagnostics](diagnose.py) replicated byte-for-byte. All experiments were CPU only, offline and local.

From the repo root with the archived artifacts installed, run the following on Linux. Only the temporary directory receives output. The full suite can take several minutes.

```bash
set -eu
d=train/research/film_reactive
p=native/artifacts/rl/venv/bin/python
out=$(mktemp -d /tmp/film-reactive.XXXXXX)
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
for stage in scout base aim combo late dodge full rob action bit release timing; do
    "$p" -B "$d/plan.py" "$stage" > "$out/$stage.json"
    nice -n 14 "$p" -B "$d/react.py" "$out/$stage.json" --workers 4 > "$out/$stage.out"
done
nice -n 14 "$p" -B "$d/diagnose.py" > "$out/diagnose.out"
cmp "$d/traces.jsonl" "$out/diagnose.out"
"$p" -B "$d/score.py" "$out" > "$out/report.json"
cmp "$d/report.json" "$out/report.json"
```

For specialist training, mine independent Beam commitments under incoming threats and compare a four-tick release with continuing and delayed casts. Require transfer to unseen starts where the opponent has controlled the threat throughout. The recorded tick and human suffix should stay out of training.

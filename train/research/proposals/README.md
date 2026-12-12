# Proposal coverage on the frozen 142B bot

**Four distinct actions almost never give the ranker a choice between abilities.** Where two or more slots were separately executable, the corrected native Gumbel top-4 averaged **1.004 distinct ability-bit patterns** (ignoring jump). In 5,480 of 5,516 such roots, *none* of the four actions activated even one reference slot. This is mainly a question of **whether to cast at all**. The raw policy itself activated a reference slot in only 25 of those 5,516 roots. A player may be right to wait.

This is a simulator **proposal** test, not a test of returns, button quality, search strength, or human play. The single-slot method was designed to cover these choices. It may sacrifice movement, timing or aim alternatives and its conditional aim may be poor for low-probability buttons. Do not deploy or train against this metric.

## Development pilot

[Protocol](PROTOCOL.md) frozen before measurement, SHA-256 `daff9460bde1b1466ecb9db378a3c893ff7a78dabd6f8651f0c1b79dcf8ba461`. [Results](pilot.json) include per-game counts, fixture seeds and lineups, hashes, intervals and denominators. Both seats: 142B EMA sampled with zero delay and legacy action rules. 32 games (16 mirrored shuffled human-mix kits, 16 independent any-3), 43,826 joint decisions, 7,306 randomly phased periodic seat-decision samples. No human game data or held-out inputs. Separate tap forks at the raw aim found 0/1/2/3 executable slots on 1,090/700/1,490/4,026 roots, respectively. This operational test is not exhaustive and says nothing about when a cast is desirable.

Primary stratum: **5,516 roots in 31 games**, totaling **15,058** separately executable slot positions. Each coverage count comes from actual activation telemetry on one-decision forks against the same opposing action. A chord can activate more than one slot within four ticks; a count of two slots need not mean two distinct decisions or even two actions. All methods sampled legal actions. Top-4 is the highest-scoring four of the same corrected Gumbel top-16, not a separate draw.

| Proposed set | Roots covering ≥2 slots | Roots covering ≥1 | Slots covered |
|---|---:|---:|---:|
| Raw singleton | 3 | 25 | 28 |
| IID four incl. raw | 6 | 31 | 37 |
| Native top-4 | 7 | 36 | 43 |
| Single-slot diversified four | 5,516 | 5,516 | 15,057 |
| Native top-16 | 20 | 81 | 101 |

The paired difference (diversified four minus top-4, ≥2 slots) was **+99.873 percentage points** [99.768, 99.951] from 5,000 paired whole-game resamples stratified by track. Mirror: 2,398/2,398 vs 5/2,398 across 15 contributing games; any-3: 3,118/3,118 vs 2/3,118 across 16. The bootstrap quantifies variability only within a small development sample of this checkpoint and simulator. The all-success arm's degenerate bootstrap is not a guarantee. Long games carry more weight. In the JSON, `all.miss` includes roots with no executable reference; use `any.miss` or `multi.miss` to condition on opportunity. `buttons` and `groups` are sums of per-root distinct counts divided by roots; `covered` is slot-weighted.

Quality checks: 175,344 method entries checked under masks (counting repeated tuples across sets; identical forks reused), 21,909 legal reference taps, zero missing baselines, no background or unrequested activations, and 7,306/7,306 raw fork activation masks matched real next-step telemetry. The separate smoke run yielded identical action, observation, mask and telemetry histories with and without probing. Native observation overflow counter summed to 2,266 across the full games; no games excluded. This was the league simulator, not a live Mac timing test.

**Next test:** preserve a shared raw option including the choice not to cast. Compare three additional prior draws against three one-hot slot options with the same ranking budget. Evaluate selected actions with *independent* continuations against other policies and then whole games. Stratify ordinary opportunities separately from moments where the bot actually starts a cast. A wider prior or a guaranteed cast menu is not evidence of better play.

## Reproduce

From the repo root with the installed league Rust simulator, 142B weights and sidecar, native CPU policy evaluator, PufferLib headers and RL virtualenv:

```sh
train/research/proposals/run.sh --out /tmp/proposal-replication.json
```

Uses one low-priority CPU thread, no GPU and a disposable shared library. Output must be a new path. Compiles the current working tree, including the corrected `train/bopl_search.h`; compare hashes in `pilot.json` when reproducing. Same-hardware deterministic histories are recorded per game; the smoke history additionally includes observations and masks. No persistent installed binary is modified.

# SC01 · 142B EMA vs. archived human play against the same scripts

**The D0 policy won 237/260 games (91.2%); the archived human won 50/65 (76.9%).** The paired score difference was **+14.2 percentage points** over 65 starts. Neither arm drew or timed out. All eight games reaching 6,960 active ticks were bot wins; counting those as draws lowered the bot score to 89.6% and the gap to **+12.7 points**. Duration alone does not establish stalling.

Each row compares four policy samples per start with one historical human game. Scores weight starts equally. The script and session rows partition the same 65 starts two ways; sessions 1 and 2 each contained just one script. Deltas are bot minus human, in percentage points.

| Group | Human wins/games | Bot wins/games | Δ score | Late bot games | Δ late as draw |
|---|---:|---:|---:|---:|---:|
| All | 50/65 | 237/260 | +14.2 | 8 | +12.7 |
| archer-hard | 4/7 | 28/28 | +42.9 | 0 | +42.9 |
| evasive-hard | 4/4 | 16/16 | 0.0 | 1 | −3.1 |
| evasive-v2-hard | 9/15 | 52/60 | +26.7 | 4 | +23.3 |
| mixed-hard | 4/4 | 16/16 | 0.0 | 1 | −3.1 |
| mixed-v2-hard | 21/26 | 90/104 | +5.8 | 2 | +4.8 |
| pursuer-hard | 8/9 | 35/36 | +8.3 | 0 | +8.3 |
| Session 1 | 21/26 | 90/104 | +5.8 | 2 | +4.8 |
| Session 2 | 9/15 | 52/60 | +26.7 | 4 | +23.3 |
| Session 3 | 20/24 | 95/96 | +15.6 | 2 | +14.6 |

**This is not a head-to-head result or evidence of superhuman generalist play.** One human played P1 Bow/Platform/Dash against P2 Dash/Bow/Platform. The Linux q32 scripts reacted anew; [historical agreement](../script_reference/README.md) does not prove Mac parity on new trajectories. Neither maps nor opponents are known holdouts. Repeated samples do not add human observations, and script and session effects cannot be separated here. No significance test or promotion decision.

[Protocol](README.md) · [Full report](report.json) · [Closure receipt](receipt.json). Independent reconstruction checked the pinned cohort and human labels, all 260 ordered terminal records, and every aggregate against the report. No games were rerun.

- Plan SHA-256: `f3e5ba40dc3c7311a7f9a48c627d281b3c7fce4929abd228472ef42ef96d610b`
- Raw SHA-256: `21b15a6f4af1e08ed5d0ddcce63c26da060bfcc2881a590c19842661d41afbf4`
- Report SHA-256: `267108fe42d0a9815402332606c028b91a0e483d07f9d0d0137b12dd31c92d24`

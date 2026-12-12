# Slot SC01 · Does pressing several buttons mean “take the first slot”?

**No, not generally.** In 539 of 1,063 comparable four-tick windows the incumbent activated a higher slot even though a lower one worked when pressed alone. In 520 of those 539 it didn't press the lowest executable button. Pressing every legal button instead produced just the lowest executable activation in 1,027 of the 1,063. Partial chords already route around priority. This does not show intent, good choices or more wins.

Closed 2026-12-12. [Protocol](PROTOCOL.md) · [implementation](check.py) · [report](report.json). This ID is local to `slot_fork`, unrelated to [script SC01](../script_compare/RESULTS.md).

## What was held fixed

Replay both [SF01](../slot_fit/README.md) sampled development tapes, including the annotation hashes. On every joint step, run a [private fork](../delta_fork/README.md) with the same action before advancing the main world. All 98,304 comparisons matched exactly on both seats: padded rows, masks, telemetry, style deltas, rewards, elapsed ticks, terminal, timeout and overflow. There were 92 terminals, one timeout and 66 short steps. Neither tape had a locked decision (`locked` omitted when zero). None of 182,524 no-request seat decisions activated.

For each sampled request, vary only that seat's ability bits; hold jump, aim, duration and the opposing packet fixed. Count per-slot entries over this step, not readiness at its start. Reuse identical packets. A comparable window has exactly one observed activation, no activation on removing the request, and at least two legal singles each activating their own slot once and nothing else, including the observed slot. This selects **7.5% of requests**, not all decisions. Maximal means every legal ability button; strict means the first ready pressed slot, otherwise lowest pressed.

| Count | 48801 | 48802 |
|---|---:|---:|
| Requests / alternative forks | 6,766 / 27,741 | 7,318 / 31,321 |
| Skipped lowest / comparable | 192 / 418 | 347 / 645 |
| Same, before tick 600 | 53 / 120 | 64 / 113 |
| Maximal produced lowest alone / comparable | 402 / 418 | 625 / 645 |
| Active chords with no matching single | 32 / 926 | 52 / 1,027 |
| Of those, only one observed activation | 0 | 2 |
| Strict changed active chord / lost all activations | 246 / 204 | 200 / 142 |
| Strict created activation on a previously inactive request | 142 | 337 |

An oracle single can often match the entry counts, but sees the future and need not preserve state, release, aim or subsequent actions. Strict readiness does not implement that oracle. The intervention does not re-decode conditional aim and is **not** an evaluation of the S0 edit. No scoring, learning or deployment.

## Post-hoc concentration check

[Episode analysis](concentration.py) required byte-identical primary output, with the same forks and no new actions. [Sensitivity](sensitivity.json) includes one partial final episode per tape. Pool both seats within episode; first comparable decision uses seat 1 on a tie. These are descriptive ranges, not confidence intervals.

| Check | 48801 | 48802 |
|---|---:|---:|
| Episodes with a skip / episodes with a comparison | 45 / 48 | 39 / 43 |
| Equal-weight mean within eligible episodes | 47.5% | 53.9% |
| Pooled rate dropping one eligible episode | 43.9–47.5% | 50.7–56.1% |
| First comparison only | 17 / 48 | 24 / 43 |
| Only seats with three distinct starting abilities | 147 / 353 | 322 / 585 |
| Exclude episodes with any observation overflow | 192 / 418 | 336 / 627 |

All 738 main-stream overflow increments were in one episode on 48802. The slot finding survives its removal. Do not generalize the counts of new activations: one episode alone accounted for 973 of 1,450 maximal-chord creations on 48802. Repeated states, kit-specific patterns and related self-play make individual windows poor statistical units. These tapes do not establish any rate against a live player.

## Reproduce on the pinned host

Use the exports and `cpu` helper in [SF01](../slot_fit/README.md), repo root, no inherited BOPL overrides or PAUSE. The library hash is machine/build specific. The first run took about 106 wall seconds and the post-hoc replay 114.

```bash
set -e
d=train/research/slot_fork; w=$(mktemp -d)
taskset -c 8 nice -n19 train/research/delta_fork/build.sh "$w/private.so"
cpu "$d/test_check.py" -v; cpu "$d/test_concentration.py" -v
timeout 900 taskset -c 8 nice -n19 native/artifacts/rl/venv/bin/python -B "$d/check.py" "$w/private.so" "$w/trace" > "$w/out.json"
cmp "$w/out.json" "$d/report.json"
timeout 900 taskset -c 8 nice -n19 native/artifacts/rl/venv/bin/python -B "$d/concentration.py" "$w/private.so" "$w/by_episode" > "$w/sensitivity.json"
cmp "$w/sensitivity.json" "$d/sensitivity.json"
```

Primary SHA-256 `afff6b6d825fa4750ca59d24d0e8aa1f367ba47ac54cf8a9775dc846e7d7bdcf`; post-hoc `942a20eadf9ee95106a0d692ef1ac8b01b8a862ae188cc333089f74ce10a1300`.

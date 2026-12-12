# RC01 · Keep the mature actor, change the hold rule

**The mature actor would sometimes keep a button down without retraining.** That is a local distribution change, not evidence of better play. In 10/14 archived games there was at least one decision at which legacy disallowed a previously pressed Bow bit. Most of that shift was **not** immediately after the matching slot activated. Don't count a button as a cast or use a duration bonus.

[Report](report.json) · [Code](check.py) · [Related support audit](../action_support/README.md)

The same 142B EMA runs through two private Linux native shims, both delay keys zero, four-tick repeat. Flags 0 (legacy) vs 4 (renewable, still all 16 chords), not H01's direct single. Both see the same reconstructed q32 states, FORM export and pickups off, from the 14 P2 Mac rounds originally played with delay 9. All 16,543 post-warmup ticks reproduce recorded P2 packets **when forced** at decision boundaries with duration index 0, without legality fixes. Natural end ticks and winners match. This isn't a rerun against a responsive player.

| Archived decision | Count | Sum of newly allowed probability | Above ½ |
|---|---:|---:|---:|
| Immediately after matching slot activation in prior window | 24 | 8.018 | 8 |
| Other release restriction | 72 | 48.589 | 49 |
| Unchanged button mask | 4,048 | 0 | 0 |

On these forced histories both recurrent inputs and exposed unmasked logits agree exactly. The forced path exposes combo-zero aim only. For any *common* button the conditional angle law is identical by construction (same weights, history, row and decoder, not measured separately for every combo). Legacy's button law is the renewable law conditioned on not repeating any forbidden bit. The independent duration head is unrestricted for legacy; renewable forces shortest. If `r` is newly legal button mass, `h` legacy non-tap mass, the common joint overlap is `min(1-r,1-h)`, so ideal joint total variation is `max(r,h)`. Sum `h` = 7.27e−16. Mean TV = 1.37% across the 4,144 decisions, 58.97% on the 96 release windows. No independence assumption or test; these selected histories do not estimate free-play exposure, charged releases, divergence frequency under a specific RNG coupling, or wins.

Separately checked the first 16 unforced decisions per game per arm (224 each) on the recorded world stream: independent SplitMix64 + masked inverse CDF in button → conditional angle → duration order. [Native sampling](../../bopl_agent.c#L447) still consumes a draw for a singleton mask. This is not a desynchronization from merely removing duration choice.

From repository root, with the private local assets and compiler:

```sh
set -o pipefail
p=native/artifacts/rl/venv/bin/python d=train/research/renew_chords
nice -n15 taskset -c 8 "$p" -B -m unittest discover -s "$d" -v
nice -n15 taskset -c 8 "$p" -B "$d/check.py" | cmp - "$d/report.json"
```

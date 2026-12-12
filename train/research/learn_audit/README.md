# Zero-delay learner audit (2026-12-12)

**Hypothesis, not a win-rate result:** At 15 decisions/s, γ=.995 halves a payoff's weight every 9.22 s. This can favor strategies that end some games quickly over strategies that win more often. Test γ in matched scratch arms, retaining a control for the action interface. Don't infer that PPO ignores late states: it trains on state-local normalized advantages without an episode-prefix discount. Increasing γ also changes bootstrapping and variance; it does not remove the explicit early-kill bonus.

## Measurement

CPU Rust simulator, two sampled copies of each policy, no injected delay, training maps and independent generalist loadouts, no bank or scripted opponents. The mature 142B EMA was trained with delay; only its evaluation is zero delay. Fresh means the two direct-control pilots at 24.576M learner decisions. These are **not** paired treatment effects. Each stream contains 98,304 player decisions; complete games only for the spawn analysis. See `result.json` for SHA-256s and denominators.

| Policy / sampling seed | Games | Median seconds | Longer half's share, γ=.995 | Same data, γ=.9995 | First-pass unique sequences (proxy) |
|---|---:|---:|---:|---:|---:|
| Mature / 48801 | 48 | 58.9 | 0.58% | 27.9% | 49.0% |
| Mature / 48802 | 44 | 68.1 | 0.036% | 25.1% | 51.3% |
| Direct 12401 / 48801 | 71 | 28.7 | 5.12% | 39.3% | 56.3% |
| Direct 12402 / 48802 | 82 | 20.5 | 9.85% | 40.8% | 58.0% |

The spawn metric ranks completed games by duration and sums absolute discounted returns across both seats. Rewards are simulator telemetry (outcome + kill + death) plus increments of the compiled `offense_kill_12_fast` payout at full scale. γ=.9995 is an offline reweighting, not a trained policy. Neither aggregate is a measure of gradient mass or a human benchmark.

## Learning implementation

- `train/bopl_puffer.h` pays shaping, outcome and style. The local Puffer patch removes upstream reward clipping. The v4 critic in `train/bopl_v4.cu` learns via HL-Gauss cross entropy (21 bins on ±2.5); do not interpret logged clipped scalar value loss as its actual training loss.
- The patched `pufferlib.cu` uses the next index's reward and done, with the last observation as bootstrap and its advantage zero. Here post-action CPU telemetry is already aligned to the acting state. `lost_terminal_at_boundary` counts **seat transitions** at the final index, not unique episodes.
- `check.py` reconstructs GAE (λ=.9, initial importance ratios 1) and shuffles 128-step sequences into synthetic learner batches. For probabilities proportional to `(sum abs(A))**.8 + 1e-6`, the expected fraction touched by N replacement draws from N sequences is the average of `1-(1-p)**N` (~63.3% uniform). Mature terminal-bearing sequences make up 12.0% / 10.7% of rows but receive 33.5% / 31.4% of initial draw probability. **Not actual replay counts:** training updates sampled values and ratios and recalculates priorities between minibatches. The proxy freezes them, omits opponent mixing, uses CPU precision and does not measure downstream gradient strength. Historical warm-start controls in `native/rl/research/PLAN-2026-10.md` did not favor removing prioritization.
- Separately, actual `renew_ab` pilots using `--v4-full-rows 0` and `--v4-row-budget 6,12,18,8` dropped entity rows during training. Last `metrics.jsonl` records for seeds 12401 / 12402: direct 128,223 / 28,560 rows in 23 / 10 updates, legacy 1,945 / 1,067 in 1 / 1, slot none. Inspect `set_overflow_total[2]`, `set_overflow_updates`, `update`. Only the last forward of each of 1,000 updates was observed (`train/train.py:1863`); these are not total drops over all minibatches. With `--v4-full-rows 1` the counter means kept past budget, not lost. No causal attribution to arm performance.

## Reproduce from the repository root

Requires the local RL venv, built CPU simulator and policy evaluator, the 142B EMA with sidecar, and the direct pilots (including `style.bin`). Binary caches are ignored, not source files.

```bash
export PYTHONDONTWRITEBYTECODE=1
H=train/research/learn_audit
A=native/artifacts/rl
P=$A/venv/bin/python
D=$A/learn_audit
for s in 48801 48802; do
  "$P" "$H/sample.py" --rows 768 --out "$D/mature$s.npz" --seed "$s"
  "$P" "$H/sample.py" --rows 768 --out "$D/fresh$s.npz" --seed "$s" \
    --checkpoint "$A/renew_ab/direct_$((12401+s-48801))/checkpoints/policy-032768000.bin"
done
"$P" "$H/check.py" > "$D/report.json"
diff -u "$H/result.json" "$D/report.json"
```

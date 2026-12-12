# X01 · single-row diverse menu

On this Linux host the actor-only sampler matched the frozen R01 D menu on **512/512** probes: 256 real seat-decisions and 256 synthetic ones. Raw tuples, updated raw RNG states, all four ordered candidate tuples, and all 6,144 per-head log probabilities matched exactly. This checks proposal fidelity, **not** ranking, play strength, end-to-end visibility, or Mac parity.

## Use

Use [build.sh](build.sh) for the private research library. The [C interface](menu.h) also works by itself, with no simulator, policy or search dependency. Compile [menu.c](menu.c) **twice** and link both objects with `-lm` without LTO. The sampler needs strict arithmetic like [bopl_search.h](../../bopl_search.h); only Fourier expansion needs the evaluator's flags. Using strict arithmetic for both produced ~3e-5 absolute drift on an aim log probability in the audit.

```sh
d=train/research/rank_transfer
cc -std=c11 -O3 -fPIC -Itrain -c "$d/menu.c" -o "$tmp/menu.o"
cc -std=gnu11 -O3 -march=native -ffast-math -DX01_AIM_ONLY -fPIC -Itrain -c "$d/menu.c" -o "$tmp/aim.o"
```

```python
from menu import Menu
sampler = Menu(policy.lib)
# Exactly one call to the actor per decision. Keep a separate RNG per seat.
row, state, y, belief = proxy.step(obs, state)
raw, rng = sampler.raw(row, mask, rng)
# Only if the trigger fires:
key = (stream << 32) | (decision << 8) | (seat << 6)
choices, logp = sampler.build(row, mask, raw, key)
```

- `row` is a float32 K4 autoregressive actor decoder row (165 or 166 columns); the optional last value is never read. `mask` is uint8 or bool `[277]`. Tuples are int32 `[aim, buttons, hold]`. Outputs are `[4,3]`; entry 0 is raw. Float32 `logp` uses the **raw masked policy**: `log P(aim | buttons)`, `log P(buttons)`, `log P(hold)`, not the proposal probability.
- On unforced decisions, sample buttons, then conditioned aim, then hold, consuming three SplitMix64 draws even for singleton heads and on overrides. If raw is already sampled, don't sample again. A future live shim must preserve the existing forced-action bypass (advance recurrence, no raw draws or intervention). This helper targets R01 K=1, not a claim of bitwise parity with [bopl_agent.c](../../bopl_agent.c), which omits R01's half-step uniform offset.
- `stream` (uint32) is policy-local, `decision` is a 24-bit zero-based index, `seat` is 0 or 1. Do not pass world RNG state. Following [gate.c](../rank_next/gate.c), take three SplitMix64 outputs from `key+1`: discard the first, use the second for single-slot proposals, the third for Gumbel fill. Following [gate.py](../rank_next/gate.py), compact legal slot proposals in slot order, then permute via `default_rng([stream, decision, seat, 104])`. The compact C implementation reproduces just the four-word SeedSequence, PCG64 and length ≤3 shuffle used here (NumPy 2.4.6, `numpy/random/bit_generator.pyx`, `numpy/random/src/pcg64/pcg64.{c,h}`; requires unsigned 128-bit integers).
- Preserve R01's idle insertion, masked jump choice per slot and first-occurrence deduplication. When more choices are needed, enumerate legal tuples in buttons/hold/aim order, keep top 16 float Gumbel scores and pop using the original strict comparisons and swap order. Skip enumeration when direct proposals already fill four; no other operation observes that stream. Reject masks with fewer than 16 legal joint tuples, illegal raw actions and an idle proposal that would require a masked shortest hold. Do not silently substitute an action.

## Reproduce

From the repository root:

```sh
nice -n15 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  native/artifacts/rl/venv/bin/python -B train/research/rank_transfer/test_menu.py
```

[Test](test_menu.py): temporary audit build linked to hash-checked R01 `rank.so`, 142B EMA, D0, both seats of the first 64 decisions of each of the first two old [pilot](../rank_retest/pilot.json) games. Synthetic probes replace a cached root in the disposable handle and cover ties (including the top-16 cutoff), latch masks, sparse jumps, no abilities, forced longest holds, a single legal aim, and strided masks. Original `Handle.act` supplies the raw/RNG reference, `Gate.choose` stops just before ranking, and the audit recomputes log probabilities using native expansion and the original masked log-softmax. No rollouts. Inputs remained unchanged and poisoning the final value with NaN had no effect. An additional 4,096 independent permutations matched NumPy. `Menu.build` thread CPU p50/p95/p99 including Python: 46/76/94 μs across the mixed panel on 2026-12-12. This isn't live wall latency. No new scoring fixtures or holdouts used.

# Reset-only kit audit · 2026-12-12

**The large shift is how the two kits are paired, not the Random tile.** In a controlled sample of 131,072 training draws before scripted pins, 324 pairs (0.25%) had identical ordered kits, 1,900 (1.45%) had equal multisets, and only 516 (0.39%) had exactly one kit from the authored list. H01 assigns half the score to identical ordered authored mirrors. R01 assigns half the pairs to same-multiset authored games but scrambles the two orders separately. Neither mix estimates performance against free-choice humans. An order-sensitive policy can look different under these settings; this test measured no wins.

## What is sampled

- [Recipe](../renewable.sh), [binding](../../binding.c), [sampler](../../bopl_puffer.h) (`bopl_draw_config`, `bopl_pin_bot`, `bopl_pin_apply`): on 111 maps, **one** branch draw per duel. Target 30%: independently sample each seat's kit from [21 rows](../../../native/data/lineups-human-mix.txt) and shuffle its order; not weighted by replay frequency. Otherwise independently sample three slots per seat with replacement from `all` = 1–38 except 12,15. This is *not* two independent 30/70 branch draws. Base counts include accidental matches in the broad branch.
- 64 of 128 worlds are current-vs-current (128/192 learner rows); 64 have one learner vs a bank. Only 32 worlds have a scripted bank, and only on non-space maps with the share flip successful does the scripted seat replace its draw with `[2,4,14]`. Fixing the share at .25 or .90 gave 6,656 or 23,909 pins in 131,072 synthetic draws, respectively. These are equal draws per worker, **not** measured episodes, effective shares over the curriculum or decision-weighted exposure.
- **Seed overlap:** PufferLib `src/vecenv.h` sets `rng=index`; [binding.c](../../binding.c) XORs the seed, then `init` applies a common affine mix. `12631 XOR 12632 = 15`: worker `i` in one run sees the same base stream as worker `i XOR 15` in the other. All 128 × 1,024 synthetic `(world seed,map,six requested slots)` records matched exactly after that permutation. Parity swaps self-play and banked roles; side, pin, network, training, pool, termination and evaluation streams need not match. This is *not* duplicate training, but don't call the environment draws independent. For future replications use distinct `seed >> 7` blocks at 128 workers, e.g. pre-check disjoint sets `{seed ^ i for i in range(workers)}`. Preserve within-seed pairing across arms.

## What actually spawns

[Native spawn](../../../native/src/rollout/mod.rs) and the [full game](../../../game/Assets/Scripts/Assembly-CSharp/RandomAbility.cs) resolve each 1 to 2–38, **including** the two [partial abilities](../../../native/data/ability-coverage.json). [GameSessionHandler](../../../game/Assets/Scripts/Assembly-CSharp/GameSessionHandler.cs) and Rust both reroll the last slot once if every request was Random and none of the draws was offensive. There is no promise of a final offensive ability. The demo uses another catalog. The [bot picker](../../../bridge/RlAgentCatalog.cs) instead filters out 1 in `SetPool`; for this sidecar pool its `KitFor` random mode draws three of **35** concrete IDs with replacement, no authored branch. Human Random, bot random and training `all` are three different settings. Default native and modified bridge disable periodic spawners unless `BOPL_RL_ABILITY_SPAWNS=1`; all 124 map records have spawners. Explicitly set this flag in new runs rather than relying on inheritance. This is not evidence of retail parity.

| Schedule per arm, paired scenarios | Pairs | With 1 | Actual 12 / 15 slots | Same order | Same multiset |
|---|---:|---:|---:|---:|---:|
| H01 random | 2,976 | 430 | 9 / 13 | 0 | 1 |
| H01 mirror | 2,976 | 0 | 0 / 0 | 2,976 | 2,976 |
| R01 generalist | 124 | 0 | 0 / 0 | 24 | 124 |
| R01 stress | 124 | 6 | 1 / 0 | 0 | 0 |
| T01 external vs external | 4,464 | 0 | 0 / 0 | 248 | 1,488 |
| T01 external vs specialist kits | 8,928 | 0 | 0 / 0 | 0 | 0 |

H01 random fixes each seat's requested kit while swapping policies (including 24 pairs with 1 on both sides). R01 and T01 keep kits with policies; all six R01 tile pairs resolved identically by role across the swap. T01 deliberately reuses worlds; counts are not independent samples. Its four external triples appeared 117 times in 262,144 base draws (unordered), so they are outside the authored list, not guaranteed unseen. None of the 12 T01 specialist triples exactly matches an authored multiset either.

22/5,952 H01 pairs contain either partial ability. Even replacing **every** score there arbitrarily, keeping all other games and weights fixed, can move an arm's equal-weight score by at most 0.37 percentage points or a two-level main effect by 0.74 pp. This does **not** bound training effects, a full resampling, or other simulator discrepancies. Leave the frozen designs intact. For a new screen use `--loadout-pool all-1` plus the identical explicit 35-ID evaluation list if excluding partials. Track requested **and** realized ordered IDs; cross player-chosen asymmetric kits, sides and orders separately. Test actual all-Random and partials separately if targeting those formats.

## Reproduce

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
nice -n15 native/artifacts/rl/venv/bin/python -B train/research/kit_audit/check.py
```

[Counts](counts.json). No runs, actors, score files, policy actions or Unity launches. Checks H01 and T01 fixture hashes, regenerates R01 from public schedule code, and verifies the two simulation library paths match the H01 manifest. For every evaluation pair requesting tile 1, a D0 CPU research ABI reset checks the resolver against native slime slots and both v4/112 observation rows; also checks 124 off-schedule `[1,1,1]` vs `[1,1,1]` resets. `env.loadouts` reports **requests**, not observed IDs. Training checks compile [draw.c](draw.c) against the actual sampler using reconstructed recipe options; base counts use the separately validated resolver, not launches of the trainer. No estimate of human performance or runtime Unity equivalence.

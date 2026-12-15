# KS09 · Higher rates changed the training trajectory

All three jobs completed 28,000 updates. With the same starting weights, seed, assignments and learner budget, mixed completed **35,456 more games** at the higher rates than standard. Its mean logged KL increased from 0.000371 to 0.000484. Neither observation establishes stronger play. The [KC16 evaluation](KC16.md) tests that on fresh games with all three endpoints and their controls.

[Training and decision rules](KS09.md) · [Exposure by family and order, rate diagnostics and optimizer hashes](ks09_exposure.json)

## Training exposure

Each arm used 688,128,000 learner decisions, 1,376,256,000 physical steps and 2,064,384,000 padded steps. Seed 165047, BR01 broad 27579 founder, both opponent banks fixed at step zero with no swaps. One native policy per seat, both reacting at D0 repeat four. The count of completed games depends on episode length. Reconstructed only counts games that ended between observations of the worker at 128-decision boundaries.

| Job | Games | Witnessed | Reconstructed only | Minimum witnessed per row and seat | Dropped entity candidates / total |
|---|---:|---:|---:|---:|---:|
| Mixed | 1,185,937 | 1,053,700 | 132,237 | 1,337 | 1,328 / 1,375,356,861 |
| Ordinary | 671,072 | 636,066 | 35,006 | 818 | 112 / 894,940,231 |
| Standard | 1,150,481 | 1,027,740 | 122,741 | 1,287 | 1,817 / 1,383,271,127 |

All four set overflow counters were zero for each arm. The separate [entity counters](../../bopl_puffer.h#L537) recorded the drops above. The 840 metrics rows with environment telemetry reported no game errors. Each final metrics row omitted that telemetry.

| Job | Roll | Bow | Brawl | Other | Muon / AdamW | Mean KL | Mean clip fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 444,772 | 444,504 | 148,533 | 148,128 | 0.00003 / 0.000015 | 0.000484 | 0.322% |
| Ordinary | 0 | 0 | 0 | 671,072 | 0.00003 / 0.000015 | 0.000518 | 0.319% |
| Standard | 431,469 | 431,141 | 144,157 | 143,714 | 0.00002 / 0.00001 | 0.000371 | 0.238% |

The first four columns count completed games. Conservative Roll decision bounds overlap at 268,320,640–336,123,008 for mixed and 269,963,392–335,873,664 for standard. Rates are constant. Only the base rate has direct telemetry. KL and clip fraction average all 281 logs per job, including update one. [CleanRL's PPO implementation](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py#L251-L262) illustrates what these diagnostics measure. The [Faynt paper](https://arxiv.org/abs/2610.02144) and [release](https://x.com/coatol5/status/2110093868658205184) use a single checkpoint across characters in another game, with an action-delay difference in part of the evaluation. No human performance inference here.

## Closure

Dec 15 2026, 03:51:25–07:00:34 ET, release 2c4ef1af, invocation `82cfcd8ea1184e2c82ac570c20c613fd`. Both registered CPU checks and independent reviews matched 16,128,576 worker boundaries, 84,003 count records, six exposure matrices, logs, six checkpoint and sidecar pairs and the bank histories. Three distinct finite endpoints. All three optimizer files were finite with final scalar 56,000. The seal binds the paths. The exposure file records observed post-closure hashes. No separate device readback.

Run from the repository root with the artifact venv, one thread, CUDA hidden, TF32 off and no inherited BOPL variables.

```sh
k=train/research/kit_cycle
P=f91c42dffbf6183f59550260d310be2b3830a079a3d132cd2b09930ed69f7fc4
T=7331e2516c05459793052f5ed131bf751e6a534892a8a8bdedf90dc42ec34e83
python -B "$k/ks09.py" verify "$P" "$T"
python -B "$k/ks09_counts.py" "$P" "$T" | cmp - "$k/ks09_exposure.json"
```

- Allocation SHA-256 `3139478a99f83cdeaaef5ce2cf1099331def1b9daa9314b13d6cc0257690f862`
- Exposure SHA-256 `75d3e5ea5912dd982b390b87d3359e886f869a6dba7f20b4dbb1bccbae7ab348`

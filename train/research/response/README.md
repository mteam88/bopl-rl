# Response01: can a fresh specialist exploit the frozen generalist?

This is a training protocol, not a test of human strength or a deployable generalist. Choose **one** of `close-brawl` and `magnet-pull` before training, freeze its `check` digest externally, and run both seeds. Do not pick the better seed. A change to code, trainer inputs or the seed tables changes that digest. Nothing launches on import, check, verify or test.

## Fixed intervention

- Fresh optimizer per seed, same 142B EMA **weights** as learner initialization and frozen opponent. Both play D0 (zero artificial observation delay), legacy 256/16/5 action heads, repeat 4, v4 h512 writer 112. The parent's old delay is not inherited: `train.py` saves a step-zero snapshot under the new learner config and loads both banks from that file. `DelayBackend` installs 0 from its sidecar; the native ring's capacity/default remains 9. No W4 weights, training against a changing student, EMA selection, scripting, rating or in-run evaluation.
- The learner gets the four **ordered** kits in the chosen `teacher_screen/pins.json` family, 64 rows each. Each of 256 rows includes an opponent triple drawn from 35 concrete IDs (2–38 except 12,15), with repeated abilities allowed but duplicate unordered triples rejected across both seeds. Native `--loadout-set --loadout-learner-first` draws a row with replacement per episode and randomizes learner seat. Exact table balance is not exact episode balance. Each learner kit sees a finite subset of opponents; held-out evaluation must check transfer, not memorize those pairs.
- Two distinct seeds (12881, 13137) with disjoint initial 192-worker XOR streams and disjoint initial side-stream states under `binding.c`. This does **not** promise no future RNG overlap or independent observations within a seed. The two runs vary the training tables as well as the seeds.
- Rust, training-111, 240 warmup ticks, 10800 episode cap, one life (`stocks=0`), no periodic ability spawns. Same low-rate Muon/AdamW, entropy and offense-kill objective as the zero-delay continuation recipe. The reward is not the success metric.
- `--historical-every 1`: 192 learner vs 192 frozen physical rows, 4 buffers, 48 learner and 24 live rows per bank per buffer, 576 padded native rows overall. `--opponents self` disables league entries, **not** the historical banks. Min-games, timeout and snapshot thresholds exceed the budget; no opponent changes allowed. Each seed: 10,000 updates × 24,576 learner decisions (192 × 128); 2 minibatches of 12,288 per update, one pass. Totals: **245,760,000 learner**, 491,520,000 physical and 737,280,000 padded decisions. Only the final raw checkpoint is eligible.

## Commands from repo root

```bash
py=native/artifacts/rl/venv/bin/python
script=train/research/response/run.py
family=close-brawl  # or magnet-pull; choose one for both seeds
CUDA_VISIBLE_DEVICES='' "$py" -B "$script" check --family "$family"
# Record the above SHA256 before launching. Do not regenerate it at job time.
# With pin set to the recorded value, for seed=12881 then seed=13137:
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 "$py" -B "$script" run --family "$family" --seed "$seed" --pin "$pin"
CUDA_VISIBLE_DEVICES='' "$py" -B "$script" verify --family "$family" --seed "$seed"
# Offline tests: no CUDA binding, simulation or real training; native calls mocked.
nice -n15 env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$py" -B train/research/response/test_run.py -v
```

`run` takes the shared research GPU lock, requires idle GPU 0 (>7600 MiB free), >20 GiB disk and no `PAUSE` in `native/artifacts/rl/` or its `response01`, `horizon01`, `teacher_screen01`, `defense01` directories. It launches **one** seed, watches progress, and aborts on pause, low disk, 10 minutes without progress or a two-hour wall limit. The first reservation binds this output root to one plan. Failed or partial directories are retained, not resumed or overwritten. No receipt means no eligible model. `verify` rechecks pinned inputs, both weight/sidecar pairs, config, 101 metric rows, final counters, map coverage, bank/ledger consistency and receipt hashes. The checkpoint is `native/artifacts/rl/response01/{family}_{seed}/train/checkpoints/policy-491520000.bin`.

Before using any endpoint, separately freeze an evaluation schedule and decision rule: same kits for the unadapted 142B control, matched scenarios, both seats, unseen opponent triples (exclude the union of both training tables up to permutation), distinguish original vs permuted learner slot order, and report outcomes including draws, timeout/stalling and both seeds. Keep development results separate from human/live validation. Neither a training win rate nor a successful `verify` is evidence of human-level or generalist strength.

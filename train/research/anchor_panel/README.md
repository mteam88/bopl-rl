# Historical development panel

This is a **simulator development comparison**, not an unseen league, a human benchmark, or a claim of live equivalence. It fixes the test conditions before seeing candidate results. Building it never opens a game or loads candidate weights.

## Reproduce from the repository root (CPU only)

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=native/artifacts/rl/venv/bin/python D=train/research/anchor_panel
"$P" -B "$D/fixture.py" | diff -u "$D/frozen.json" -
"$P" -B "$D/test_fixture.py" -v
```

Tests read native ABI constants, deserialize historical actors on CPU without a forward pass, and inspect every task. [frozen.json](frozen.json) pins the evaluator, binaries, data, historical weights and sidecars, library versions, and schedule digests. A difference invalidates this fixture; don't overwrite it to resume an existing trial.

```python
from train.research.anchor_panel import fixture as f
pins = f.verify()  # once per batch, again on resume
for name, path, kw in f.cells(16403):
    opponent, scenario = name.split('_', 1)
    identity = pins['opponents'][opponent]
    tapes = pins['cells'][f'16403/{name}']
    expected_rows = f.schedule(kw)
    # Future runner only: f.gpu.evaluate_matchup(str(candidate), str(path),
    #                                          games_out=unique_jsonl_path, **kw)
```

A is always the candidate. Match its training seed to one of `16403, 16659, 16915, 17171, 17427, 17683`. For each seed: three opponents × four scenarios × 124 maps × two seats = **2,976 games** (17,856 across six seeds per recipe). Each cell uses 248 slots, one leg per slot; don't shrink batches. Both seats share the world and kits stay with policies. Each cell has different world and policy sampler seeds. Reuse the identical fixtures across recipes, not across training seeds.

| Scenario | One draw per map per opponent per seed |
|---|---|
| `iid` | Both independently sample three of 35 concrete abilities with replacement (IDs 2–38 except 12 and 15). No Random token. |
| `same` | Same multiset from the 21 authored human-mix triples, each used five or six times; independently shuffled orders may coincide. |
| `external_a` | A gets a shuffled [Steam example](../transfer_panel/README.md), 31 maps each; B gets an independent concrete random kit. |
| `external_b` | Exchange the same ordered kits by map, not pair index; new world and sampler seeds. |

These four examples are possible in random training, not estimates of player frequencies. Compare recipes on paired map/seat blocks and report training seeds separately. Treat asymmetric ownership as two roles of one scenario when weighting the three scenario families equally. Keep W/L/D, timeouts, late games (≥6,960 ticks), late-as-draw sensitivity and engagement; do not discard stalls. Freeze the scoring and selection rule separately before running.

## Compatibility and receipts

* Historical B2 is a scratch self-play model. `le1` is from a league with incomplete opponent provenance; `opt2` is the last retained body EMA (22.5B learner steps, not the filename's 30B), and an earlier EMA initialized later specialists. These are not independent replicates. All three were trained at delay 9; the panel explicitly overrides **both** players to delay 0. This changes the historical opponents' input distribution.
* All are h256 v4, 4,812 features, legacy action flags 0. The current evaluator's 4,836 stride accommodates them via the legacy feature prefix. B2 and opt2 use writer 48, AR aim and FFN 512. `le1` uses writer **0** (valid, not missing), non-AR aim and no FFN. Preserve per-seat flags and writers on swaps. The tests exercise A writer 112 with flags 0 and 5, not real mixed-width inference. Require separate non-scoring runtime preflight for each pairing.
* Before loading the runtime, pin `BOPL_RL_BACKEND=rust`, `BOPL_RL_FORM_BODY=1`, `BOPL_RL_ABILITY_SPAWNS=0`, `BOPL_RL_GAME` and `BOPL_GPU_EVAL_LIB` to the manifest's matching libraries and `BOPL_RL_BOOTSTRAP` to `native/fixtures/movement.rep`. Disable TF32/autocast; `use_bf16=False` alone isn't that guarantee. Do not pass cached actors unless path, digest, precision and options match. Expect warmup 240, stocks 0, repeat 4, cap 10,800 and temperatures 1.
* Key the receipt by **recipe, training seed and full cell name**. Pin manifest and runner hashes, both weight and sidecar hashes, resolved paths, environment, schedule digest and sampler seeds. Verify returned summary delays `(0, 0)` and count 248. Verify JSONL in order against every `f.schedule(kw)` field plus `seed_base` and absolute `a`/`b` paths; display names are ambiguous. Reject invalid outcomes, partial or duplicate cells and checksum mismatches. Preserve the original rows and their hash. `f.identify()` is for the historical roster, not a candidate validator.

### CPU runtime check, December 12

Before H01 scoring, `horizon.panel.preflight` on the two archived `renew_ab/{direct,legacy}_12401/checkpoints/policy-032768000.bin` actors × these three opponents, bases 95600000 + 1000×index (direct first, opponents in fixture order), CPU FP32, 2 pairs, 4 slots, 256 ticks, 1 thread, D0: 3,072 actor rows, exact masks, zero maximum measured absolute error in sampler logits and recurrent updates against the reference path. The initial diagnostic assumed the wrong candidate FFN width; the actual model has 512, not 1024. Not a GPU preflight, match result, comparison with live masks or statement about human play.

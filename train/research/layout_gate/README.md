# Strided FP32 evaluation gate (new panels only)

```python
from layout_gate import gate as lg
# h = horizon.panel; pin every path in lg.SOURCES in the new panel manifest.
actors = {k: lg.load(h.gpu, path) for k, path in paths.items()}
record = lg.preflight(h, actors[left], actors[right], base)
lg.validate(record, left_id, right_id, base)  # each id = [weight_sha256, metadata_sha256]
# Use the same actors for scoring after ALL pilots pass:
result = h.gpu.evaluate_matchup(str(paths[left]), str(paths[right]),
    pa_loaded=actors[left], pb_loaded=actors[right], games_out=path, **kw)
```

Keep panel identity, action flags, ablation, device, startup, seed allocation, input drift and resource checks. Validate every record again on reconstruction. Mx self-pairs are supported. Do not substitute legacy `parse_participant` in scoring or retrofit B01.

## Contract

- Add `train/research` to `sys.path` like the panel scripts. Pin the original evaluator, `layout.py`, `policy_v4.py`, `horizon/panel.py`, the simulator, checkpoint and sidecar hashes as usual **in addition** to `lg.SOURCES` (includes the shared `history_gap/parity.py` layout helper). Set `torch.set_float32_matmul_precision('highest')` before `load`. The defaults are CUDA, FP32, no TF32 or autocast; `device='cpu'` is for synthetic tests and produces incompatible receipts.
- The loader copies the Fast actor and changes every pretransposed GEMM weight, including set matrices and the Fourier projection, to a transpose view of contiguous original-order storage, without changing values. It neither replaces global actor classes nor alters the simulator, action semantics, trainer, deployment shim, old panel scripts or old receipts. This **changes the numerical scoring implementation**, so declare a new protocol and pin before running. Never relabel a failed legacy preflight as a pass.
- Preflight uses the H01 random fixture at the caller's seed, 124 pairs, 248 slots, 256 ticks max, unit temperatures, no artificial delay. It discards outcomes and writes no game files. Each seat independently advances `PolicyV4` from zero on the same observations. Every full-slot call requires finite, exactly equal previous state, actor GEMM output (all button-conditioned raw blocks), pre-mask sampler logits (including masked bins for the sampled button), and new state; the actual sampler's boolean masks must match the native nonzero mask exactly. A separate critic is not part of actor parity. No tolerance or score-based exception. There are two independent carries even when the same actor plays both sides. One game per slot means no mid-fixture reassignment. If recycling is ever enabled, forward explicit reset masks to the reference before use.
- The tap forwards the actual sampler exactly once per head. Its patches are scoped to one call and restored before returning. Do not run other Torch evaluator calls concurrently in this process. No taps during scoring. `rows` counts **both** seats including inactive trailing lanes; it is not an independent sample count. `steps_per_seat` counts full forward calls. A failure aborts the panel before scoring. No claim about full-length trajectories, native C equivalence, mixed-precision rollout or learning, or human strength.
- All 16 button choices are forced across lanes in synthetic tests. The pilot compares every raw coefficient but only decodes the actually sampled block per row. To audit every conditional decoder path on real inputs in a future experiment, predeclare a separate fixed-input canary: hold prior states fixed, force each button in turn through Fast's actual gather and Fourier path without consuming RNG, compare with `game_logits` for that button at the same batch shape, and never feed forced choices into the game. An FP64 sensitivity reference would need its own error criterion; it is not the equality oracle here.

## CPU-only test

From the repo root:

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    native/artifacts/rl/venv/bin/python -B -m unittest -v train.research.layout_gate.test_gate
```

Synthetic weights, observations and masks; no native library or real checkpoints. Exercises both critic layouts, attention, two recurrent layers, all button choices, exact sampler stream preservation, self-pairs, tampered receipts and rejection of corrupted masked bins, unsampled coefficients, hidden values, inputs and masks.

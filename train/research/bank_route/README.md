# Frozen-bank routing smoke

This checks that changing a **packed** actor tensor in bank 3 changes that bank's applied aim, and that reloading the original restores behavior. Not a strength test. No training seed or human games used.

CPU tests (no GPU required):

```sh
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n15 taskset -c 9 native/artifacts/rl/venv/bin/python -B -m unittest discover -s train/research/bank_route -v
```

**Only on an idle, reserved local GPU**, after `exposure/build_private.py` has built the disposable binding:

```sh
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 native/artifacts/rl/venv/bin/python -B train/research/bank_route/route.py --gpu native/artifacts/rl/bank-route-01
```

Requires a new directory, matching build receipt, and nonblocking `research-gpu.lock` inherited by each worker. Four fresh processes (240 s cap each), each using the D01 plain bootstrap, seed 57371, D0 both seats, repeat 4. Normal CUDA graph setup includes native warmup with rollback **before** loading A. The Python training call is blocked. Each worker deliberately exits the temporary trainer after one rollout, closes it and removes the temporary run. Only `route.json` marks success; logs and `.npz` evidence remain for diagnosis.

- A = pinned 142B. B = temporary copy differing **only** in the sign bits of its 144 aim projection rows. A full checkpoint swap could succeed via directly read embeddings despite stale packed tensors. Only raw native reloads are used after bootstrap; no D9 metadata or pin changes. All four FP32 banks are read back at each barrier.
- Each letter of AAA, AAB, ABA, ABB loads bank 3. First two calls force repacking with `bopl_chain_rows` on scratch; those logits are discarded. Since that also steps recurrent state, this diagnostic alone sets `reset_state=True` at creation so `rollouts_start_impl` zeros every group's state before the sole real rollout. The last letter tests the actual rollout repack path. We don't rewind or assume convergence of diverged trajectories.
- `bopl_policy_rows` exposes only buffer 0 learner observations, **not** sampled frozen logits/actions. Hash every such row; read applied enemy aim and held buttons in the next critic-only block (`bopl4_privileged`), not the recomputed learner decoder. Require identical starting deals/routing and first observations, byte-exact restoration (AAA=ABA), positive replication (AAB=ABB), unchanged 44 control rows throughout, and unchanged other games' barrier metadata across all buffers. Demand a changed enemy aim on the first diverging observation in ≥3/4 switched games, with equal prior observations, own action, foe buttons and latch, before any reset. The last decision has no successor observation and cannot count.
- Same seed and fresh processes are a hypothesis, not proof of RNG equality. Nondeterminism fails this gate; inspect the first mismatch instead of relaxing equality. A pass does not prove exact packed bytes, every layer, routing between identical A copies, other buffers' action histories, or production recurrent carry across rollouts.

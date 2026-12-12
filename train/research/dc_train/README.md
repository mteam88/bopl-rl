# DC01 · broad learner-kit training control (CPU proposal only)

**Not a launch, reservation, panel or result.** [Design and stop rules](../proposals/D0_CONTROL.md). Retire if D01 does not independently verify and advance. No D01 outcome files are consulted by this check.

```bash
# repo root
cpu() { taskset -c 7 nice -n19 env CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  native/artifacts/rl/venv/bin/python -B "$@"; }
cpu train/research/dc_train/plan.py check
cpu train/research/dc_train/test_plan.py -v
```

[Planner](plan.py) reconstructs the repaired [response recipe](../response_debug/README.md) `6ec71125479362a4cd84f1b22ac1ddb37da0f4c94dd01408a2c44cf734c4a910` (not the gate pin). It reuses [the parser, build check, parent identity, style compiler and CLI](../response/run.py), with `_C` stubbed only for the Python import. The only proposed argv changes are output and lineup paths. The proposed training environment, **not** the checker environment, specifies the private FP32 binding and `BOPL_GPU_SPLIT=0`. Canonical proposal SHA-256 `9ac067c066086d6197d0babd2e8c7fb47d7c9781e82003720ebb0479a802734e` binds both tables by hash, the recipes, source and tests; it is not a gate or approval.

| Seed | SHA-256 of proposed lineup file | Distinct ordered learner kits | Rows with a repeated learner ID | Original four ordered kits retained by chance |
|---|---|---:|---:|---:|
| 12881 | `836287ea44fbea752f5761d35f39d78bacc8743c61699757649aac0b50043c83` | 256 | 22 | 0 |
| 13137 | `11e62cbd9850eb0f04c9f3a6dc82ea607d8ab84f46b4a6fcbcb3c2d84130f6d7` | 253 | 26 | 1 |

Each table covers all 35 concrete IDs and preserves every ordered defender in its original row. There are 512 distinct unordered defenders. **This is uniform sampling of table rows, not fresh random kits per episode.** No attempt to match realized play lengths, episode counts or trajectories. Per seed: 192 historical workers × 128 steps × 10,000 updates = 245,760,000 learner decisions, 491,520,000 physical, 737,280,000 padded. Last raw only; restart optimizer from identical 142B parent weights, freeze both banks at step zero. No action changes; both seats D0, not a D9 control.

## What the identical binary can establish

- `nm -D --defined-only` on the pinned private extension confirms `bopl_vec_layout`, `bopl_vec_kits`, `bopl_vec_pins`, `bopl_vec_counters` and `bopl_vec_host`. [bank_kits.read](../../bank_kits.py#L162) exposes current **configuration**, not actor inputs. At each quiescent boundary check ordered physical IDs for both seats together, learner side, map, bank, no pins/scripts, row permutation and decision counters. No binary change needed. [D01 receipts](../response/run.py#L279) lack these snapshots; aggregate matches and file hashes cannot retroactively verify them.
- [BoundaryAudit](deals.py) takes verified rows/maps and copied snapshots. Feed `.observe(*bank_kits.read(...), counts)` once immediately after the post-routing reset and once per **collected** rollout with the matching raw `counters.snapshot`. Deduplicate setup calls, not rollouts. [Overlap](../../train.py#L1807) means collection and optimizer bookkeeping differ. Only `.finish()` after 10,000 rollouts. No hook installed here.
- The absolute reset ordinal should be two at step zero: identity reset in `create_pufferl`, then [post-permutation reset](../../binding.c#L277). [Spare](../../bopl_puffer.h#L1865) prefetch consumes the following draw early but activation stays ordered. Fail on mismatch; do not fit offsets. Reconstruct main and side streams from worker index and seed, check every sampled configuration and cumulative completed-map counts. [CPU fixture](draw.c) compared 49,152 synthetic draws (2 seeds × 192 workers × 128) with the real `bopl_draw_config` source, including spare side selection. This tests the sampler with manually constructed options, **not** vector lifecycle or the loaded binary.
- `.finish()` separates completed episodes whose configs were directly witnessed from those wholly between boundaries (reconstruction only), by table row × learner seat. Exclude discarded setup and still-open final deals. The observed subset is duration-biased. Neither column is decision-weighted exposure, proof of a world seed, or proof of policy consumption.
- At setup only, `.check_setup_slots(host_slots)` can cross-check ordered equipped IDs and ownership on both active dense host rows using the [host mirror](../../check_routing.py#L62), slicing `[:, V4_SLOT_OFFSET:V4_ENTITY_OFFSET].reshape(576,24,18)` immediately after reset. **Do not extrapolate** to packed steps: [mode 4 bypasses the host writer](../../bopl_puffer.h#L612). `bopl_policy_rows` reads only buffer zero's learner prefix and performs an extra forward. These checks cannot directly verify every delivered decision on either arm. If that is required, instrument and rerun both arms under a new protocol.

Before any launch: independent advancement check, separate signed-off study pin including fixtures, equivalent guard/receipt checks (the original `check_init` hardcodes specialist rows), and off-panel validation of reset lifecycle, timing and actor parity. Verify D0 runtime headers and bank delay `[1,1]` (ticks plus one; `0` inherits the 9-tick capacity), action flags, writers and actual bank weights separately. Preserve raw boundary evidence for offline replay. A new Python audit can affect wall time even on identical binaries; do not silently change a historical arm or claim contemporaneous randomization.

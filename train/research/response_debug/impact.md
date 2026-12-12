# Batched FP32 rollout: exposure audit (2026-12-12, pre-repair 5d107960)

**Quarantine the single aborted D01 invocation, not all FP32 checkpoints or earlier controls.** CPU-only inspection of source, plans, stored model identity and startup headers; no open-study outcomes or GPU probes. Paths below use `A=native/artifacts/rl`, `R=train/research`.

## Why the runtime header matters

In `train/bopl_rollout.cu:1166–1193,1227–28,866–903`, an enabled batched forward defaults to TF32 on, rollout BF16 off. Only `tf32=0, bf16=0` selects the dense FP32 transpose. The old v3 and v4 planners (`:1246–48`, `train/bopl_rollout_v4.cu:884–894,951–962`) reserve the larger of the two *compressed* fragment counts (`:298–302`), not the dense `K × ldt` floats. D01's 512×512 FFN needs 262,144 floats; it gets 163,840. This can overwrite memory before the first update regardless of row count, split or graph settings; it does not by itself prove the cause of every hang. `BOPL_BATCHED_FWD=0` or a planner fallback bypasses this allocation. `BOPL_TRAIN_BF16` controls separate cuBLAS math (`train/pufferlib-bopl.patch:540–550`); `NVIDIA_TF32_OVERRIDE` does not select these handwritten kernels. Even the v4 FP32 GEMM mode still uses BF16 set packs.

## Recorded local CUDA trainer paths

First `bopl batched rollout forward: … groups` header per `*.log` under `A` (excluding `response_debug01`). All H=512. Rows are live/total per buffer.

| Study and log stems | Groups; rows | tf32, bf16 | Disposition for this defect |
|---|---|---|---|
| `zero_ab/{base0,base9,shared0}_{12201,12202}` + `default0.init,default0,smoke` | 5; 64/112 | 1, 0 | Not exposed, including 9-tick control |
| `renew_ab/{direct,legacy,slot}_{12401,12402}` | 5; 64/112 | 1, 0 | Not exposed |
| `horizon01/{direct,directlong,legacy,long}_{12631,12632}` + `horizon01-abort-3814411/legacy_12632` | 5; 64/112 | 1, 0 | Not exposed |
| `defense01-abort-9589/response01/close-brawl_12881/train` | 3; 96/144 | 0, 0 | Exposed; one attempt, archived copy identical |

The `response01/plan.json` environment sets `BOPL_TF32`, `BOPL_ROLLOUT_BF16`, `BOPL_TRAIN_BF16`, `NVIDIA_TF32_OVERRIDE` to `0` with batched forward defaulting on. The D01 recipe uses 192 workers, 2 banks, 4 buffers, historical every 1, delay 0 (`R/response/run.py:34–46,100–119,380–384`).

**142B EMA: likely TF32 for final elastic phase, not verified.** Local binary SHA-256 `b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e` matches `A/v5_h512_142b/v5-142b-ema.bin.json`. Its `precision=float32` describes storage, not rollout; no runtime precision flags. The 16,005,464,064 learner steps fit `A/scale_v5_h512_200usd_r2_anneal2.log:87,108` (636 rounds, 8 workers of w=512), but no retained per-worker precision header there. The sidecar's w=256 is not a contradiction: the coordinator copies initialization metadata and updates selected fields (`cloud/modal_bopl.py:2600–2608`, `train/elastic_sync.py:166–177,310–312`). Current worker code sets both BF16 flags off, not `BOPL_TF32`, and captures stdout/stderr (`cloud/modal_bopl.py:2729–2735,2790–2799`). Defaults are not proof of the exact deployed environment or earlier ancestry. No basis here to discard the parent.

The original log and its preserved copy share SHA-256 `ea610efc81d91b0a06ef5b9f9ad6eda02a7177e629de97907f233f32d9cea0ea`. One invocation, `00d30a3a3d624c5ab39e71ad6a2ec807`, no training metrics.

## Before restarting

- `R/deshape/trial.py:37,63–83,338` (J01) copies H01-style argv **but D01 precision**, so all training arms including controls would be at risk on the old binary. Do not silently substitute old TF32 controls.
- `R/exposure/preflight.py:19`, `R/bank_route/route.py:197`, and `R/mirror_train/trial.py:34–36,65` (Mx01, including canary) inherit D01 flags and force batched on, split 32. The private `exposure/build_private.py` readback patch alone is not the repair. Rebuild both dependency trees, verify the selected binary, check bootstrap memory safety and forward parity vs the per-bank chain, then restart D01 from the original parent with fresh outputs and a new frozen manifest. Keep FP32 GEMMs and zero delay; changing precision changes the recipe.
- After repair revalidate D01 pins in `mirror_train/trial.py`, `deshape/trial.py`, `response_transfer/transfer.py` and `kit_transfer/kit_transfer.py` before advancing. The last two are downstream evaluation, not new training exposures.
- Native CPU/live `train/bopl_agent.c` → `policy_eval.c` and standalone CUDA `eval/gpu_eval.py:164–201,348–368` (`FastV4Actor`, including FP32 teacher/H01/defense/mirror panels) do **not** invoke this planner. Independent evaluation cannot rehabilitate a checkpoint produced by corrupted training.

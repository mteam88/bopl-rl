# D01 student exposure · CPU preflight only

This is a **candidate implementation, not a run, launch approval or GPU validation**. First reproduce the [response gate](../defense/README.md), review the teacher and transfer evidence and decide whether to fund the [paired test](../defense/SCORING.md). The 24 full-length configurations here resolve without creating a device trainer. No student launcher.

- `recipe.py`: 8 seed blocks × plain (`ordinary` in scoring), S3, W4 Close Brawl. Warm start at the same 142B EMA, fresh optimizer. 128 worlds × 128 decisions: 64 current-v-current, 48 against the frozen initialization, 16 against the intervention. Per update 24,576 learner rows, 32,768 physical player decisions; 57,344 native rows including padding. A student would see 393,216,000 learner decisions (16,000 updates); 32,768,000 are against the intervention. Total cost **9,437,184,000** learner decisions before evaluation. The ordinary intervention is the frozen initialization with ordinary kits; S3 and W4 differ in weights, not the four ordered teacher kits. All-1 draws with replacement, no forced mirrors. A share of learner decisions is **not** a share of resets, activations or kills.
- `registry_pair.py`: verify source and lineage, stage private copies with zero-delay overrides, mock the ordinary bank scheduling path. Its alignment lag is why `preload.py` replaces the fourth bank **before** the first post-routing reset. Import the real trainer before this helper in a device process. Never use `registry_pair.t` for training.
- `build_private.py`: once only, copies dependencies to `exposure01-fp32-build`, applies [weights.patch](../response_debug/weights.patch) to both private rollout sources and `readback.patch` to the generated PufferLib overlay. The installed binding and old `exposure01-build` are unchanged. The old binding is unsafe for batched FP32 rollout; see [impact](../response_debug/impact.md). Fail on CUDA upload, synchronization or download errors. `preflight.py` checks the receipt and compares Python/config runtime copies with their pinned sources (local Bopl config overrides upstream), then uses the real parser, private extension, host installers and configuration validation. It intercepts the initial config write *before* trainer creation; mocked torch initialization. It checks the exact argv and matched configs, including all bank hashes. On 2026-12-12 the repaired build receipt was `cb5c18aabc78437e35b37388d3ecbbae8b6bc54c95ae48570cc80e7765839991` (74 runtime files, 24 CPU-resolved configs). Tests replay both patches independently and compare the resulting sources with the receipt. The CPU plan digest also covers launcher code; a build receipt is **not** a study freeze or device validation.
- `preload.py`: require exact bank parameters (FP32 aliased storage read back after each load and again at final update), no swaps and no pool redraws. At the initial reset and each rollout barrier check clock, action and writer overrides, kit tables, routes, counts and dealt teacher kits. Native bank delay `1` means **zero** ticks; `0` would inherit the nine-tick fallback. No added delay on either seat, repeat four. These checks do not witness transient intra-rollout resets or packed actor caches. Require a separate [packed-aim canary](../bank_route/README.md) before considering device training.

From repo root, with the existing private build and RL artifacts:

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
D=train/research/exposure A=native/artifacts/rl
export PYTHONPATH="$PWD/$A/exposure01-fp32-build/dependency"
py() { nice -n19 taskset -c 5,6 "$A/venv/bin/python" -B "$@"; }
py "$D/build_private.py" --verify
py "$D/preflight.py"
py -m unittest discover -s "$D" -v
py -m unittest discover -s train/research/bank_route -v
```

If building on a different host, first inspect the private build script, CPU affinity and `sm_120` target. Building without `--verify` refuses an existing directory. A new build needs an independently reviewed receipt, not an automatic hash refresh. Before any launch, pin the clean process environment and actual commands, resolve config again, require a reserved GPU and run a bounded disposable device test. Verify terminal metadata, weights, status, logs, finite metrics and exposure receipt independently. The final config includes the step-zero evaluation baseline identity which is absent from the initial config. No resume or cherry-picking students.

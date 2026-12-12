# Mx01 import repair — prospective, not device-tested

Invocation `0855d202ea194efab8bfd069675b2ef5` (2026-12-12): the coordinator reported `AttributeError: module 'preflight' has no attribute 'check_build'` at `bank_route/route.py:189`, before a route directory or device worker. No study output was opened to establish this. The original route prepends `eval/` before `research/exposure/`; the bare import in `main()` therefore resolves `eval/preflight.py`, an unrelated game diagnostic. The earlier offline freeze used `mirror_train/engine.py` which resolves the right module first. Both filenames were pinned; their runtime identity was not tested in the route supervisor. The failing call precedes lock acquisition, directory creation and worker dispatch. The top-level trainer creates its own stage directory only after route verification.

## Narrow delta

- No frozen files changed. [route.py](route.py) loads and checks the exposure modules *before* importing the original route logic, and checks the eval layout identity. The route module’s runtime `__file__` points to the private launcher after its normal root calculation. This affects only argv[0], the worker re-exec path and the script digest in the receipt and verifier. The frozen `bank_route/route.py` SHA-256 is `2a56680db8f7c55f5441fd3ed383e5ea8272fe34d631a3d980c95575e15db9aa`; the private launcher SHA-256 is `9dba9a6cdbb396a23981f90d64a60f00f18a16b270b1a8c3a633bec0bc920664`. The verifier rejects the original script hash, not just bad traces.
- [run.py](run.py) redirects only the exact diagnostic command and its CPU route verifier. No other subprocess command changes. Original training plan must hash to `df7f9cec62f0dd22eed5e389f50f4c9bb7a1249cffa62115d20e339c7dc51637`; only a `route_bootstrap` mapping adds the two private executable hashes. Substituting the original trainer digest back into the panel must recover `ca9bfc70a2ba187b127d4b2753f883bffde14fd9beb6dd8cb4124cb80f8fac3f`. Seeds, allocation, sampler, D0, opponent and checkpoint contract, gates, device build, locks, clocks and scoring are unchanged. The original scripts by themselves will not verify this allocation.
- Prospective trainer: `c1346258da6f5c80c06a0eb6b252c94cce66c79dd78667e73f990444ca7c404c`
- Prospective panel: `cb1b266d74c32435266d5b9e6476234fbab53f47b22fad7d77b247e1ec615af2`

## CPU reproduction from repo root, RL venv, no inherited BOPL overrides

```sh
P=native/artifacts/rl/venv/bin/python
D=train/research/mirror_debug
export CUDA_VISIBLE_DEVICES="" NVIDIA_TF32_OVERRIDE=0 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
taskset -c 7 nice -n19 "$P" -B -m unittest discover -s "$D" -v
taskset -c 7 nice -n19 "$P" -B "$D/run.py" train check
taskset -c 7 nice -n19 "$P" -B "$D/run.py" panel check
```

Five CPU regressions passed: fresh-process collision, repaired binding and real seed-57371 plain config with native creation forbidden, exact command redirection, synthetic route proof through the private CPU verifier with stale launcher negative control, and training plan delta/drift rejection. Both CPU checks reproduced the above prospective digests. This does not exercise native routing, graph execution, actual rollout traces, training or panel games.

**No automatic retry.** First independently review and freeze both new digests, confirm the original failure left no partial route/canary output, then apply every release gate in [the study](../mirror_panel/README.md). Substitute `"$D/run.py" train` for the training CLI and `"$D/run.py" panel` for the panel CLI throughout, including all CPU verification calls. Never launch route.py separately or adopt a partial directory. Inspect the positive batched V4 startup header and actor motion independently; a clean regex or modified whole checkpoint does not establish either.

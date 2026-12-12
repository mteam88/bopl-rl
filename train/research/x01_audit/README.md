# X01 · no transfer from ridge to match play

The [frozen trial](../rank_transfer/PLAN.md) **failed**. In 496 paired scenarios per arm (124 maps × two tracks × both seats), score was 45.77% raw, 33.87% ridge, 32.56% random overrides. Ridge − raw was −11.90 pp [−16.73, −7.26]; random − raw −13.21 [−18.45, −7.86]; ridge − random +1.31 [−3.23, +5.75]. Family-adjusted paired map bootstrap from the [original verifier](report.json). The loss vs raw survived scoring late games as draws (−10.28 pp) and appeared on both tracks. Kept all 24 games with overflow. Neither intervention advances.

The [label audit](labels.json) helps distinguish failure of the teacher from failure to predict its choice. On 2,103 retained validation menus over eight maps, the cross-scored teacher beat raw on all eight (+.007312 per raw decision); the ridge lost on all eight (−.007000), despite a positive training contrast (+.004088). Compared with uniform nonraw *at each selector's own override times*, the contrasts were +.009704 and −.000464. Only 107 menus offered a different ready ID from an already targeted ID by the [proxy](../label_audit/README.md); 1,447 offered a ready single from none. Neither the proxy nor local shadow return measures actual casts or match score.

Despite the word q32 in the original plan, the executable used the training Rust library `26d86e6a…`, FORM_BODY on, D0; see the pre-outcome correction in [STATUS](../../../STATUS.md). Not a live test. From repo root, on the original host:

```sh
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=native/artifacts/rl/venv/bin/python d=native/artifacts/rl/rank_transfer01
"$p" -B train/research/rank_transfer/verify.py "$d" --pin ceb55aff808480dbc7bedcd06d82fcc61d363f65ad93156092a4ce62c1f04239
"$p" -B train/research/label_audit/audit.py "$d"
"$p" -B train/research/x01_audit/audit.py
```

The last check independently regenerates assignments, random choices, seat/kit order, scores, contrasts and gates without importing project code. Numeric rather than shuffled map order indexes the same random bootstrap draws, so finite-resample bounds differ slightly (ridge − raw [−16.83, −7.16]); estimates and decisions match. It does not independently replay inference.

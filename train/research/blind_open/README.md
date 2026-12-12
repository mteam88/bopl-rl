# Blind opening judge (prototype)

Can a fixed, nonreactive input sequence beat the frozen 142B EMA on a disclosed start distribution? This is a **simulator exploitability probe**, not a human benchmark. It uses the existing q32 evaluator and sampled pre-action policy (`k=1`, no search), not a player build, keyboard, live bridge or replay opponent. Both legs use zero observation delay despite the incumbent's legacy training. No new training or build.

## Submission

Send the judge **only** a UTF-8 JSON array containing two seat-specific programs (P1, P2), at most 128 KiB total. The challenger controls exactly one seat in each game. Each program is an array of integer `[decisions, angle, buttons]` runs totaling **2,700** decisions (10,800 ticks) after neutral 240-tick warmup. Example, identical programs in both seats:

```json
[[[2,64,3],[2698,0,0]],[[2,64,3],[2698,0,0]]]
```

Each decision lasts four ticks unless the match terminates sooner. Angle byte `0` = neutral, `1..255` = directional. Button bits: jump `1`, ordered slots `2`, `4`, `8`; OR combinations allowed. Each packet replaces the whole state. Repeat a bit to keep holding, omit it to release; to produce a new edge, clear and then set it. No automatic release or re-press, no cooldown correction. Angle can change while holding.

`judge.py` expands both immutable byte tapes **before** choosing seeds. `train/bopl_puffer.h` (`bopl_latch`, `bopl_mask_controls`, `bopl_step_begin_from`) zeroes the reserved field and applies the selected buttons. The program seat uses renewable-only flags `4` and hold index `0`; every decision verifies all angles/chords remain available and only duration index zero is legal. Legacy flags `0` would constrain consecutive Bow presses; `7` would exclude chords. Only the bot uses legacy flags and its own hold choices. The bot samples on the current pre-step state; neither action is passed into the world until both are committed. No challenger callback, observations, queries, code or file references.

## Operator

Synthetic tests (stdlib, no game): `python3 -B train/research/blind_open/test_judge.py -v`.

Only on a clear, authorized CPU window, from repo root in the existing CPU evaluator environment:

```sh
taskset -c 8 nice -n 19 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 \
  python3 -B train/research/blind_open/judge.py --map 0 --kit 16 28 14 < submission.json
```

Default mirror is Roll/Beam/Platform. Map and kit are operator-controlled public disclosures, never submitted in the JSON. Each invocation has one fresh private evaluator reset seed (the input to the native configuration RNG, **not** necessarily the derived engine seed), one independent sampler seed with separate streams per leg, fresh worlds and recurrent states, and the same fixed horizon. The pinned `movement.rep` is the evaluator's static bootstrap only. No replay inputs, durations, seeds, schedules or results are read to choose either leg. The judge checks pins, CPU mode, PAUSE markers, disk/memory and sampler counters. Limits: 40 CPU seconds / 90 wall seconds for the entire pair, including imports. On failure or timeout retain the operator log and classify the pair as invalid/incomplete, never as losses or missing-at-random; do not selectively reroll failures.

**Keep stdout and logs private**; the returned audit includes seeds. Results are from the program's perspective. `score` is `+1/0/-1` for win/draw/loss, `null` for cap-censored even if a winner bit is set. Arrays of SHA-256 digests follow P1/P2 order. Programs hash the full expanded `(angle,buttons)` bytes; decision traces hash `(angle,buttons,hold_index)` bytes; packet traces hash `(angle,buttons)` bytes repeated for actual ticks, including any partial final decision. These are commitments inferred from masks/latch logic, **not** independent wire captures. Before a scored study, validate native behavior and packet parity, freeze inputs, pins, baseline, start distribution and analysis, seal private starts for both arms, and balance seat and kit order. Swapped legs are one paired start, not two independent samples. Return only aggregate results to challengers. One pair proves nothing about strength against humans.

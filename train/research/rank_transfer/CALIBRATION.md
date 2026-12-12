# X01 · actor-only trigger, 2026-12-12

**Keep the original cutoff.** A single-seat actor can reproduce nearly all of R01's privileged trigger decisions on the old raw pilot by feeding the frozen 142B EMA's existing 48 belief predictions to its value head. This is fidelity to an offline gate, **not** calibration against true win probabilities, transfer of the ranker, evidence of a score gain, or proof the base observations are public.

`train/research/rank_transfer/calibrate.sh` from the repo root. Private build (GCC 16.2.1, R01 -ffast-math), one nice-15 CPU, 54.67 CPU s including build. All [pilot](../rank_retest/pilot.json) input hashes and 32 action+telemetry history hashes matched; zero artificial delay, no search or new fixtures. Pilot SHA-256 `f7371a2ce8159478105edf9755156805f0b2e420be60f903cd3a8fb82cfb8cc3`. R01 cutoff −0.10971687138080596 from the first 16 games' privileged lower decile; no proxy fitting or retuning. Both halves have been seen; seat-decisions are correlated.

|Games|Rows|Truth calls|Proxy calls|Both|Precision|Recall|Value MAE|
|---|---:|---:|---:|---:|---:|---:|---:|
|0–15|29,478|2,948|2,940|2,848|96.87%|96.61%|.00538|
|16–31|36,622|6,084|6,142|6,056|98.60%|99.54%|.00436|
|All|66,100|9,032|9,082|8,904|98.04%|98.58%|.00481|

**Misses:** 128 missed and 178 extra calls overall; as many as 28 misses in a single game. Proxy minus truth bias −.00091, p95 absolute error .01797. In games 16–31, proxy fired on 51/65 retrospective loser windows (12/13 games), 2/65 matched winner windows, versus truth 49/65 and 3/65. Leads 2/6/12/24/32 decisions. Not a prospective outcome test.

**Leakage and parity checks.** For all 66,100 rows, an independent actor-only recurrent history with `[4764:4812]` replaced by uniform [−10,10] noise matched the paired native forward using unaltered inputs byte-for-byte on actor logits, next state, post-FFN `y`, belief and reconstructed proxy value. Every 64th decision per seat (1,068 samples), Torch from identical pre-state had maximum absolute proxy error 1.073e−6, zero gate disagreements. All 1,068 true critic controls changed by >1e−5 under poisoning. Zero-filling instead of predicting truth in Torch was **bad**: .485 MAE and 132 gate disagreements versus native truth; predicted input gave .00558 MAE on the same sampled C `y`. Standalone Python one-row step p50/p95/p99 thread CPU 279/342/424 μs (Linux, not Mac wall latency). Base writer visibility and intervention-driven distribution drift remain untested.

**Integration.** Compile [proxy.c](proxy.c) **instead of** `policy_eval.c`. Load weights using `native_policy.load(..., library=private_so)`. One [Proxy](proxy.py) per worker, separate `state = proxy.initial()` per seat and game. `row, state, y, belief = proxy.step(obs, state)` on a single 4,836-element row; compare `float(row[-1]) <= THRESHOLD` in double precision. This replaces the actor forward; don't step it twice. It does not sample actions. For teacher collection only, [replay.c](replay.c) includes the frozen gate binding and exposes `x01_snapshot(handle.ptr, seat, *proxy.outputs())` (retain the arrays, check status zero) after `Handle.act` **before** any shadow forward, which overwrites post-FFN scratch even on a copied search handle. See [calibrate.py](calibrate.py) for binding and sequencing. No second actor step on that path. Never expose the teacher handle to a scored actor.

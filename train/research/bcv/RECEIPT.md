# BCV01 execution record

12 Dec 2026, 12:20 ET. The first execution (cd46fcc9, manifest `964da5ca48ced44924121a95e2b07c9d230f045bc6e1888590fdd6a6f0c5c7f8`) failed in the final JSON encoder with `TypeError: Object of type int64 is not JSON serializable`. No output was read; the original stdout is retained as `failed-964da5ca.empty` (zero bytes). No fit or gate information available to the operator. Approved one deterministic replay only after independent diff review of the serialization repair (`int` on trailing length and a synthetic test). Reviewed manifest `60b339a3324c70ede10305300d4b078ec4251629a60df1fe6b7caf3a1f4c0afd`; identical frozen inputs, estimator, splits, seeds and advancement criteria. Fresh exclusive output `repaired.json`. No further retries.

**Closed, reject.** Deterministic replay completed successfully; [output](repaired.json) SHA-256 `314cafc72eb0feeceded0fd92aa45ad8cc50b0afda01be510e2ec62fc0d0ae5d`. Evaluation tape 48802: 44 complete games, 97,208 valid seat positions; excluded 166 trailing joint decisions from the game estimand. The conditional-button estimator made the actor *noisier* than raw, not ≥15% less noisy. No trainer prototype.

| Trace ratio | vs raw | vs state |
|---|---:|---:|
| Actor | 1.0821 [1.0223, 1.1634] | 0.9709 [0.9278, 1.0148] |
| FFN out | 1.1068 [1.0502, 1.1992] | 0.9669 [0.9244, 1.0035] |
| First replay draws | 1.0802 | 0.9875 |

Only the actor/state point gate passed; both upper bounds, actor/raw, FFN/raw and replay/raw failed. Brackets: 95% paired game bootstrap, conditional on this one development stream. Replay includes suffix, 64 matched draws per pool. Maximum inverses 35.65/64.09/59.18/54.59; minimum expected counts 0.898/0.499/0.541/0.586; 4/5/6/5 unseen of 192 rows per pool. Six of 16 chord fits had no support, another had one sample. This rejects this estimator and fit, not all variance reduction or any match policy.

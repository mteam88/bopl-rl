# D01 stage 1 — the incumbent has a reproducible weakness

December 12, 2026, closed 12:31:11 ET. [Design](../defense/README.md) · [independent reconstruction](README.md) · [numbers](verified.json). The trained attackers passed all four screening criteria. This authorizes transfer tests, **not** promotion or a student campaign.

| Attacker against frozen 142B | W / L / D | Score | Late games |
|---|---:|---:|---:|
| Same ordered kits, 142B | 2631 / 1322 / 15 | 66.49% | 484 |
| Response 12881 | 3239 / 701 / 28 | 81.98% | 102 |
| Response 13137 | 3229 / 714 / 25 | 81.69% | 124 |

11,904 games in 48 blocks. Draws count half. Pooling both responses before subtracting the base within each of 124 maps gives **+15.34 percentage points** (marginal one-sided 95% t lower +13.95), +16.01 counting all ≥6,960-tick games as draws, −9.35 late rate, zero timeouts. Physical seat splits +15.37/+15.31. Ordered kits [9,20,2], [20,6,2], [9,37,2], [20,11,2]: +16.73/+15.70/+11.59/+17.34. These are paired map diagnostics conditional on the two trained models, not 11,904 independent samples.

Both seeds completed 10,000 updates (245,760,000 learner decisions **each**) from the same parent, distinct finite endpoints. Frozen bank counts 409080+409484 and 414963+416319 over 111 maps, no swaps. Positive batched FP32 log evidence (three groups, 96/144, TF32 off); no observed CUDA faults or overflow. Not an independent device-memory readback. The control's 66.49% already reflects the kit matchup. The excess could be general adaptation, exploitation of that opponent or specialization. No evidence here for broader kits, defense, live performance or human strength.

Both original verification and the separate audit passed. The first audit aborted before emitting results: the auditor omitted the nullable uint32 `code` from the death schema (`eval/gpu_eval.py:572–580`). Retained empty stdout; repaired only the audit schema and counts (five tests). No games repeated. Receipt `8804cb6ab63d173eee24130ca22526e7ae5b99c1435a9f3c5abfde332aefc400`, summary `ef5a4726a82fa437ac9ee7ca03953b1ea0b7e4b96bc8629974221374a842e8ee`, independent output `a233147d3f497eff1c9a92a5ee9ce6e14946788f9c8be0b1a5dbeb349ef32e42`.

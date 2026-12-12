# B02 · Improvement from scratch is real on this panel, but small relative to the deficit

Both CPU verification and [independent reconstruction](README.md) passed. [Pooled statistics and hashes](b02.json). All 64 blocks completed after two desktop GPU yields. No warnings in the unit journal. No selection or advancement.

These are **points per game × 100**, draws half, against the frozen 142B policy at zero added delay. Compare the same 992 worlds, both seats, across rungs and recipes: 15,872 Rust training-simulator games, not q32 or live play. Growth is from 491.52M to 983.04M learner decisions. Gap is relative to 50. Intervals in brackets are approximate 95% simultaneous intervals over 12 contrasts, clustering by map, not over training runs.

|Recipe|Mid|Final|Growth, pp|Final gap, pp|Growth, late as draw|Final, late as draw|
|---|---:|---:|---:|---:|---:|---:|
|direct|16.20|20.11|+3.91 [+0.81, +7.01]|-29.89 [-32.63, -27.15]|+2.34|30.02|
|directlong|14.21|20.67|+6.45 [+3.29, +9.61]|-29.33 [-32.06, -26.61]|+4.61|28.05|
|legacy|15.52|18.65|+3.12 [+0.02, +6.23]|-31.35 [-33.90, -28.80]|+3.50|28.50|
|long|17.64|21.95|+4.31 [+1.41, +7.21]|-28.05 [-30.52, -25.58]|+4.41|30.39|

Growth was positive separately in each seed block, loadout cell and seat, including when each policy’s own games at ≥6,960 ticks count as draws. That rule substantially reduces the final deficit but does not explain it away. The legacy growth interval barely excludes zero. Final scores on the same authored abilities in different orders were 13.26–17.39, below 24.04–26.51 on independent draws. The cells differ in more than slot order. Do not infer a slot-order effect or an advantage for one scratch recipe from this.

These two blocks overlap in worker streams, use different evaluation scenarios, and legacy 12632 resumed from the midpoint after an interruption. Two rungs cannot predict how long it would take to catch up. This is evidence against spending the next local budget on another unmodified short scratch run as a way to beat the incumbent, not against research on learning efficiency. The [H01 decision](../horizon_audit/RESULTS.md) stands.

## All splits

W/L/D, counts reaching the late proxy and timeout, score and own-leg late-as-draw score. Each subgroup view reuses the same games. `same` is not an ordered mirror.

|Recipe|Group|Rung|Games|W/L/D|Late|Timeout|Score|Late as draw|
|---|---|---|---:|---:|---:|---:|---:|---:|
|direct|all|mid|1984|279/1620/85|736|5|16.20|27.67|
|direct|all|final|1984|366/1552/66|785|9|20.11|30.02|
|direct|seed 12631|mid|992|154/795/43|376|2|17.69|29.59|
|direct|seed 12631|final|992|204/751/37|383|6|22.43|30.80|
|direct|seed 12632|mid|992|125/825/42|360|3|14.72|25.76|
|direct|seed 12632|final|992|162/801/29|402|3|17.79|29.23|
|direct|cell iid|mid|992|195/772/25|374|0|20.92|29.28|
|direct|cell iid|final|992|248/726/18|406|1|25.91|32.56|
|direct|cell same|mid|992|84/848/60|362|5|11.49|26.06|
|direct|cell same|final|992|118/826/48|379|8|14.31|27.47|
|direct|seat 0|mid|992|148/802/42|364|3|17.04|28.23|
|direct|seat 0|final|992|184/777/31|385|2|20.11|30.34|
|direct|seat 1|mid|992|131/818/43|372|2|15.37|27.12|
|direct|seat 1|final|992|182/775/35|400|7|20.11|29.69|
|directlong|all|mid|1984|252/1672/60|658|4|14.21|23.44|
|directlong|all|final|1984|361/1525/98|702|11|20.67|28.05|
|directlong|seed 12631|mid|992|117/853/22|302|0|12.90|22.23|
|directlong|seed 12631|final|992|181/781/30|344|6|19.76|26.11|
|directlong|seed 12632|mid|992|135/819/38|356|4|15.52|24.65|
|directlong|seed 12632|final|992|180/744/68|358|5|21.57|29.99|
|directlong|cell iid|mid|992|164/810/18|346|0|17.44|24.50|
|directlong|cell iid|final|992|249/721/22|371|1|26.21|29.94|
|directlong|cell same|mid|992|88/862/42|312|4|10.99|22.38|
|directlong|cell same|final|992|112/804/76|331|10|15.12|26.16|
|directlong|seat 0|mid|992|140/820/32|322|1|15.73|23.54|
|directlong|seat 0|final|992|175/769/48|341|7|20.06|27.77|
|directlong|seat 1|mid|992|112/852/28|336|3|12.70|23.34|
|directlong|seat 1|final|992|186/756/50|361|4|21.27|28.33|
|legacy|all|mid|1984|280/1648/56|674|2|15.52|25.00|
|legacy|all|final|1984|340/1584/60|746|3|18.65|28.50|
|legacy|seed 12631|mid|992|145/815/32|334|2|16.23|24.85|
|legacy|seed 12631|final|992|178/777/37|353|2|19.81|28.38|
|legacy|seed 12632|mid|992|135/833/24|340|0|14.82|25.15|
|legacy|seed 12632|final|992|162/807/23|393|1|17.49|28.63|
|legacy|cell iid|mid|992|186/788/18|347|0|19.66|26.61|
|legacy|cell iid|final|992|227/742/23|356|0|24.04|28.98|
|legacy|cell same|mid|992|94/860/38|327|2|11.39|23.39|
|legacy|cell same|final|992|113/842/37|390|3|13.26|28.02|
|legacy|seat 0|mid|992|131/837/24|340|1|14.42|24.60|
|legacy|seat 0|final|992|172/791/29|370|0|18.80|28.88|
|legacy|seat 1|mid|992|149/811/32|334|1|16.63|25.40|
|legacy|seat 1|final|992|168/793/31|376|3|18.50|28.12|
|long|all|mid|1984|323/1607/54|732|5|17.64|25.98|
|long|all|final|1984|400/1513/71|783|9|21.95|30.39|
|long|seed 12631|mid|992|176/791/25|376|2|19.00|26.21|
|long|seed 12631|final|992|230/736/26|392|6|24.50|31.15|
|long|seed 12632|mid|992|147/816/29|356|3|16.28|25.76|
|long|seed 12632|final|992|170/777/45|391|3|19.41|29.64|
|long|cell iid|mid|992|219/756/17|379|0|22.93|26.97|
|long|cell iid|final|992|254/720/18|392|0|26.51|31.91|
|long|cell same|mid|992|104/851/37|353|5|12.35|25.00|
|long|cell same|final|992|146/793/53|391|9|17.39|28.88|
|long|seat 0|mid|992|159/810/23|365|1|17.19|25.50|
|long|seat 0|final|992|216/739/37|387|7|23.64|31.70|
|long|seat 1|mid|992|164/797/31|367|4|18.09|26.46|
|long|seat 1|final|992|184/774/34|396|2|20.26|29.08|

# BR01 Step 0 · prospective foreign-weight screen

Conditional adapter, not a reservation. No scored games or device allocation in the offline checks. Retire if the independently verified [DC01](../dc_run/README.md) panel does not return `replicate_g=true`. See [BR01](../proposals/BROAD_REPLICATION.md) for the separate replication question.

- Twelve blocks of 124 worlds, first six iid concrete triples and last six distinct authored kits permuted independently. Each world runs both seat orders, all three pilots (B and both G endpoints) and both h256 rivals (K2/R2). 72 batches, 17,856 scored games. Unit temperatures, FP32, zero artificial delay on both seats, repeat four. Fixed catalogue and fixed opponents, not a random population or never-seen opponents.
- `fingerprint()` hashes the native tasks including writer bits and both role-seed formulas for six additional unscored parity pilots and all scored batches. Expected `2bd592aa80b4a2d4ebb940be8eda2809690373ce18e8c219bca45baec9375898`. Stream check covers the enumerated DC01 reservations plus this design, not all prior RNG use. This hash is **not** a complete launch pin.
- `score` takes `defense.panel.compact` records in exact batch and task order **after** separate raw validation. Extra, short, reordered, mismatched and invalid rows fail. Only a strictly positive pooled difference permits replication review. Maps, rivals, seats, strata, seeds and late-game sensitivity are descriptive. No inference, promotion or automatic release.

## Adapter

From the repo root, use the [CPU environment](../dc_run/README.md) with CUDA hidden, one thread, TF32 disabled. Run `test_fixture.py -v` and `test_run.py -v` with `python -B` (synthetic); `fixture.py` prints the design fingerprint. The real K2/R2 actors also passed a CPU-only synthetic layout check (three recurrent steps of 248 inputs each). This does not establish GPU parity or game strength.

- `run.py check` requires closed DC01 and repeats its verification under the fixed external panel pin. It refuses a failed nomination. Review and record the new pin **before** release; do not adopt a changed pin.
- Only after a separate decision, `run.py run --pin <reviewed>` under the clean CUDA 0 environment, non-restarting systemd cap 55 min / 16 GiB. Nonblocking shared lock, 45 min locked budget, 600 s alarm, DC01 preflight and bounded GPU veto between blocks plus the screen PAUSE. Fresh `br01-screen` only. Six strict mixed-pair parity pilots before scoring. No retries, partial scoring, resumption, selection or chaining.
- Routing is bound in the prospective native-task hash and loaded actor checks (B/G writer 112 AR; K2/R2 16/48 non-AR; flags zero). Shared raw game metadata identifies tasks and roles, not actual device writer bytes. `run.py verify --pin <reviewed>` requires a closed summary, repeats the upstream checks and reconstructs every batch, receipt and score on CPU. Review the result independently before any replication decision.

"""Prospective BR01 replication draws only. No outcomes, model loads or dispatch."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from broad_screen import fixture as screen
from dc_train import plan as training
from response import run as rsp
from response.run import require

dc = screen.dc
# First seven distinct high blocks of Random('BR01:replication:unit:1').sample(range(18000,40000),12).
SEEDS = (27579, 30518, 38969, 30381, 38067, 38683)
CANARY = 38315
OLD = (115, 12201, 12202, 12631, 12632, *rsp.SEEDS, 14017, 14273, 14529, 14785,
       57371, 48801, 48802, *(16403 + 256*i for i in range(6)), *dc.p.score.SEEDS)
BLOCKS = tuple(range(12))
LINEAGE = (0, 1, 6, 7)  # paired subset of primary fixtures, both kit strata


def draw(seed, used):
    """Carry exclusions across historical draws only; do not condition new units on each other."""
    rng = random.Random(f'response01-{seed}')
    defenders = []
    while len(defenders) < 256:
        kit = rng.choices(rsp.IDS, k=3)
        key = tuple(sorted(kit))
        if key not in used:
            defenders.append(kit)
            used.add(key)
    original = [k + d for k, d in zip(rsp.pins()['kits'][training.FAMILY]*64, defenders, strict=True)]
    rng.shuffle(original)
    learner = random.Random(f'DC01:{seed}')
    return original, [learner.choices(rsp.IDS, k=3) + r[3:] for r in original]


def history():
    used = set()
    for seed in rsp.SEEDS:
        original, broad = draw(seed, used)
        require(rsp.table(original) == rsp.table(rsp.lineups(training.FAMILY, seed)), 'D01 replay')
        require(sha256(rsp.table(broad)).hexdigest() == training.TABLE_PINS[seed]
                and broad == training.lineups(seed), 'DC01 replay')
    require(len(used) == 512, 'historical defender overlap')
    return used


def lineups(seed):
    require(type(seed) is int and seed in (*SEEDS, CANARY), 'unexpected training unit')
    return draw(seed, set())[1]


def worker_keys(seed):
    for w in range(192):
        yield ((w ^ seed)*747796405 + 2891336453) & 0xffffffff
        yield (w*2654435761 & 0xffffffff) ^ seed ^ 0x9e3779b9


def workers(seeds):
    require(len(seeds) == 7 and all(type(s) is int and 0 < s < 2**31 for s in seeds), 'worker seeds')
    blocks = {s >> 8 for s in seeds}
    require(len(blocks) == len(seeds) and blocks.isdisjoint(s >> 8 for s in OLD), 'worker block')
    fresh = [k for s in seeds for k in worker_keys(s)]
    require(0 not in fresh and len(set(fresh)) == len(fresh)
            and set(fresh).isdisjoint(k for s in OLD for k in worker_keys(s)), 'worker state collision')
    return dict(initial_states=len(fresh), sha256=training.pin(fresh), checked_against=list(OLD))


def base(seed, i):
    require(seed in SEEDS and i in BLOCKS, 'fixture index')
    return 526_000_000 + (SEEDS.index(seed)*len(BLOCKS) + i)*1000


def scenes(seed):
    catalogue = dc.f.lineups(dc.p.MIX)
    require(len(catalogue) == len({tuple(sorted(k)) for k in catalogue}) == 21, 'authored kits')
    for i in BLOCKS:
        key = base(seed, i)
        rng = random.Random(f'BR01:replicate:{key}')
        x, y = [], []
        for _ in screen.MAPS:
            if i < 6:
                a, b = rng.choices(rsp.IDS, k=3), rng.choices(rsp.IDS, k=3)
            else:
                a, b = (rng.sample(k, 3) for k in rng.sample(catalogue, 2))
            x.append(a)
            y.append(b)
        yield i, dict(screen.h.settings('random', key), pairs=screen.N, n_slots=2*screen.N,
                      swap_kits=False, a_kits=x, b_kits=y)


def streams():
    previous = [kw['seed_base'] for _, kw in dc.scenarios()] + [s for _, _, s in dc.pilots()]
    previous += [kw['seed_base'] for _, kw in screen.scenes()] + [s for _, _, s in screen.pilots()]
    # Conservative allowance: up to 12 pilot batches per seed; unused slots stay excluded.
    probes = [527_000_000 + i*1000 for i in range(72)]
    return dc.check_streams(previous + probes + [base(s, i) for s in SEEDS for i in BLOCKS])


def report():
    prior = history()
    tables, sets = {}, {}
    for seed in (*SEEDS, CANARY):
        rows = lineups(seed)
        left = [tuple(r[:3]) for r in rows]
        right = {tuple(sorted(r[3:])) for r in rows}
        require(len(rows) == len(right) == 256 and all(len(r) == 6 for r in rows)
                and set().union(*left) == set().union(*right) == set(rsp.IDS), 'table geometry')
        sets[seed] = right
        tables[str(seed)] = dict(sha256=sha256(rsp.table(rows)).hexdigest(), distinct=len(set(left)),
                                 repeat_rows=sum(len(set(k)) < 3 for k in left),
                                 historical_defenders=len(right & prior))
    return dict(seeds=list(SEEDS), canary=CANARY, tables=tables,
                shared_defenders={f'{a}/{b}':len(sets[a] & sets[b]) for a,b in combinations(SEEDS, 2)},
                workers=workers((*SEEDS, CANARY)), streams=streams(),
                fixtures=training.pin([list(scenes(s)) for s in SEEDS]), lineage=list(LINEAGE))


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))

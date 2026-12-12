"""Mx01. Prospective D0 schedules and authenticated, CPU-only outcome reconstruction."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from defense import panel as p, trial as audit
from mirror_panel import score
from response.run import canonical, require
from teacher_screen import screen as t
from transfer_panel import fixture as f

OPP = {'base': p.BASE, 's2': f.GENERAL, **{k: t.MODELS[k] for k in t.KITS}}
N = len(score.MAPS)


def _kits(index, cell, block, authored):
    """Index by map, not order of completion or position in the shuffled batch."""
    rng = random.Random(f'Mx01:deals:{index}:{cell}:{block}')
    if cell == 'iid':
        return [(rng.choices(t.POOL, k=3), rng.choices(t.POOL, k=3)) for _ in score.MAPS]
    # Ordinals randomize allocation over maps, but stay fixed across the 4 blocks.
    ranks = list(score.MAPS)
    map_key = 0 if cell == 'stress' else index
    random.Random(f'Mx01:maps:{map_key}:{cell}').shuffle(ranks)
    deals = []
    for n in ranks:
        if cell == 'same':
            kit = authored[(index*4*N + block*N + n) % len(authored)]
            x, y = rng.sample(sorted(set(permutations(kit))), 2)
        elif cell == 'external':
            # Each map sees all four example kits in each role; reverse matchups
            # keep the orders of the two kits, but use new world/sampling seeds.
            i = (block+n) % 4
            cycle, pairing = divmod(index*N+n, 3)
            j = i ^ (1 + pairing)
            orders = list(product(range(6), repeat=2))
            random.Random(f'Mx01:orders:{min(i,j)}:{max(i,j)}').shuffle(orders)
            a, b = orders[cycle % len(orders)]
            x = f.ordered(f.KITS[i], a if i < j else b)
            y = f.ordered(f.KITS[j], b if i < j else a)
        else:
            require(cell == 'stress', 'unknown scenario')
            x = rng.choices(t.POOL, k=3)
            y = t.KITS[stress_family(block)][(n+block//2+2*index) % 4]
        deals.append((list(x), list(y)))
    return deals


def stress_family(block):
    return ('close-brawl', 'magnet-pull')[block % 2]


def scenarios():
    authored = f.lineups(p.MIX)
    require(len(authored) == len({tuple(sorted(k)) for k in authored}) == 21 and len(t.POOL) == 35,
            'kit catalogue')
    for index, seed in enumerate(score.SEEDS):
        for j, cell in enumerate(score.CELLS):
            for block in score.BLOCKS:
                base = 184_000_000 + 1000 * (16*index + 4*j + block)
                kw = dict(pairs=N, seed_base=base, maps=list(score.MAPS), swap_kits=False,
                          n_slots=2*N, n_threads=10, max_ticks=10800, use_bf16=False,
                          temp_a=[1.]*3, temp_b=[1.]*3, delay_a=0, delay_b=0)
                deals = _kits(index, cell, block, authored)
                order = f.schedule(dict(kw, a_kits=[[2]*3], b_kits=[[2]*3]))[0][::2]
                kw.update(a_kits=[deals[r['map']][0] for r in order], b_kits=[deals[r['map']][1] for r in order])
                rival = {'iid':'base', 'same':'base', 'external':'s2', 'stress':stress_family(block)}[cell]
                yield dict(seed=seed, cell=cell, block=block), rival, kw


def batches():
    for label, rival, kw in scenarios():
        for arm in score.ARMS:
            actor = 'base' if arm == 'base' else f"{arm}_{label['seed']}"
            name = '{seed}_{cell}_{block}_'.format(**label)+arm
            yield name, dict(label, arm=arm), actor, rival, kw


def fingerprint():
    h = sha256()
    for label, rival, kw in scenarios():
        rows, tasks = f.schedule(kw)
        base = kw['seed_base']
        h.update(canonical([label, rival, kw, base*13+1, base*17+2, rows]))
        h.update(bytes(tasks))
    ids = [[name, actor, rival] for name, _, actor, rival, _ in batches()]
    require(len(ids) == 96 and 2*N*len(ids) == 23808, 'batch count')
    return dict(schedule_sha256=h.hexdigest(), batch_sha256=audit.checksum(ids), games=2*N*len(ids))


def _telemetry(group, row):
    # Native telemetry comes back in role order, not spawn order.
    group['games'] += 1
    for k, side in enumerate(('a', 'b')):
        for name in ('self', 'opponent', 'environment', 'other'):
            count = row['deaths'][k][name]
            require(type(count) is int and count >= 0, 'bad death count')
            group[f'{side}_deaths_{name}'] += count
    sec = row['behavior']['engage_s']
    if sec is not None:
        require(type(sec) in (int,float) and 0 <= sec <= row['ticks']/60+.0051, 'bad contact time')
        group['contact_games'] += 1
        group['contact_centiseconds_sum'] += round(100*sec)
    else:
        group['never_close'] += 1


def reconstruct(folder, allocation):
    records, telemetry, stream = {}, defaultdict(Counter), sha256()
    models = allocation['models']
    require((folder/'plan.json').read_bytes() == canonical(allocation), 'allocation drift')

    def rows():
        for name, label, actor, rival, kw in batches():
            data = (folder/f'{name}.jsonl').read_bytes()
            a, b = (f.ROOT/models[key]['path'] for key in (actor, rival))
            batch = p.validated(data, a, b, kw)
            records[name] = t.receipt(data, batch)
            for r in batch:
                _telemetry(telemetry[label['arm']+'/'+label['cell']], r)
                item = p.compact(label, r)
                del item['sudden_death']
                stream.update(canonical(item))
                yield item
        require({x.stem for x in folder.glob('*.jsonl')} == set(records), 'extra raw files')
        expected = dict(allocation=audit.checksum(allocation), blocks=records)
        require((folder/'receipt.json').read_bytes() == canonical(expected), 'batch receipt mismatch')

    report = score.score(rows())
    return dict(report, pin=allocation['pin'], models=models, telemetry=dict(telemetry),
                scored_sha256=stream.hexdigest(), receipt_sha256=f.digest(folder/'receipt.json'))

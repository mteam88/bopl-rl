"""BR01 step 0: conditional design and paired descriptive readout, no outcome access or dispatch."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dc_panel import fixture as dc
from defense.score import Tally
from horizon import panel as h
from response.run import canonical, require

PILOTS = ('base', *dc.s.G)
RIVALS = ('k2', 'r2')
PATHS = {**{a: dc.PATHS[a] for a in PILOTS}, **{b: h.OPP[b] for b in RIVALS}}
WRITERS = dict.fromkeys(PILOTS, 112) | {'k2': 16, 'r2': 48}
MAPS = tuple(dc.s.MAPS)
N = len(MAPS)
GAMES = 17_856


def scenes():
    authored = dc.f.lineups(dc.p.MIX)
    require(N == 124 and len(authored) == len({tuple(sorted(k)) for k in authored}) == 21,
            'catalogue drift')
    for i in range(12):
        base = 518_000_000 + i * 1000
        rng = random.Random(f'BR01:screen:{base}')
        left, right = [], []
        for _ in MAPS:
            if i < 6:
                x, y = rng.choices(dc.rsp.IDS, k=3), rng.choices(dc.rsp.IDS, k=3)
            else:
                x, y = (rng.sample(k, 3) for k in rng.sample(authored, 2))
            left.append(x)
            right.append(y)
        yield i, dict(h.settings('random', base), pairs=N, n_slots=2*N, swap_kits=False,
                      a_kits=left, b_kits=right)


def matchups():
    for b in RIVALS:
        for a in PILOTS:
            yield a, b


def pilots():
    # Check all six actual pairings under both mixed observation-writer layouts.
    for i, (a, b) in enumerate(matchups()):
        yield a, b, 519_000_000 + i * 1000


def batches():
    for i, kw in scenes():
        for a, b in matchups():
            yield f'{i}_{a}_{b}', i, a, b, kw


def schedule(a, b, kw):
    def actor(k):
        return dict(kind='model', ablate=WRITERS[k], actflags=0)
    opts = {k: v for k, v in kw.items() if k not in ('n_slots','n_threads','use_bf16','temp_a','temp_b')}
    rows, tasks = h.gpu.build_schedule(pa=actor(a), pb=actor(b), **opts)
    require(len(rows) == len(tasks) == kw['n_slots'] == 2*N and kw['pairs'] == N
            and kw['temp_a'] == kw['temp_b'] == [1.]*3 and kw['use_bf16'] is False
            and kw['delay_a'] == kw['delay_b'] == 0 and kw['maps'] == list(MAPS), 'task geometry')
    for row, t in zip(rows, tasks, strict=True):
        side = row['side']
        require(t.side_a == side and t.ablate[side] == WRITERS[a] and t.ablate[1-side] == WRITERS[b]
                and not any(t.delay) and not any(t.actflags) and not any(t.bot_kind)
                and list(t.kits) == row['kits'] and row['seed'] == t.seed and row['map'] == t.map,
                'native routing')
    return rows, tasks


def fingerprint():
    hsh = sha256()
    def bind(name, a, b, kw):
        rows, tasks = schedule(a, b, kw)
        base = kw['seed_base']
        hsh.update(canonical([name, a, b, kw, base*13+1, base*17+2, rows]))
        hsh.update(bytes(tasks))
    for a, b, base in pilots():
        bind('pilot', a, b, dict(h.settings('random', base), pairs=N, n_slots=2*N, max_ticks=256))
    names = set()
    for name, _, a, b, kw in batches():
        require(name not in names, 'duplicate block')
        bind(name, a, b, kw)
        names.add(name)
    require(len(names)*2*N == GAMES, 'wrong count')
    previous = [kw['seed_base'] for _, kw in dc.scenarios()] + [s for _, _, s in dc.pilots()]
    new = [kw['seed_base'] for _, kw in scenes()] + [s for _, _, s in pilots()]
    return dict(games=GAMES, worlds=N*12, writers=WRITERS, schedule_sha256=hsh.hexdigest(),
                pilots=[list(p) for p in pilots()], combined_streams=dc.check_streams(previous+new))


def score(rows):
    """Require compact records from validated batches in exact dispatch order."""
    data = iter(rows)
    totals = defaultdict(lambda: defaultdict(Tally))
    for _, i, a, b, kw in batches():
        tasks, _ = schedule(a, b, kw)
        for task in tasks:
            r = next(data, None)
            require(type(r) is dict, 'short panel')
            ticks, v = r['ticks'], r['score']
            require(type(ticks) is int and 0 < ticks <= 10800 and type(v) in (int, float)
                    and v in (0, .5, 1) and (ticks != 10800 or v == .5), 'invalid result')
            reference = dc.p.compact(dict(block=i, pilot=a, rival=b), dict(task, ticks=ticks,
                outcome={0:'b', .5:'draw', 1:'a'}[v], draw_kind='timeout' if ticks == 10800 else None))
            require(canonical(reference) == canonical(dict(r, score=reference['score'])), 'fixture mismatch')
            for tag in ('all', b, ('random' if i < 6 else 'authored'), f"seat{r['seat']}", f"map{r['map']}"):
                totals[tag][a].add(r)
    end = object()
    require(next(data, end) is end, 'extra rows')
    def delta(tag, group=dc.s.G):
        rates = {a: totals[tag][a].rates() for a in PILOTS}
        return {k: mean(rates[a][k] for a in group) - v for k, v in rates['base'].items()}
    by_map = [delta(f'map{m}')['score'] for m in MAPS]
    pooled = delta('all')
    require(mean(by_map) == pooled['score'] and sum(t.games for t in totals['all'].values()) == GAMES,
            'unbalanced fixture')
    tags = ('all', *RIVALS, 'random', 'authored', 'seat0', 'seat1')
    return dict(protocol='BR01-screen', games=GAMES, review_replication=pooled['score'] > 0,
                differences={k:dc.s._float(delta(k)) for k in tags},
                by_seed={k:dc.s._float(delta('all', (k,))) for k in dc.s.G},
                players={k:{a:totals[k][a].summary() for a in PILOTS} for k in tags},
                map_deltas=list(map(float, by_map)), map_sd=stdev(by_map))


if __name__ == '__main__':
    print(canonical(fingerprint()).decode(), end='')

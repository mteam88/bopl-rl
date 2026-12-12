"""Prospective FM01. Offline schedules and complete raw receipt checking; no dispatch."""
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from br_panel import fixture as br
from mix_design.units import CANARY, SEEDS, checkpoint, jobs
from response.run import A, ROOT, IDS, canonical, digest, require

prior, dc, h, N = br.design, br.dc, br.h, br.N
MATCHED = (0, 1, 6, 7)
RIVALS = ('k2', 'r2')
BLOCKS = tuple(range(12))
BATCHES, GAMES = 480, 119040
PATHS = {k:br.PATHS[k] for k in ('base', *RIVALS, *br.G)} | {
    f'{a.lower()}{s}': A/'fm01'/f'{a.lower()}_{s}'/'train'/checkpoint(a) for a,s in jobs()}
WRITERS = dict.fromkeys(PATHS, 112) | {'k2':16, 'r2':48}


def workers():
    seeds = (*SEEDS, CANARY)
    check = prior.workers(seeds)  # F width includes all M worker indices
    old = (*br.SEEDS, prior.CANARY)
    require({s >> 8 for s in seeds}.isdisjoint(s >> 8 for s in old)
            and {k for s in seeds for k in prior.worker_keys(s)}.isdisjoint(
                k for s in old for k in prior.worker_keys(s)), 'BR worker collision')
    return check | dict(br_seeds=list(old))


def actors(seed):
    return dict(B='base', F=f'f{seed}', M=f'm{seed}', G=br.G[SEEDS.index(seed)])


def pilots():
    return [(a,b,529_000_000 + 1000*i) for i,(a,b) in enumerate(
        (a,b) for a in PATHS if a not in RIVALS for b in RIVALS)]


def scenes(seed):
    catalogue = dc.f.lineups(dc.p.MIX)
    require(len(catalogue) == len({tuple(sorted(x)) for x in catalogue}) == 21, 'authored kits')
    for i in BLOCKS:
        base = 528_000_000 + (12*SEEDS.index(seed) + i)*1000
        rng = random.Random(f'FM01:paired:{base}')
        def pair():
            if i < 6:
                return rng.choices(IDS, k=3), rng.choices(IDS, k=3)
            x, y = rng.sample(catalogue, 2)
            return rng.sample(x, 3), rng.sample(y, 3)
        x,y = zip(*(pair() for _ in range(N)))
        yield i, dict(h.settings('random', base), pairs=N, n_slots=2*N, swap_kits=False,
                      a_kits=list(x), b_kits=list(y))


def streams():
    old = [kw['seed_base'] for _,kw in dc.scenarios()] + [s for _,_,s in dc.pilots()]
    old += [kw['seed_base'] for _,kw in br.screen.scenes()] + [s for _,_,s in br.screen.pilots()]
    old += [527_000_000 + 1000*i for i in range(72)]
    old += [prior.base(s,i) for s in br.SEEDS for i in prior.BLOCKS]
    check = dc.check_streams(old)
    require(check == prior.streams() and check['streams'] == 22987 and check['streams_sha256'] ==
            '16ebbf24fcc294790cb55087cc9bfc1f3a4df4b181d3422bf853579f08359ef6', 'BR stream drift')
    new = [kw['seed_base'] for s in SEEDS for _,kw in scenes(s)] + [s for _,_,s in pilots()]
    return dc.check_streams(old + new)


def batches():
    for seed in SEEDS:
        for i,kw in scenes(seed):
            require(kw['max_ticks'] == 10800 and kw['swap_kits'] is False, 'scene drift')
            for b in RIVALS:
                for arm,a in actors(seed).items():
                    if arm == 'G' and i not in MATCHED:
                        continue
                    label = dict(seed=seed, block=i, pilot=a, rival=b)
                    yield f'{seed}_{i}_{a}_{b}', label, a, b, kw


def schedule(a, b, kw):
    require(a in PATHS and a not in RIVALS and b in RIVALS and WRITERS[a] == br.WRITERS['base'] == 112
            and WRITERS[b] == br.WRITERS[b], 'writer drift')
    return br.schedule('base', b, kw)  # identical actor routing, not an assertion of weight identity


def fingerprint():
    paths = {k:str(v.relative_to(ROOT)) for k,v in PATHS.items()}
    probes = pilots()
    require(len(paths) == len(set(paths.values())) == 21 and paths.keys() == WRITERS.keys()
            and len(probes) == 38, 'roster drift')
    spec = dict(protocol='FM01', actors=paths, writers=WRITERS, training=jobs(), excluded=jobs(True),
                seeds=list(SEEDS), matched=list(MATCHED), pilots=probes, games=GAMES, batches=BATCHES,
                worlds=6*12*N, workers=workers(), combined_streams=streams())
    digest = sha256(canonical(spec))
    def bind(label,a,b,kw):
        rows,tasks = schedule(a,b,kw)
        base = kw['seed_base']
        digest.update(canonical([label,a,b,kw,base*13+1,base*17+2,rows]))
        digest.update(bytes(tasks))
    for a,b,base in probes:
        bind('pilot', a, b, dict(h.settings('random',base), pairs=N, n_slots=2*N, max_ticks=256))
    names, pairs = set(), set()
    for name,label,a,b,kw in batches():
        require(name not in names, 'duplicate batch')
        names.add(name)
        pairs.add((a,b))
        bind([name,label],a,b,kw)
    require(pairs == {p[:2] for p in probes} and len(names) == BATCHES and BATCHES*2*N == GAMES, 'allocation')
    return json.loads(canonical(dict(spec, schedule_sha256=digest.hexdigest())))


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), 'duplicate raw key')
    return obj


def validated_records(folder, plan, receipt_sha256):
    """The caller must authenticate the plan (including identities and parity) and external digest."""
    folder = Path(folder)
    receipt = folder/'receipt.json'
    sealed = receipt.read_bytes()
    require(sha256(sealed).hexdigest() == receipt_sha256, 'receipt digest')
    proof = json.loads(sealed)
    todo = list(batches())
    names = {item[0] for item in todo}
    def unchanged():
        require(receipt.read_bytes() == sealed and (folder/'plan.json').read_bytes() == canonical(plan)
                and len(names) == len(todo) == BATCHES
                and {x.name for x in folder.glob('*.jsonl')} == {n+'.jsonl' for n in names}, 'allocation drift')
    unchanged()
    require(canonical(plan['spec']['panel']) == canonical(fingerprint()) and type(proof) is dict and canonical(proof) == sealed
            and proof.keys() == {'allocation','blocks'} and proof['allocation'] == dc.audit.checksum(plan)
            and type(proof['blocks']) is dict and proof['blocks'].keys() == names, 'receipt drift')
    for name,label,a,b,kw in todo:
        data = (folder/(name+'.jsonl')).read_bytes()
        # Legacy validated() uses Python's last-value-wins JSON parser. Reject
        # ambiguous keys at all depths, without imposing canonical spacing.
        for line in data.splitlines():
            json.loads(line, object_pairs_hook=unique)
        raw = dc.p.validated(data, PATHS[a], PATHS[b], kw)
        require(canonical(dc.p.teacher.receipt(data, raw)) == canonical(proof['blocks'][name]), 'batch receipt')
        for row in raw:
            br.check_clock(row)
            yield dc.p.compact(label, row)
    # A batch can change after it was consumed while later batches are still
    # being scored. Recheck every raw digest before releasing a summary.
    for name in names:
        require(digest(folder/(name+'.jsonl')) == proof['blocks'][name]['sha256'], 'batch changed during replay')
    unchanged()


if __name__ == '__main__':
    print(canonical(fingerprint()).decode(), end='')

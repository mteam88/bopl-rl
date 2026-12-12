"""BR01 replication panel: offline task layout and raw record reconstruction only.

Six independent paired G-vs-B units. No actor loads, dispatch, scoring or study folders.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from br_design import design
from response import run as rsp
from response.run import canonical, require

screen = design.screen
dc, h = screen.dc, screen.h
SEEDS = design.SEEDS
G = tuple(f'g{s}' for s in SEEDS)
FOREIGN = ('k2', 'r2')    # h256 rivals, every block
KIN = ('70b', 's2')       # base-lineage h512 rivals, design.LINEAGE blocks only
RIVALS = FOREIGN + KIN
PATHS = {'base': dc.PATHS['base'],
         **{k: h.OPP[k] for k in FOREIGN},
         **{k: dc.PATHS[k] for k in KIN},
         **{f'g{s}': rsp.A/'br01'/f'broad_{s}'/'train'/rsp.FINAL for s in SEEDS}}
# Observation-writer bits. K2/R2 as in the screen; 70B/S2 share the base layout (DC01 loads all at 112).
WRITERS = dict.fromkeys(('base', *KIN, *G), 112) | {'k2': 16, 'r2': 48}
MAPS = screen.MAPS
N = screen.N
PILOT = 527_000_000
BATCHES = 384
GAMES = BATCHES * 2 * N


def rivals(block):
    return RIVALS if block in design.LINEAGE else FOREIGN


def pilots():
    """One unscored strict layout pilot per scored (pilot, rival) pair, inside design.streams()."""
    pairs = [(a, b) for a in ('base', *G) for b in RIVALS]
    for i, (a, b) in enumerate(pairs):
        yield a, b, PILOT + i*1000


def batches():
    """Dispatch order. B and that unit's G meet the same rival on the same kw, back to back."""
    for seed in SEEDS:
        for i, kw in design.scenes(seed):
            require(kw['seed_base'] == design.base(seed, i) and kw['max_ticks'] == 10800
                    and kw['swap_kits'] is False, 'scene drift')
            for b in rivals(i):
                for a in ('base', f'g{seed}'):
                    yield f'{seed}_{i}_{a}_{b}', dict(seed=seed, block=i, pilot=a, rival=b), a, b, kw


def schedule(a, b, kw):
    """Native tasks for A against B. Rows carry no writer bits; the task bytes do."""
    require(a in ('base', *G) and b in RIVALS, 'not a scored pair')

    def actor(k):
        return dict(kind='model', ablate=WRITERS[k], actflags=0)
    opts = {k: v for k, v in kw.items() if k not in ('n_slots', 'n_threads', 'use_bf16', 'temp_a', 'temp_b')}
    rows, tasks = h.gpu.build_schedule(pa=actor(a), pb=actor(b), **opts)
    require(len(rows) == len(tasks) == kw['n_slots'] == 2*N and kw['pairs'] == N
            and kw['temp_a'] == kw['temp_b'] == [1.]*3 and kw['use_bf16'] is False
            and kw['delay_a'] == kw['delay_b'] == 0 and kw['maps'] == list(MAPS)
            and kw['max_ticks'] in (256, 10800), 'task geometry')
    for row, t in zip(rows, tasks, strict=True):
        side = row['side']
        require(t.side_a == side and t.ablate[side] == WRITERS[a] and t.ablate[1-side] == WRITERS[b]
                and t.max_ticks == kw['max_ticks'] and not any(t.delay) and not any(t.actflags)
                and not any(t.bot_kind) and not any(t.bot_level) and not t.pad
                and list(t.kits) == row['kits'] and row['seed'] == t.seed and row['map'] == t.map,
                'native routing')
    return rows, tasks


def fingerprint():
    """Prospective task hash. Not a launch pin: binds no weights, sources or environment."""
    hsh = sha256()

    def bind(name, a, b, kw):
        rows, tasks = schedule(a, b, kw)
        base = kw['seed_base']
        hsh.update(canonical([name, a, b, kw, base*13+1, base*17+2, rows]))
        hsh.update(bytes(tasks))
    probes = list(pilots())
    # Literal on purpose: design.streams() reserves exactly 527_000_000 + i*1000, i < 72, and
    # does not export that range. A moved PILOT must fail here, not pass against itself.
    require(len(probes) == len({p[:2] for p in probes}) == 28
            and [s for _, _, s in probes] == [527_000_000 + i*1000 for i in range(28)], 'pilot layout')
    for a, b, base in probes:
        bind('pilot', a, b, dict(h.settings('random', base), pairs=N, n_slots=2*N, max_ticks=256))
    names, scored = set(), set()
    for name, label, a, b, kw in batches():
        require(name not in names and label == dict(seed=label['seed'], block=label['block'], pilot=a, rival=b),
                'duplicate or mislabelled block')
        bind([name, label], a, b, kw)
        names.add(name)
        scored.add((a, b))
    require(len(names) == BATCHES and GAMES == 95_232 and scored == {p[:2] for p in probes}
            and len(PATHS) == len(set(PATHS.values())) == 11 and PATHS.keys() == WRITERS.keys(), 'allocation')
    return dict(games=GAMES, batches=BATCHES, worlds=N*len(SEEDS)*len(design.BLOCKS), seeds=list(SEEDS),
                lineage=list(design.LINEAGE), writers=WRITERS, schedule_sha256=hsh.hexdigest(),
                actors={k: str(v.relative_to(rsp.ROOT)) for k, v in PATHS.items()},
                pilots=[list(p) for p in probes], combined_streams=design.streams())


def check_clock(game):
    """Audit repeat-four accounting, not the observation delay or the actual buttons."""
    log = game.get('behavior')
    n = (game['ticks'] + 3) // 4
    keys = ('decisions', 'free_a', 'latched_a', 'free_b', 'latched_b')
    require(type(log) is dict and all(type(log.get(k)) is int and 0 <= log[k] <= n for k in keys)
            and log['decisions'] == n == log['free_a'] + log['latched_a']
            == log['free_b'] + log['latched_b'], 'repeat-four clock drift')


def validated_records(folder, plan, receipt):
    """Compact records in exact batches() and task order; no score is computed here.

    `plan` is the allocation object, `receipt` the receipt path. The caller must already have
    authenticated the plan, its parity pilots and every actor identity. Layout and receipt
    shape are checked before this returns; each batch is released only after its exact raw
    rows and its block receipt match. Only an exhausted iterator proves a complete panel.
    """
    folder, receipt = Path(folder), Path(receipt)
    require((folder/'plan.json').read_bytes() == canonical(plan), 'plan drift')
    todo = list(batches())
    names = [x[0] for x in todo]
    require(len(set(names)) == len(names) == BATCHES
            and set(names) == {x.stem for x in folder.glob('*.jsonl')}, 'batch drift')
    sealed = receipt.read_bytes()
    proof = json.loads(sealed)
    allocation = dc.audit.checksum(plan)
    require(type(proof) is dict and canonical(proof) == sealed and proof.keys() == {'allocation', 'blocks'}
            and proof['allocation'] == allocation and type(proof['blocks']) is dict
            and proof['blocks'].keys() == set(names), 'receipt drift')

    def rows():
        blocks = {}
        for name, label, a, b, kw in todo:
            data = (folder/(name+'.jsonl')).read_bytes()
            raw = dc.p.validated(data, PATHS[a], PATHS[b], kw)
            blocks[name] = dc.p.teacher.receipt(data, raw)
            require(canonical(blocks[name]) == canonical(proof['blocks'][name]), 'receipt drift: '+name)
            for game in raw:
                check_clock(game)
            for game in raw:
                yield dc.p.compact(label, game)
        require(receipt.read_bytes() == sealed == canonical(dict(allocation=allocation, blocks=blocks))
                and set(names) == {x.stem for x in folder.glob('*.jsonl')}, 'receipt drift')
    return rows()


if __name__ == '__main__':
    print(canonical(fingerprint()).decode(), end='')

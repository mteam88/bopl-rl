"""Independent BR01 assignment; no file reads, official imports or native calls."""
from hashlib import sha256
import json
from random import Random
from struct import Struct

import numpy as np


PANEL_PIN = 'd9d1b2126cf5cd27312e05b4fedee9cdd0defa75a7a6993ec28808d3e08c9864'
TRAIN_PIN = '4aaac81fea8735c45cddc4225aa5a4e1f1f00272a10dddb3d0bcba6218fc5bee'
SCHEDULE = '0b6a4483728b2c854cf9f2c2d3470d85625563f6a4f9f90a73a127209cd220e0'
RIVALS = ('k2', 'r2', '70b', 's2')
COMMON = (0, 1, 6, 7)
# Transcribed in file order from native/data/lineups-human-mix.txt; keep duplicate slots.
CATALOG = ((2,4,14), (2,26,3), (28,2,14), (10,11,14), (2,11,3), (2,2,20), (14,2,10),
           (6,3,2), (3,2,4), (13,3,28), (28,18,6), (11,14,3), (26,14,7), (7,24,14),
           (5,13,14), (23,22,17), (8,3,24), (24,30,18), (2,24,30), (7,10,11), (3,6,30))
POOL = [i for i in range(1, 39) if i not in (12, 15)]
TASK = Struct('<3I7B9x2i')  # zero bot kind/level, delay, action flags and padding


def check(condition, why):
    if not condition:
        raise ValueError(why)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(data):
    return sha256(data).hexdigest()


def draw():
    blocks = {}
    for s in Random('BR01:replication:unit:1').sample(range(18000, 40000), 12):
        blocks.setdefault(s // 256, s)
    selected = tuple(blocks.values())[:7]
    check(selected == (27579, 30518, 38969, 30381, 38067, 38683, 38315), 'seed selection')
    return selected[:-1]


SEEDS = draw()
PILOTS = ('base', *(f'g{s}' for s in SEEDS))
WRITERS = {k: {'k2':16, 'r2':48}.get(k, 112) for k in PILOTS + RIVALS}
PROBES = [(a, b, 527000000 + (4*j+k)*1000)
          for j, a in enumerate(PILOTS) for k, b in enumerate(RIVALS)]
PATHS = {k:'native/artifacts/rl/' + path for k, path in {
    'base':'v5_h512_142b/v5-142b-ema.bin',
    'k2':'benchmarks/k2-s912/policy-1333395456.bin',
    'r2':'benchmarks/R2-s7211/policy-666697728.bin',
    '70b':'v5_h512_70b_elastic/v5_h512_70b_ema.bin',
    's2':'v5_h512_s2/run/checkpoints/policy-16418930688-ema.bin',
    **{f'g{s}':f'br01/broad_{s}/train/checkpoints/policy-491520000.bin' for s in SEEDS},
}.items()}


def scene(base, block=None):
    parity = block is None
    opts = dict(seed_base=base, max_ticks=256 if parity else 10800, maps=list(range(124)),
                delay_a=0, delay_b=0, n_threads=10, n_slots=248, pairs=124, swap_kits=parity,
                use_bf16=False, temp_a=[1.0]*3, temp_b=[1.0]*3)
    # The short probes include Random (id 1) and keep kits fixed in physical seats.
    if parity:
        kits = np.random.default_rng(base).choice(POOL, size=(124, 2, 3)).tolist()
    else:
        rng = Random(f'BR01:replicate:{base}')
        if block < 6:
            kits = [[rng.choices(POOL[1:], k=3), rng.choices(POOL[1:], k=3)] for _ in range(124)]
        else:
            kits = [[rng.sample(c, 3) for c in rng.sample(CATALOG, 2)] for _ in range(124)]
        opts.update(a_kits=[x for x, y in kits], b_kits=[y for x, y in kits])
    order = np.random.default_rng(base ^ 0x5A5A5A5A).permutation(124).tolist()
    rows = []
    for i, (m, (x, y)) in enumerate(zip(order, kits, strict=True)):
        for side in (0, 1):
            slots = x+y if parity or not side else y+x
            rows.append(dict(pair=i, side=side, map=m, seed=base+i, kits=slots,
                             a_kit=slots[3*side:3*side+3]))
    return opts, rows


def batches():
    for unit, seed in enumerate(SEEDS):
        for block in range(12):
            opts, rows = scene(526000000 + 1000*(12*unit + block), block)
            for b in RIVALS if block in COMMON else RIVALS[:2]:
                for a in ('base', f'g{seed}'):
                    label = dict(seed=seed, block=block, pilot=a, rival=b)
                    yield f'{seed}_{block}_{a}_{b}', label, opts, rows


def fingerprint():
    stream = sha256()

    def emit(tag, a, b, opts, rows):
        key = opts['seed_base']
        stream.update(canonical([tag, a, b, opts, 13*key+1, 17*key+2, rows]))
        for r in rows:
            writers = (WRITERS[a], WRITERS[b]) if not r['side'] else (WRITERS[b], WRITERS[a])
            stream.update(TASK.pack(r['seed'], r['map'], opts['max_ticks'], r['side'],
                                    *r['kits'], *writers))

    for a, b, key in PROBES:
        emit('pilot', a, b, *scene(key))
    names, worlds = set(), set()
    for name, label, opts, rows in batches():
        names.add(name)
        worlds.update(r['seed'] for r in rows)
        emit([name, label], label['pilot'], label['rival'], opts, rows)
    check(len(names) == 384 and len(worlds) == 8928, 'panel geometry')
    return dict(games=95232, batches=len(names), worlds=len(worlds), seeds=list(SEEDS),
                lineage=list(COMMON), writers=WRITERS, schedule_sha256=stream.hexdigest(),
                actors=PATHS, pilots=[list(t) for t in PROBES])


if __name__ == '__main__':
    value = fingerprint()['schedule_sha256']
    print(value)
    check(value == SCHEDULE, 'schedule drift')

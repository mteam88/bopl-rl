"""B01: post-H01 development fixture. No weights, results or device access."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from defense import panel as p
from response.run import canonical, require
from scratch_bridge import score as s
from transfer_panel import fixture as f

BASE = p.BASE
BASE_ID = ('b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e',
           'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f')
FLAGS = {'legacy': 0, 'direct': 5, 'long': 0, 'directlong': 5}
validated = p.validated  # Task metadata is identical for flags 0/5; check actual flags separately.


def candidate(arm, seed, rung):
    require(arm in s.ARMS and seed in s.SEEDS and rung in s.RUNGS, 'unknown checkpoint')
    return f.A/'horizon01'/f'{arm}_{seed}'/f'checkpoints/policy-{rung*4//3:09d}-ema.bin'


def scenarios():
    pool = p.teacher.POOL
    mix = f.lineups(p.MIX)
    n = len(s.MAPS)
    require(n == p.N and len(pool) == 35 and len(mix) == len({tuple(sorted(k)) for k in mix}) == 21
            and all(len(k) == 3 and set(k) <= set(pool) for k in mix), 'catalogue drift')
    for i, seed in enumerate(s.SEEDS):
        for j, cell in enumerate(s.CELLS):
            rng = random.Random(f'B01:{seed}:{cell}')
            if cell == 'iid':
                deals = [(rng.choices(pool, k=3), rng.choices(pool, k=3)) for _ in s.MAPS]
            else:
                # Balance authored multisets across maps and seed schedules, including repeated IDs.
                deals = [rng.sample(sorted(set(permutations(mix[(i*n+m) % len(mix)]))), 2) for m in s.MAPS]
                rng.shuffle(deals)
            for block in s.BLOCKS:
                base = 192_000_000 + 1000*(4*i + 2*j + block)
                kw = dict(seed_base=base, pairs=n, maps=list(s.MAPS), n_slots=2*n, n_threads=10,
                          swap_kits=False, delay_a=0, delay_b=0, max_ticks=10800, use_bf16=False,
                          temp_a=[1.]*3, temp_b=[1.]*3)
                # Pair order changes with the world stream; reverse kit ownership by MAP.
                order = [r['map'] for r in f.schedule(dict(kw, a_kits=[[2]*3], b_kits=[[2]*3]))[0][::2]]
                kw.update(a_kits=[list(deals[m][block]) for m in order],
                          b_kits=[list(deals[m][1-block]) for m in order])
                yield dict(seed=seed, cell=cell, block=block), kw


def batches():
    for scene, kw in scenarios():
        for arm in s.ARMS:
            for rung in s.RUNGS:
                label = dict(scene, arm=arm, rung=rung)
                name = '{seed}_{cell}_{block}_{arm}_{rung}'.format(**label)
                yield name, label, candidate(arm, scene['seed'], rung), BASE, kw


def fingerprint():
    h, ids = sha256(), []
    for scene, kw in scenarios():
        base = kw['seed_base']
        for flags in sorted(set(FLAGS.values())):
            rows, tasks = f.schedule(kw, flags)
            h.update(canonical([scene, kw, base*13+1, base*17+2, flags, rows]))
            h.update(bytes(tasks))
    for name, label, a, b, _ in batches():
        ids.append([name, label, str(a.relative_to(f.ROOT)), FLAGS[label['arm']], str(b.relative_to(f.ROOT)), BASE_ID])
    require(len(ids) == 64 and 2*p.N*len(ids) == s.GAMES, 'batch count')
    return dict(games=s.GAMES, schedule_sha256=h.hexdigest(), batch_sha256=sha256(canonical(ids)).hexdigest())


def compact(label, row):
    if FLAGS[label['arm']] == 5:
        b = row['behavior']
        require(all(type(b[k]) is int and b[k] == 0 for k in ('latched_a', 'hold_gt0_a', 'chords_a')),
                'direct control leak')
    return p.compact(label, row)


if __name__ == '__main__':
    print(canonical(fingerprint()).decode(), end='')

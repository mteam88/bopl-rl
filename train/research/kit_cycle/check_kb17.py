"""Independent KB17 schedule, closed training inputs and complete archive checks."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

import check_kb13 as opening
import check_kb15 as parent
from check_kb15 import c, full, old

ROOT = c.ROOT/'kb17'
BASE = 649000000
PARENT = '11ddba3681d90730fbb9c169603c36f5551efa2a4c9dfac5beacfaa1ac351afc'
KB15 = '7faaddfe26774febe2fabec48f144c9dba8c28fa46b36c6e0c4898a97957b8b9'
KC15 = '19f524537b532a2a880306b5fd5e5801d9df64ead2be8620bf4dc3fd27959c1e'
KS08 = '5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343'
SCHEDULE = '225b0c292dfe889e0b94c28bc37b0b6d7fc3bf8cc0aae9810f36925ee0f32d10'
PILOTS = ('mixed7', 'ordinary7', 'mixed8', 'ordinary8')
FILES = ('KB17.md', 'kb17.py', 'kb17_metrics.py', 'check_kb17.py', 'check_kb17_score.py',
         'test_kb17.py', 'test_check_kb17.py', 'test_kb17_score.py')


def training(index):
    folder = c.ROOT/f'ks0{index}'
    assert c.sha(folder/'complete.json') == {7: opening.KS07, 8: KS08}[index]
    done = c.load(folder/'complete.json')
    assert c.sha(folder/'plan.json') == done['allocation']
    plan = c.load(folder/'plan.json')
    assert plan['pin'] == sha256(c.canonical(plan['spec'])+b'\n').hexdigest()
    return plan, done


def pilot_orders():
    # Generate the Cartesian products of included and excluded slot IDs
    # separately, then intersect on unordered triples.
    tables = training(7)[0]['spec']['tables']
    second = training(8)[0]['spec']['tables']
    pool = set(c.POOL)
    eligible = pool - {16, 28, 14, 4, 37, 26, 9, 20, 2, 6, 11}
    assert len(pool) == 35 and len(eligible) == 24
    forbidden = set()
    for name in ('ordinary', 'mixed'):
        rows = tables[name]
        assert len(rows) == 256 and rows == second[name]
        forbidden.update(tuple(sorted(row[:3])) for row in rows)
    assert all({row[i] for row in tables['ordinary']} == pool for i in range(3))
    slots = [{row[i] for row in tables['mixed']} for i in range(3)]
    assert sum(map(len, slots)) == 81 and set.union(*slots) == pool
    options = []
    for supported in (True, False):
        orders = defaultdict(list)
        choices = [sorted(eligible & s if supported else eligible - s) for s in slots]
        for order in product(*choices):
            key = tuple(sorted(order))
            if len(set(key)) == 3 and key not in forbidden:
                orders[key].append(list(order))
        options.append(orders)
    keys = sorted(options[0].keys() & options[1].keys())
    assert len(keys) == 292
    rng = np.random.default_rng(BASE+100000)
    for idx in rng.permutation(len(keys))[:248]:
        choices = [orders[keys[idx]] for orders in options]
        yield [rows[rng.integers(len(rows))] for rows in choices]


def fixtures():
    pilots = list(pilot_orders())
    excluded = opening.exclusions()
    assert len(excluded) == 290
    for block in range(4):
        rival = old.RIVALS[block % 2]
        writer = 48 if rival == 'r2' else 112
        seed = BASE + 1000*block
        rng = np.random.default_rng(seed)
        enemy = []
        while len(enemy) < 124:
            triple = rng.choice(c.POOL, 3).tolist()
            if tuple(sorted(triple)) not in excluded:
                enemy.append(triple)
        maps = old.maps(seed)
        for idx, condition in enumerate(('supported', 'missing')):
            kits = [pilots[124*(block//2)+m][idx] for m in maps]
            digest = sha256()
            for j, (m, a, b) in enumerate(zip(maps, kits, enemy, strict=True)):
                for side, ids, x, y in [(0, a+b, 112, writer), (1, b+a, writer, 112)]:
                    digest.update(struct.pack('<III7B9xii', seed+j, m, 10800, side, *ids, x, y))
            kw = dict(pairs=124, seed_base=seed, n_slots=248, n_threads=1, max_ticks=10800,
                      maps=list(range(124)), swap_kits=False, a_kits=kits, b_kits=enemy,
                      use_bf16=False, delay_a=0, delay_b=0, temp_a=[1.]*3, temp_b=[1.]*3)
            for pilot in PILOTS:
                yield [f'b{block}_{condition}_{pilot}', pilot, rival, condition, kw, digest.hexdigest()]


def actors(source):
    paths = {key: source['paths'][key] for key in old.RIVALS}
    models = {key: source['models'][key] for key in old.RIVALS}
    for idx, panel, digest, seed in [(7, 'kc13', opening.KC13, 149021), (8, 'kc15', KC15, 156731)]:
        plan, done = training(idx)
        previous = c.load(c.ROOT/panel/'plan.json')
        assert sha256(c.canonical(previous)).hexdigest() == digest
        assert previous['kc'] == plan['pin'] and previous['ks'] == c.sha(c.ROOT/f'ks0{idx}/complete.json')
        for arm in ('mixed', 'ordinary'):
            key = arm+str(idx)
            root = c.ROOT/f'ks0{idx}'/arm
            assert c.sha(root/'receipt.json') == done['records'][arm]
            rec = c.load(root/'receipt.json')
            assert (rec['pin'], rec['seed'], rec['updates']) == (plan['pin'], seed, 28000)
            assert rec['initial']['sha256'] == c.FIXED['founder'][1]
            assert (rec['learner_steps'], rec['physical_steps']) == (688128000, 1376256000)
            path = root/'train/checkpoints/policy-1376256000.bin'
            paths[key] = str(path)
            assert paths[key] == previous['paths'][arm] == rec['path']
            models[key] = [rec['endpoint'][k] for k in ('sha256', 'metadata_sha256')]
            assert models[key] == previous['models'][arm]
            assert models[key] == [c.sha(path), c.sha(Path(str(path)+'.json'))]
            assert c.load(Path(str(path)+'.json'))['weights_sha256'] == models[key][0]
    assert len({x[0] for x in models.values()}) == 6
    assert models['mixed7'] == source['models']['mixed']
    return paths, models


def validate_plan(plan, pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(parent.ROOT/'complete.json') == KB15
    done = c.load(parent.ROOT/'complete.json')
    assert done['pin'] == PARENT and done['report'] == c.sha(parent.ROOT/'report.json')
    source = c.load(parent.ROOT/'plan.json')
    parent.validate_plan(source, PARENT)
    files = dict(source['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    paths, models = actors(source)
    tasks = list(fixtures())
    assert sha256(c.canonical(tasks)).hexdigest() == SCHEDULE
    expected = dict(source, study='KB17', parent=PARENT, kb15=KB15, kc15=KC15, files=files,
                    tasks=tasks, paths=paths, models=models,
                    env=dict(source['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan) == c.canonical(expected)


def records(hashes):
    tasks = list(fixtures())
    assert {p.stem for p in ROOT.glob('*.npz')} == set(hashes) == {row[0] for row in tasks}
    for name, pilot, rival, condition, kw, _ in tasks:
        raw = full.read(ROOT/(name+'.npz'), hashes[name])
        base = kw['seed_base']
        assert np.array_equal(raw['tape'][0, :, 6:9], np.repeat(kw['a_kits'], 2, axis=0))
        for lane, m in enumerate(np.repeat(old.maps(base), 2)):
            yield dict(block=(base-BASE)//1000, pilot=pilot, rival=rival, condition=condition,
                       map=int(m), side=lane % 2, ticks=int(raw['ticks'][lane]),
                       outcome=old.OUTCOMES[raw['result'][lane]])


def verify(pin, seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions required')
    close = ROOT/'complete.json'
    assert c.sha(close) == seal
    receipt, plan = c.load(close), c.load(ROOT/'plan.json')
    assert set(receipt) == {'pin', 'batches', 'report'} and receipt['pin'] == pin
    validate_plan(plan, pin)
    assert c.sha(ROOT/'report.json') == receipt['report']
    from check_kb17_score import reconstruct
    result = reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'), result)
    assert c.sha(close) == seal and c.sha(ROOT/'report.json') == receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json')) == c.canonical(plan)
    return dict(pin=pin, seal=seal, report=receipt['report'], games=result['games'], all=result['groups']['all'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))

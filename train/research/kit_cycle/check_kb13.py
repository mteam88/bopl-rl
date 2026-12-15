"""Independent KB13 reconstruction from sealed opening tapes. No simulator imports."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random
import struct
import sys
from unittest.mock import patch

import numpy as np

import check_kb04 as old
from check_kb04 import c, RIVALS

ROOT = c.ROOT/'kb13'
BASE = 642000000
SCHEDULE = '84cd7b19b9a7103d6f528bea9c336e4e2fe9e04b65a64baed6c7e0b60597a7a4'
KS07 = '4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8'
KB04 = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
KC13 = 'b2104eee1663f35d163e29573e3c7f753d6c3d2e9d4c53b7f7db312b29cce99b'
RECEIPT = 'e350bc7799e2dea6a5d570e85fdc3b3d974b78c956afe20257a29767d846949b'
SCORE = 'b1a78cb7165a90b4594db76752503451789b439fa4687a23dca4ca504bd2b50a'
FILES = ('KB13.md','kb13.py','kb13_metrics.py','check_kb13.py','test_kb13.py','test_check_kb13.py')
PILOTS = ('ordinary','mixed','blend')
ORDERS = tuple(permutations((16,28,14)))
COUNTER = (3,2,10)
ABILITIES = {16:'roll',28:'beam',14:'platform'}
OUTCOMES = {'a':'wins','b':'losses','draw':'draws','ongoing':'ongoing'}
FIELDS = (*OUTCOMES.values(), *ABILITIES.values(), 'none','unknown','multiple','multi_pressed',
          'contested','earliest','roll_contested','roll_won','roll_before_rival','beam_before_rival',
          'platform_before_rival','request','request_multi','request_blank')
PAIRS = (('mixed','blend'),('mixed','ordinary'),('blend','ordinary'))


def exclusions():
    excluded = c.exclusions()
    rng = random.Random('KS05:defenders')
    assert len(excluded) == 98
    while len(excluded) < 290:
        excluded.add(tuple(sorted(rng.choices(c.POOL, k=3))))
    return excluded


def fixtures():
    excluded = exclusions()
    for i,rival in enumerate(RIVALS):
        base = BASE + 1000*i
        rng = np.random.default_rng(base)
        draws = []
        while len(draws) < 124:
            kit = rng.choice(c.POOL, 3).tolist()
            if tuple(sorted(kit)) not in excluded:
                draws.append(kit)
        writer = 48 if rival == 'r2' else 112
        levels = old.maps(base)
        for condition,right in [('random',draws), ('counter',[list(COUNTER)]*124)]:
            for order,kit in enumerate(ORDERS):
                left = list(kit)
                digest = sha256()
                for j,(m,enemy) in enumerate(zip(levels,right,strict=True)):
                    for side,loadout,a,b in [(0,left+enemy,112,writer),(1,enemy+left,writer,112)]:
                        digest.update(struct.pack('<III7B9xii',base+j,m,10800,side,*loadout,a,b))
                kw = dict(pairs=124,seed_base=base,n_slots=248,n_threads=1,max_ticks=10800,
                          maps=list(range(124)),swap_kits=False,a_kits=[left]*124,b_kits=right,
                          use_bf16=False,delay_a=0,delay_b=0,temp_a=[1.]*3,temp_b=[1.]*3)
                for pilot in PILOTS:
                    yield [f'{rival}_{condition}_{order}_{pilot}',pilot,rival,order,kw,digest.hexdigest()]


def actors(parent):
    panel = c.ROOT/'kc13'
    previous = c.load(panel/'plan.json')
    assert sha256(c.canonical(previous)).hexdigest() == KC13 and previous['ks'] == KS07
    assert c.sha(panel/'receipt.json') == RECEIPT and c.sha(panel/'score.json') == SCORE
    root = c.ROOT/'ks07'
    assert c.sha(root/'complete.json') == KS07
    done = c.load(root/'complete.json')
    assert c.sha(root/'plan.json') == done['allocation']
    assert c.load(root/'plan.json')['pin'] == previous['kc']
    paths = {name:parent['paths'][name] for name in RIVALS}
    models = {name:parent['models'][name] for name in RIVALS}
    founder = c.ROOT/c.FIXED['founder'][0]
    assert str(founder) == previous['paths']['founder'] and c.sha(founder) == c.FIXED['founder'][1]
    for name in ('mixed','ordinary'):
        file = root/name/'receipt.json'
        assert c.sha(file) == done['records'][name]
        rec = c.load(file)
        assert (rec['pin'],rec['seed'],rec['updates']) == (previous['kc'],149021,28000)
        assert (rec['learner_steps'],rec['physical_steps']) == (688128000,1376256000)
        assert rec['initial']['sha256'] == c.FIXED['founder'][1]
        paths[name] = str(root/name/'train/checkpoints/policy-1376256000.bin')
        assert rec['path'] == paths[name]
        models[name] = [rec['endpoint'][key] for key in ('sha256','metadata_sha256')]
    # This separate control was frozen before KC13. Recompute it from both sources.
    path = c.ROOT/'kc12-controls/blend.bin'
    a,b = [np.fromfile(x,dtype='<f4') for x in (founder,paths['mixed'])]
    assert a.shape == b.shape and a.size > 0
    midpoint = (a+b)*np.float32(.5)
    assert np.isfinite(midpoint).all() and midpoint.tobytes() == path.read_bytes()
    paths['blend'],models['blend'] = str(path),previous['models']['blend']
    for key in PILOTS:
        assert (paths[key],models[key]) == (previous['paths'][key],previous['models'][key])
    for key,model in paths.items():
        assert models[key] == [c.sha(Path(model+suffix)) for suffix in ('','.json')]
        assert c.load(Path(model+'.json'))['weights_sha256'] == models[key][0]
    assert len({v[0] for v in models.values()}) == 5
    return paths,models


def validate_plan(plan,pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert c.sha(old.ROOT/'complete.json') == KB04
    parent,receipt = c.load(old.ROOT/'plan.json'),c.load(old.ROOT/'complete.json')
    old.validate_plan(parent,receipt['pin'])
    old.parity(parent,receipt)
    assert c.sha(old.ROOT/'report.json') == receipt['report']
    paths,models = actors(parent)
    files = dict(parent['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    tasks = list(fixtures())
    assert sha256(c.canonical(tasks)).hexdigest() == SCHEDULE
    expected = dict(parent,study='KB13',kc13=KC13,kb04=KB04,receipt=RECEIPT,score=SCORE,
                    tasks=tasks,files=files,env=dict(parent['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs')),
                    paths=paths,models=models)
    assert c.canonical(plan) == c.canonical(expected)


def parity(plan,receipt):
    with patch.multiple(old,BASE=BASE,PILOTS=PILOTS):
        old.parity(plan,receipt)


def records(hashes):
    with patch.multiple(old,ROOT=ROOT,fixtures=fixtures):
        yield from old.records(hashes)


def events(game):
    tape,kit = game['tape'],tuple(game['kit'])
    result = Counter({OUTCOMES[game['outcome']]:1})
    requested = np.flatnonzero(tape[:,1] & 14)
    if len(requested):
        req = tape[requested[0]]
        result['request'] = 1
        result['request_multi'] = int((int(req[1]) >> 1).bit_count() > 1)
        result['request_blank'] = int(not req[12:15].any())
    fired = np.flatnonzero(tape[:,12:15].any(1))
    if not len(fired):
        result['none'] = 1
        return result
    first = fired[0]
    row = tape[first]
    if tuple(row[6:9]) != kit:
        result['unknown'] = 1
        return result
    if row[12:15].sum() != 1:
        result['multiple'] = 1
        return result
    slot = int(row[12:15].argmax())
    name = ABILITIES[kit[slot]]
    result[name] = 1
    if not tape[:first+1,17:20].any():
        result[name+'_before_rival'] = 1
    held = int(row[1]) >> 1
    result['multi_pressed'] = int(held.bit_count() > 1)
    ready = held & int(row[9:12] @ [1,2,4])
    if ready.bit_count() >= 2:
        result['contested'] = 1
        result['earliest'] = int((ready & -ready) == 1 << slot)
        if ready & (1 << kit.index(16)):
            result['roll_contested'] = 1
            result['roll_won'] = int(name == 'roll')
    return result


def estimate(values,n,multiplier):
    total = int(values.sum())
    spread = ((124*int(values@values)-total**2)/123)**.5
    return [multiplier*total/n,1.96*multiplier*spread/n]


def reconstruct(stream):
    cells = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:np.zeros(124,np.int64))))
    seen,worlds,opponents = set(),{},{}
    excluded = exclusions()
    for game in stream:
        pilot,rival,order,m,side = (game[k] for k in ('pilot','rival','order','map','side'))
        assert pilot in PILOTS and rival in RIVALS and 0<=order<6 and 0<=m<124 and side in (0,1)
        assert tuple(game['kit']) == ORDERS[order]
        enemy = tuple(game['enemy'])
        condition = 'counter' if enemy == COUNTER else 'random'
        if condition == 'random':
            assert len(enemy) == 3 and tuple(sorted(enemy)) not in excluded
        key = condition,pilot,rival,order,m,side
        assert key not in seen
        seen.add(key)
        seed = game['seed']
        assert worlds.setdefault(seed,(rival,m)) == (rival,m)
        assert opponents.setdefault((seed,condition),enemy) == enemy
        result = events(game)
        result['starts'] = 1
        for suffix in ('all',rival,f'order{order}',f'seat{side}'):
            for field,n in result.items():
                cells[condition,suffix][pilot][field][m] += n
    assert len(seen) == 17856 and len(cells) == 22 and len(worlds) == 248 and len(opponents) == 496

    groups,differences = {},{}
    for (condition,suffix),by_pilot in cells.items():
        label = condition+'/'+suffix
        n = int(by_pilot['mixed']['starts'].sum())
        pilots = {}
        for pilot in PILOTS:
            fields = by_pilot[pilot]
            assert (124*fields['starts'] == n).all()
            fields['early_pp'] = fields['wins']-fields['losses']
            row = pilots[pilot] = {k:int(fields[k].sum()) for k in FIELDS}
            row['early_pp'] = 50*int(fields['early_pp'].sum())/n
        deltas = {}
        for a,b in PAIRS:
            pair = a+'-'+b
            values = differences[condition,suffix,pair] = {}
            deltas[pair] = {}
            for field in (*FIELDS,'early_pp'):
                values[field] = by_pilot[a][field]-by_pilot[b][field]
                deltas[pair][field] = estimate(values[field],n,50 if field == 'early_pp' else 100)
        groups[label] = dict(starts=n,pilots=pilots,deltas_pp=deltas)
    interactions = {}
    for condition,suffix in cells:
        if condition != 'counter':
            continue
        n = groups['counter/'+suffix]['starts']
        assert n == groups['random/'+suffix]['starts']
        interactions[suffix] = {}
        for a,b in PAIRS:
            pair = a+'-'+b
            left,right = (differences[k,suffix,pair] for k in ('counter','random'))
            interactions[suffix][pair] = {field:estimate(left[field]-right[field],n,50 if field == 'early_pp' else 100)
                                          for field in left}
    return dict(games=len(seen), groups=groups, interactions_pp=interactions)


def verify(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions enabled')
    close = ROOT/'complete.json'
    assert c.sha(close) == seal
    rec,plan = c.load(close),c.load(ROOT/'plan.json')
    assert set(rec) == {'pin','report','parity','batches'}
    assert rec['pin'] == pin and rec['report'] == c.sha(ROOT/'report.json')
    validate_plan(plan,pin)
    parity(plan,rec)
    expected = reconstruct(records(rec['batches']))
    old.compare(c.load(ROOT/'report.json'),expected)
    assert c.sha(close) == seal and c.sha(ROOT/'report.json') == rec['report']
    assert c.canonical(c.load(ROOT/'plan.json')) == c.canonical(plan)
    return dict(pin=pin,seal=seal,report=rec['report'],games=expected['games'],
                interactions_pp=expected['interactions_pp']['all'])


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]),allow_nan=False,indent=2))

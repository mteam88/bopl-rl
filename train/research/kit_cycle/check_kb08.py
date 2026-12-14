"""Independent KB08 reconstruction from sealed archives. No simulator imports."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import os
import random
import struct
import sys
from unittest.mock import patch

import numpy as np

import check_kb04 as old
from check_kb04 import c, RIVALS

ROOT = c.ROOT/'kb08'
BASE = 635000000
KS06 = '8dd45b94442f0e868d84f956dd3099a18a16557411b623a9c556f0f9c10b1149'
KB04 = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
FILES = ('KB08.md','kb08.py','kb08_metrics.py','check_kb08.py','test_kb08.py','test_check_kb08.py')
PILOTS = ('ordinary','mixed')
ORDERS = tuple(permutations((9,20,2)))
ABILITIES = {9:'rock',20:'meteor',2:'dash'}
OUTCOMES = {'a':'wins','b':'losses','draw':'draws','ongoing':'ongoing'}
FIELDS = ('starts',*OUTCOMES.values(),*ABILITIES.values(),'none','unknown','multiple',
          'multi_pressed','contested','earliest','dash_contested','dash_won')
CONTRASTS = ('early_pp','dash','rock','meteor','multi_pressed','contested','dash_contested','dash_won')


def fixtures():
    # Independently regenerate KS05's additions as in check_kc10.exclusions.
    excluded = c.exclusions()
    rng = random.Random('KS05:defenders')
    assert len(excluded)==98
    while len(excluded)<290:
        excluded.add(tuple(sorted(rng.choices(c.POOL,k=3))))
    for i,rival in enumerate(RIVALS):
        base = BASE+1000*i
        rng = np.random.default_rng(base)
        right = []
        while len(right)<124:
            kit = rng.choice(c.POOL,3).tolist()
            if tuple(sorted(kit)) not in excluded:
                right.append(kit)
        writer = 48 if rival=='r2' else 112
        levels = old.maps(base)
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
                yield [f'{rival}_{order}_{pilot}',pilot,rival,order,kw,digest.hexdigest()]


def actors(parent):
    root = c.ROOT/'ks06'
    assert c.sha(root/'complete.json')==KS06
    done = c.load(root/'complete.json')
    assert c.sha(root/'plan.json')==done['allocation']
    pin = c.load(root/'plan.json')['pin']
    paths = {name:parent['paths'][name] for name in RIVALS}
    models = {name:parent['models'][name] for name in RIVALS}
    for name in PILOTS:
        path = root/name/'receipt.json'
        assert c.sha(path)==done['records'][name]
        rec = c.load(path)
        assert (rec['pin'],rec['updates'],rec['seed'],rec['learner_steps'])==(pin,20000,141619,491520000)
        model = root/name/'train/checkpoints/policy-983040000.bin'
        side = model.with_suffix('.bin.json')
        assert rec['path']==str(model)
        paths[name] = str(model)
        models[name] = [c.sha(model),c.sha(side)]
        assert models[name]==[rec['endpoint'][k] for k in ('sha256','metadata_sha256')]
        assert c.load(side)['weights_sha256']==models[name][0]
    assert len({v[0] for v in models.values()})==4
    return paths,models


def validate_plan(plan,pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest()==pin
    assert c.sha(old.ROOT/'complete.json')==KB04
    parent,receipt = c.load(old.ROOT/'plan.json'),c.load(old.ROOT/'complete.json')
    old.validate_plan(parent,receipt['pin'])
    old.parity(parent,receipt)
    assert c.sha(old.ROOT/'report.json')==receipt['report']
    paths,models = actors(parent)
    files = dict(parent['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    expected = dict(parent,study='KB08',ks06=KS06,kb04=KB04,tasks=list(fixtures()),files=files,
                    env=dict(parent['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs')),paths=paths,models=models)
    assert c.canonical(plan)==c.canonical(expected)


def parity(plan,receipt):
    with patch.multiple(old,BASE=BASE,PILOTS=PILOTS):
        old.parity(plan,receipt)


def records(hashes):
    with patch.multiple(old,ROOT=ROOT,fixtures=fixtures):
        yield from old.records(hashes)


def events(game):
    rows,kit = game['tape'],game['kit']
    out = Counter(starts=1)
    out[OUTCOMES[game['outcome']]] += 1
    ix = np.flatnonzero(rows[:,12:15].any(1))
    if not ix.size:
        out['none'] = 1
        return out
    row = rows[ix[0]]
    if tuple(row[6:9])!=tuple(kit):
        out['unknown'] = 1
        return out
    if row[12:15].sum()!=1:
        out['multiple'] = 1
        return out
    slot = int(row[12:15].argmax())
    out[ABILITIES[kit[slot]]] = 1
    held = int(row[1])>>1
    out['multi_pressed'] = int(held.bit_count()>=2)
    choices = [i for i in range(3) if held&(1<<i) and row[9+i]]
    if len(choices)>=2:
        out['contested'] = 1
        out['earliest'] = int(slot==choices[0])
        if kit.index(2) in choices:
            out['dash_contested'] = 1
            out['dash_won'] = int(kit[slot]==2)
    return out


def estimate(values,n,multiplier):
    total = int(values.sum())
    spread = ((124*int(values@values)-total**2)/123)**.5
    return [multiplier*total/n,1.96*multiplier*spread/n]


def reconstruct(stream):
    # Accumulate map counts before differencing Dash positions.
    cells = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:np.zeros(124,np.int64))))
    seen = set()
    for game in stream:
        pilot,rival,order,m,side = (game[k] for k in ('pilot','rival','order','map','side'))
        assert pilot in PILOTS and rival in RIVALS and 0<=order<6 and 0<=m<124 and side in (0,1)
        assert tuple(game['kit'])==ORDERS[order]
        key = pilot,rival,order,m,side
        assert key not in seen
        seen.add(key)
        result = events(game)
        for label in ('all',rival,f'order{order}',f'dash{game["kit"].index(2)}',f'seat{side}'):
            for field,n in result.items():
                cells[label][pilot][field][m] += n
    assert len(seen)==5952 and len(cells)==14
    groups,contrasts = {},{}
    for label,actors_by_label in cells.items():
        groups[label] = {}
        for pilot in PILOTS:
            fields = actors_by_label[pilot]
            row = groups[label][pilot] = {k:int(fields[k].sum()) for k in FIELDS}
            assert (124*fields['starts']==row['starts']).all()
            fields['early_pp'] = fields['wins']-fields['losses']
            row['early_pp'] = estimate(fields['early_pp'],row['starts'],50)
    for pilot in PILOTS:
        a,b = (cells[label][pilot] for label in ('dash0','dash2'))
        assert a['starts'].sum()==b['starts'].sum()==992
        contrasts[pilot] = {k:estimate(a[k]-b[k],992,50 if k=='early_pp' else 100) for k in CONTRASTS}
    return dict(games=len(seen),groups=groups,contrasts=contrasts)


def verify(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    close = ROOT/'complete.json'
    assert c.sha(close)==seal
    rec,plan = c.load(close),c.load(ROOT/'plan.json')
    assert set(rec)=={'pin','report','parity','batches'}
    assert rec['pin']==pin and rec['report']==c.sha(ROOT/'report.json')
    validate_plan(plan,pin)
    parity(plan,rec)
    expected = reconstruct(records(rec['batches']))
    old.compare(c.load(ROOT/'report.json'),expected)
    assert c.sha(close)==seal and c.sha(ROOT/'report.json')==rec['report']
    assert c.canonical(c.load(ROOT/'plan.json'))==c.canonical(plan)
    return dict(pin=pin,seal=seal,report=rec['report'],games=expected['games'],contrasts=expected['contrasts'])


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),allow_nan=False,indent=2))

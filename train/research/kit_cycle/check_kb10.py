"""Independent KB10 assignment, integrity and full-game audit. No simulator imports."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import numpy as np

import check_kb09 as prior
from check_kb09 import c, old, prior as opening

ROOT = c.ROOT/'kb10'
BASE = 637000000
PARENT = '95172cc51fa89bb0339a268a13abd34130c3a4e47556074e8b2e1e7dcd4fadce'
KB09 = 'af3b33f4a6ee1bde96cb4c12e02b97dcf2b9db8595f1aa0faed6ef920eab3783'
FILES = ('KB10.md','kb10.py','kb10_metrics.py','check_kb10.py','check_kb10_score.py',
         'test_kb10.py','test_check_kb10.py','test_check_kb10_score.py','kb06.py',
         'kb06_trigger.py','kb06_metrics.py','check_kb06.py','check_kc09.py','check_kc10.py',
         'drill_exit.py','kb04_follow.py')
ARMS = ('base','early')


def fixtures():
    # Materialize before restoring the old assignment. No KB10 runner imports.
    with patch.multiple(opening, BASE=BASE, PILOTS=('mixed',)):
        tasks = list(opening.fixtures())
    return iter(tasks)


def validate_plan(plan,pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest()==pin
    assert c.sha(prior.ROOT/'complete.json')==KB09
    parent = c.load(prior.ROOT/'plan.json')
    prior.validate_plan(parent,PARENT)
    source = c.load(opening.ROOT/'plan.json')
    opening.validate_plan(source,prior.PARENT)
    for root,expected in [(prior.ROOT,PARENT),(opening.ROOT,prior.PARENT)]:
        receipt = c.load(root/'complete.json')
        assert receipt['pin']==expected and receipt['report']==c.sha(root/'report.json')
    opening.parity(source,c.load(opening.ROOT/'complete.json'))
    files = {**source['files'], **parent['files']}
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    expected = dict(source,study='KB10',kb09=KB09,parent=PARENT,tasks=list(fixtures()),files=files,
                    env=dict(source['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    for field in ('paths','models'):
        expected[field] = {key:source[field][key] for key in ('mixed',*opening.RIVALS)}
    assert c.canonical(plan)==c.canonical(expected)


def validate_tape(tape,ticks,result):
    assert all(x.dtype==np.int32 for x in (tape,ticks,result))
    assert tape.shape==(2700,248,24) and ticks.shape==result.shape==(248,)
    assert ((ticks>=1)&(ticks<=10800)).all() and np.isin(result,[0,1,2]).all()
    assert (result[ticks==10800]==2).all()
    live = 4*np.arange(2700)[:,None]<ticks
    assert (tape[~live]==-1).all()
    for start in (0,3):
        old.validate_actions(tape,live,start)
    ids = tape[:,:,6:9][live]
    assert ((ids==-1)|((ids>=1)&(ids<39))).all()
    assert np.isin(tape[:,:,9:12][live],[0,1]).all()
    assert (tape[:,:,12:22][live]>=0).all()


def read(path,expected):
    assert c.sha(path)==expected
    with np.load(path,allow_pickle=False) as batch:
        assert sorted(batch.files)==['result','tape','ticks']
        data = dict(batch)
    validate_tape(**data)
    return data


def validate_pair(base,early,kit):
    # The frozen scalar KB09 reader stops at the first activation and checks
    # legality of BOTH alternatives. Only the earlier one is admissible here.
    t,other = prior.trigger(base['tape'],kit)
    ability = None if t<0 else min((2,other),key=kit.index)
    prior.validate_branch(dict(base,kit=kit),early,t,ability)
    return t


def records(hashes):
    assert {p.stem for p in ROOT.glob('*.npz')}==set(hashes)=={
        name+'_'+arm for name,*_ in fixtures() for arm in ARMS}
    for name,_,rival,order,kw,_ in fixtures():
        raw = {}
        for arm in ARMS:
            stem = name+'_'+arm
            raw[arm] = read(ROOT/(stem+'.npz'),hashes[stem])
        for j,m in enumerate(old.maps(kw['seed_base'])):
            kit = kw['a_kits'][j]
            for side in (0,1):
                lane = 2*j+side
                games = {}
                for key,arm in raw.items():
                    ticks = int(arm['ticks'][lane])
                    games[key] = dict(tape=arm['tape'][:(ticks+3)//4,lane],ticks=ticks,
                                      outcome=old.OUTCOMES[arm['result'][lane]])
                root = validate_pair(games['base'],games['early'],kit)
                yield dict(rival=rival,map=m,side=side,order=order,kit=kit,root=root,**games)


def verify(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions required')
    from check_kb10_score import reconstruct
    close = ROOT/'complete.json'
    assert c.sha(close)==seal
    receipt,plan = c.load(close),c.load(ROOT/'plan.json')
    assert set(receipt)=={'pin','batches','report'} and receipt['pin']==pin
    validate_plan(plan,pin)
    assert c.sha(ROOT/'report.json')==receipt['report']
    result = reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'),result)
    assert c.sha(close)==seal and c.sha(ROOT/'report.json')==receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json'))==c.canonical(plan)
    return dict(pin=pin,seal=seal,report=receipt['report'],games=result['games'],all=result['groups']['all'])


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

"""Independent CPU reader for closed KB07 release-angle games. No simulator imports."""
from hashlib import sha256
import json
import os
import sys
from unittest.mock import patch

import numpy as np

import check_kb06 as prior
from check_kb06 import ARMS, c, old

ROOT = c.ROOT/'kb07'
BASE = 634000000
PARENT = '4131cba7a2326514c049c87e5ecb2fe2cc85d25436ce6bca0ee827b5500f5760'
KB06 = 'c4afe984b4b55a2fc3ec46befd25997e0c149ce02e1829476ad9505afd49bcac'
FILES = ('KB07.md','kb07.py','check_kb07.py','test_kb07.py','test_check_kb07.py')


def fixtures():
    # Resolve every task before restoring the seed used by the parent verifier.
    with patch.object(prior,'BASE',BASE):
        tasks = list(prior.fixtures())
    return iter(tasks)


def validate_plan(plan,pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest()==pin
    assert c.sha(prior.ROOT/'complete.json')==KB06
    parent,receipt = c.load(prior.ROOT/'plan.json'),c.load(prior.ROOT/'complete.json')
    assert receipt['pin']==PARENT and receipt['report']==c.sha(prior.ROOT/'report.json')
    prior.validate_plan(parent,PARENT)
    files = dict(parent['files'])
    for name in FILES:
        path = c.HERE/name
        files[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    expected = dict(parent,study='KB07',kb06=KB06,kb06_pin=PARENT,files=files,tasks=list(fixtures()),
                    env=dict(parent['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan)==c.canonical(expected)


def trigger(tape,active,target,kit):
    """Inspect only the release immediately after the first original Bow slot activation."""
    bow = kit.index(4)
    candidates = np.flatnonzero(tape[:149,12+bow]>0)
    if not len(candidates):
        return -1
    i = int(candidates[0])
    j = i+1
    if j>=len(tape) or tape[i,12:15].sum()!=1:
        return -1
    if (active[i:j+1]<0).any() or not (tape[i:j+1,6:9]==kit).all():
        return -1
    bit = 2<<bow
    if not tape[i,1]&bit or tape[i,2]!=0 or tape[j,1]&bit:
        return -1
    return j if target[j]>0 and tape[j,0]!=target[j] else -1


def validate_branch(base,add,t):
    if t<0:
        assert all(np.array_equal(v,add[k]) for k,v in base.items())
        return
    a,b = base['tape'],add['tape']
    assert len(b)>t and np.array_equal(a[:t],b[:t])
    for key in ('active','target'):
        assert np.array_equal(base[key][:t+1],add[key][:t+1])
    # Only the pilot's angle changes. Fields 12:22 are observed after the step.
    assert a[t,0]!=b[t,0]==base['target'][t]
    assert np.array_equal(a[t,1:12],b[t,1:12]) and np.array_equal(a[t,22:],b[t,22:])


def validate_target(target,ticks):
    # Native replay independently checks the bearing against the actual observation.
    assert target.shape==(150,248) and target.dtype==np.int32
    live = 4*np.arange(150)[:,None]<ticks
    assert (target[~live]==-1).all() and ((target[live]>=0)&(target[live]<=255)).all()


def read(path,expected,kit):
    assert c.sha(path)==expected
    with np.load(path,allow_pickle=False) as batch:
        assert sorted(batch.files)==['active','result','tape','target','ticks']
        data = dict(batch)
    prior.validate_tape(data['tape'],data['ticks'],data['result'],data['active'],kit)
    validate_target(data['target'],data['ticks'])
    return data


def records(hashes):
    tasks = list(fixtures())
    assert {p.stem for p in ROOT.glob('*.npz')}==set(hashes)=={
        name+'_'+arm for name,*_ in tasks for arm in ARMS}
    for name,_,rival,order,kw,_ in tasks:
        kit = kw['a_kits'][0]
        raw = {}
        for key in ARMS:
            stem = name+'_'+key
            raw[key] = read(ROOT/(stem+'.npz'),hashes[stem],kit)
        for j,m in enumerate(old.maps(kw['seed_base'])):
            for side in (0,1):
                lane = 2*j+side
                games = {}
                for key,arm in raw.items():
                    ticks = int(arm['ticks'][lane])
                    games[key] = dict(ticks=ticks,tape=arm['tape'][:(ticks+3)//4,lane],
                                      active=arm['active'][:,lane],target=arm['target'][:,lane],
                                      outcome=old.OUTCOMES[arm['result'][lane]])
                base = games['base']
                root = trigger(base['tape'],base['active'],base['target'],kit)
                validate_branch(base,games['add'],root)
                yield dict(rival=rival,map=m,side=side,order=order,kit=kit,root=root,**games)


def verify(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
    close = ROOT/'complete.json'
    assert c.sha(close)==seal
    receipt,plan = c.load(close),c.load(ROOT/'plan.json')
    assert set(receipt)=={'pin','batches','report'} and receipt['pin']==pin
    validate_plan(plan,pin)
    assert c.sha(ROOT/'report.json')==receipt['report']
    result = prior.reconstruct(records(receipt['batches']))
    old.compare(c.load(ROOT/'report.json'),result)
    assert c.sha(close)==seal and c.sha(ROOT/'report.json')==receipt['report']
    assert c.canonical(c.load(ROOT/'plan.json'))==c.canonical(plan)
    return dict(pin=pin,seal=seal,report=receipt['report'],games=result['games'],all=result['groups']['all'])


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

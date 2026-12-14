"""Independent raw KB05 audit. No simulator, runner or scorer imports."""
from collections import defaultdict
from hashlib import sha256
import json
import os
import sys

import numpy as np

import check_kb04 as old
from check_kb04 import c

ROOT = c.ROOT/'kb05'
PARENT = 'de127e22b071803d4bd5a901640b4231fe7e4ff1c4bd51ab9d59e63afc1fa44a'
KB04 = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
ARMS = {'bow':4,'drill':26}
PAIRS = [('drill','bow'),('drill','base'),('bow','base')]
KINDS = ('none','simultaneous','unknown',*old.ABILITIES.values())
RATES = ('wins','losses','draws','ongoing','fired','hit','any_drill_300',
         *(f'{prefix}_{name}' for prefix in ('root','first_300','first_600') for name in KINDS))
FIELDS = (*RATES,'arrows_fired','arrow_hits')


def trigger(tape,kit):
    """Earliest legal decision, using only prior activation and current pre-step data."""
    slots = [kit.index(v) for v in ARMS.values()]
    for t,row in enumerate(tape[:75]):
        buttons = int(row[1])
        if row[2]==0 and tuple(row[6:9])==tuple(kit):
            if all(row[9+s]==1 and buttons & (2<<s) and
                   int(row[22]) & (1<<((buttons&1)|(2<<s))) for s in slots):
                return t
        if row[12:15].any():
            break
    return -1


def validate_branch(base,game,root,ability):
    a,b = base['tape'],game['tape']
    if root<0:
        assert (base['ticks'],base['outcome'])==(game['ticks'],game['outcome'])
        assert np.array_equal(a,b)
        return
    assert len(b)>root and np.array_equal(a[:root],b[:root])
    row = a[root].copy()
    row[1] = (row[1]&1) | (2<<base['kit'].index(ability))
    assert (int(row[22])>>int(row[1]))&1
    # Leave both players' post-step telemetry free to change.
    assert np.array_equal(row[:12],b[root,:12]) and np.array_equal(row[22:],b[root,22:])


def read(path,expected):
    assert c.sha(path)==expected
    with np.load(path,allow_pickle=False) as batch:
        assert sorted(batch.files)==['result','tape','ticks']
        tape,ticks,result = batch['tape'],batch['ticks'],batch['result']
    old.validate_tape(tape,ticks,result)
    return tape,ticks,result


def records(parent,hashes):
    fixtures = [x for x in old.fixtures() if x[1]=='student']
    assert {p.stem for p in ROOT.glob('*.npz')}==set(hashes)=={
        name+'_'+arm for name,*_ in fixtures for arm in ARMS}
    for name,_,rival,order,kw,_ in fixtures:
        raw = dict(base=read(old.ROOT/(name+'.npz'),parent[name]))
        for arm in ARMS:
            stem = name+'_'+arm
            raw[arm] = read(ROOT/(stem+'.npz'),hashes[stem])
        for j,m in enumerate(old.maps(kw['seed_base'])):
            kit = kw['a_kits'][j]
            for side in (0,1):
                i = 2*j+side
                games = {}
                for arm,(tape,ticks,outcomes) in raw.items():
                    n = int(ticks[i])
                    games[arm] = dict(kit=kit,tape=tape[:(n+3)//4,i],ticks=n,
                                      outcome=old.OUTCOMES[outcomes[i]])
                base = games['base']
                t = trigger(base['tape'],kit)
                for arm,ability in ARMS.items():
                    validate_branch(base,games[arm],t,ability)
                yield dict(rival=rival,order=order,map=m,side=side,root=t,kit=kit,**games)


def events(game,t):
    cell = old.events(game)
    kit,tape = game['kit'],game['tape']
    use = np.flatnonzero(tape[:75,12+kit.index(26)])
    cell['any_drill_300'] = int(any(tuple(tape[i,6:9])==tuple(kit) for i in use))
    if t>=0:
        slots = np.flatnonzero(tape[t,12:15])
        if len(slots)==1:
            name = old.ABILITIES[kit[slots[0]]] if tuple(tape[t,6:9])==tuple(kit) else 'unknown'
        else:
            name = 'simultaneous' if len(slots) else 'none'
        cell['root_'+name] = 1
    return cell


def summarize(rows):
    n = len(rows)
    levels = [m for m,_,_ in rows]
    assert np.array_equal(np.bincount(levels),np.full(124,n/124))
    active = np.array([t>=0 for _,t,_ in rows])
    count = int(active.sum())
    arms,counts,signed = {},{},{}
    for key in ('base',*ARMS):
        arm = arms[key] = {}
        vectors = counts[key] = {}
        for field in FIELDS:
            v = np.array([cell[key].get(field,0) for _,_,cell in rows],dtype=np.int64)
            arm[field] = int(v.sum())
            vectors[field] = np.bincount(levels,weights=v).astype(np.int64)
        arm['early_pp'] = 50*(arm['wins']-arm['losses'])/n
        vectors['early_pp'] = vectors['wins']-vectors['losses']
        signed[key] = np.array([cell[key].get('wins',0)-cell[key].get('losses',0)
                                for _,_,cell in rows])
    deltas,changes = {},{}
    for a,b in PAIRS:
        label = a+'-'+b
        delta = deltas[label] = {}
        for field in (*RATES,'early_pp'):
            d = counts[a][field]-counts[b][field]
            total = int(d.sum())
            scale = (50 if field=='early_pp' else 100)/n
            delta[field] = [scale*total,1.96*scale*((124*int(d@d)-total**2)/123)**.5]
        y = (signed[a]-signed[b])[active]
        changes[label] = dict(improves=int(sum(y>0)),regresses=int(sum(y<0)),ties=int(sum(y==0)))
    return dict(starts=n,triggered=count,non_triggered=n-count,arms=arms,deltas_pp=deltas,changes=changes)


def reconstruct(stream):
    seen,groups = set(),defaultdict(list)
    for rec in stream:
        m,rival,o,side,t = (rec[k] for k in ('map','rival','order','side','root'))
        key = m,rival,o,side
        assert key not in seen and 0<=m<124 and rival in old.RIVALS and 0<=o<6 and side in (0,1)
        seen.add(key)
        kit = rec['kit']
        assert tuple(kit)==c.ORDERS['bow'][o]
        cell = {arm:events(rec[arm],t) for arm in ('base',*ARMS)}
        earlier = 'bow_earlier' if kit.index(4)<kit.index(26) else 'drill_earlier'
        for label in ('all',rival,'order'+str(o),'seat'+str(side),earlier):
            groups[label].append((m,t,cell))
    assert len(seen)==2976 and len(groups)==13
    report = {name:summarize(rows) for name,rows in groups.items()}
    count = report['all']['triggered']
    return dict(starts=len(seen),triggered=count,non_triggered=len(seen)-count,groups=report)


def verify(pin,seal):
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    parent = old.ROOT/'complete.json'
    assert c.sha(parent)==KB04
    prior,original = c.load(parent),c.load(old.ROOT/'plan.json')
    assert sha256(c.canonical(original)).hexdigest()==prior['pin']==PARENT
    assert c.canonical(original['tasks'])==c.canonical(list(old.fixtures()))
    old.parity(original,prior)
    complete = ROOT/'complete.json'
    assert c.sha(complete)==seal
    rec,plan = c.load(complete),c.load(ROOT/'plan.json')
    assert sha256(c.canonical(plan)).hexdigest()==rec['pin']==pin
    assert plan['study']=='KB05' and plan['parent']==PARENT and plan['kb04']==KB04
    assert plan['files'] and all(c.sha(c.HERE.parents[2]/p)==h for p,h in plan['files'].items())
    assert rec['report']==c.sha(ROOT/'report.json')
    result = reconstruct(records(prior['batches'],rec['batches']))
    assert result['triggered']==1253
    assert plan['counts']==[130,79,97,133,109,108,120,75,101,106,92,103]
    old.compare(c.load(ROOT/'report.json'),result)
    assert c.sha(complete)==seal and c.sha(parent)==KB04 and rec['report']==c.sha(ROOT/'report.json')
    assert c.canonical(c.load(ROOT/'plan.json'))==c.canonical(plan)
    return dict(pin=pin,seal=seal,report=rec['report'],starts=2976,triggered=1253,
                early_pp={k:v['early_pp'] for k,v in result['groups']['all']['deltas_pp'].items()})


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

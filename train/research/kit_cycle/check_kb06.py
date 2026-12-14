"""Independent KB06 CPU audit of sealed assignments, actions, roots and results."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from statistics import stdev
import struct
import sys

import numpy as np

import check_kb04 as old
from check_kb04 import c
from check_kc10 import exclusions

ROOT = c.ROOT/'kb06'
BASE = 633000000
PARENT = 'de127e22b071803d4bd5a901640b4231fe7e4ff1c4bd51ab9d59e63afc1fa44a'
KB04 = 'a5f78fc7b985a62c7a5a46978a13880d85e8016f18410db2aab02cf69805cbab'
ARMS = ('base','add')


def fixtures():
    blocked = exclusions()
    assert len(blocked)==290
    chunks = np.random.default_rng(BASE+100000).permutation(124).reshape(4,31)
    for i,rival in enumerate(old.RIVALS):
        seed = BASE+1000*i
        maps = old.maps(seed)
        rng = np.random.default_rng(seed)
        enemy = []
        for m in maps:
            if m in chunks[i]:
                enemy.append([4,2,30])
            else:
                while True:
                    opts = rng.choice(c.POOL,3).tolist()
                    if tuple(sorted(opts)) not in blocked:
                        enemy.append(opts)
                        break
        bits = 48 if rival=='r2' else 112
        for j,kit in enumerate(c.ORDERS['bow']):
            left = list(kit)
            task = sha256()
            for pair,(m,right) in enumerate(zip(maps,enemy,strict=True)):
                for side,slots,a,b in [(0,left+right,112,bits),(1,right+left,bits,112)]:
                    task.update(struct.pack('<III7B9xii',seed+pair,m,10800,side,*slots,a,b))
            kw = dict(pairs=124,seed_base=seed,n_slots=248,n_threads=1,max_ticks=10800,
                      maps=list(range(124)),swap_kits=False,a_kits=[left]*124,b_kits=enemy,
                      use_bf16=False,delay_a=0,delay_b=0,temp_a=[1.]*3,temp_b=[1.]*3)
            yield [f'{rival}_{j}_student','student',rival,j,kw,task.hexdigest()]


def validate_plan(plan,pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest()==pin and plan['study']=='KB06'
    assert c.sha(old.ROOT/'complete.json')==KB04==plan['kb04']
    parent,receipt = c.load(old.ROOT/'plan.json'),c.load(old.ROOT/'complete.json')
    assert plan['parent']==receipt['pin']==PARENT
    assert c.sha(old.ROOT/'report.json')==receipt['report']
    old.validate_plan(parent,PARENT)
    old.parity(parent,receipt)
    for field in ('library','inputs','numpy','torch'):
        assert plan[field]==parent[field]
    assert plan['env']==dict(parent['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs'))
    for field in ('paths','models'):
        assert plan[field]=={key:parent[field][key] for key in ('student',*old.RIVALS)}
    assert plan['files'] and all(c.sha(c.HERE.parents[2]/p)==h for p,h in plan['files'].items())
    assert c.canonical(plan['tasks'])==c.canonical(list(fixtures()))


def trigger(tape,active,kit):
    """Return the only editable decision, excluding ambiguous or blocked exits."""
    bow,drill = kit.index(4),kit.index(26)
    bit = 2<<bow
    rows = tape[:150]
    windows,slots = np.nonzero(rows[:75,12:15])
    if not len(windows):
        return -1
    start = int(windows[0])
    known = (rows[:,6:9]==kit).all(axis=1)
    if slots[0]!=drill or not known[start] or int(rows[start,12:15].sum())!=1:
        return -1
    scan = np.flatnonzero((~known | (active[:len(rows)]!=1))[start+1:])
    if not len(scan):
        return -1
    t = start+1+int(scan[0])
    row = rows[t]
    code = int(row[1])
    allowed = (int(row[22])>>(code|bit))&1
    ready = known[t] and active[t]==0 and row[9+bow]==1
    return t if ready and code&bit==0 and row[2]==0 and allowed else -1


def validate_branch(base,add,t,kit):
    if t<0:
        assert all(np.array_equal(base[key],add[key]) for key in base)
        return
    a,b = base['tape'],add['tape']
    assert len(b)>t and np.array_equal(a[:t],b[:t])
    assert np.array_equal(base['active'][:t+1],add['active'][:t+1])
    row = a[t].copy()
    row[1] |= 2<<kit.index(4)
    assert row[1]!=a[t,1] and int(row[22])&(1<<int(row[1]))
    # Both input packets, controller state and both masks are fixed at the edit.
    assert np.array_equal(row[:12],b[t,:12]) and np.array_equal(row[22:],b[t,22:])


def validate_tape(tape,ticks,result,active,kit):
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
    assert active.dtype==np.int8 and active.shape==(150,248)
    assert np.isin(active,[-1,0,1]).all()
    observable = live[:150] & (tape[:150,:,6:9]==kit).all(2)
    # Exact ownership and Drill flags require native replay. Unknown is allowed
    # with matching controller IDs when the observation has ambiguous ownership.
    assert (active[~observable]==-1).all()


def read(path,expected,kit):
    assert c.sha(path)==expected
    with np.load(path,allow_pickle=False) as batch:
        assert sorted(batch.files)==['active','result','tape','ticks']
        data = dict(batch)
    validate_tape(**data,kit=kit)
    return data


def records(hashes):
    assert {p.stem for p in ROOT.glob('*.npz')}==set(hashes)=={
        name+'_'+arm for name,*_ in fixtures() for arm in ARMS}
    for name,_,rival,order,kw,_ in fixtures():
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
                    games[key] = dict(tape=arm['tape'][:(ticks+3)//4,lane],ticks=ticks,
                                      active=arm['active'][:,lane],outcome=old.OUTCOMES[arm['result'][lane]])
                root = trigger(games['base']['tape'],games['base']['active'],kit)
                validate_branch(games['base'],games['add'],root,kit)
                yield dict(rival=rival,map=m,side=side,order=order,kit=kit,root=root,**games)


def events(game,root,bow):
    t,x,w = game['ticks'],game['tape'],game['outcome']
    assert w in ('a','b','draw') and 1<=t<=10800 and (t<10800 or w=='draw')
    assert len(x)==(t+3)//4 and -1<=root<min(150,len(x))
    return dict(wins=int(w=='a'),losses=int(w=='b'),draws=int(w=='draw'),timeouts=int(t==10800),
                early_wins=int(w=='a' and t<=600),early_losses=int(w=='b' and t<=600),
                late_wins=int(w=='a' and t>=6960),late_losses=int(w=='b' and t>=6960),
                bow_at_edit=int(root>=0 and x[root,12+bow]>0),
                arrows=int(x[:,15].sum()),hits=int(x[:,16].sum()))


def summarize(rows):
    totals = {key:Counter() for key in ARMS}
    paired = np.zeros((124,3),dtype=np.int64)
    n,edits,better,worse = len(rows),0,0,0
    assert np.array_equal(np.bincount([m for m,_,_ in rows]),np.full(124,n/124))
    for m,edited,arms in rows:
        def outcome(key):
            v = arms[key]
            totals[key].update(v)
            terminal = v['wins']-v['losses']
            return np.array([terminal,v['early_wins']-v['early_losses'],
                             terminal-v['late_wins']+v['late_losses']])
        diff = outcome('add')-outcome('base')
        paired[m] += diff
        if edited:
            edits += 1
            better += int(diff[0]>0)
            worse += int(diff[0]<0)
        else:
            assert arms['base']==arms['add']
    result = dict(starts=n,edits=edits,better=better,worse=worse,equal=edits-better-worse,
                  **{key:dict(v) for key,v in totals.items()})
    for key,d in zip(('delta_pp','early_pp','late_as_draw_pp'),paired.T,strict=True):
        result[key] = [50*int(d.sum())/n,98*124**.5*stdev(d.tolist())/n]
    return result


def reconstruct(stream):
    seen,groups = set(),defaultdict(list)
    for row in stream:
        m,rival,side,order,t = (row[k] for k in ('map','rival','side','order','root'))
        assert all(type(v) is int for v in (m,side,order,t)) and (t==-1 or 1<=t<150)
        key = m,rival,side,order
        assert key not in seen and 0<=m<124 and rival in old.RIVALS and side in (0,1) and 0<=order<6
        seen.add(key)
        kit = row['kit']
        assert tuple(kit)==c.ORDERS['bow'][order]
        arms = {k:events(row[k],t,kit.index(4)) for k in ARMS}
        for label in ('all',rival,f'seat{side}',f'order{order}'):
            groups[label].append((m,t>=0,arms))
    assert len(seen)==2976 and len(groups)==11
    return dict(games=2*len(seen),groups={k:summarize(rows) for k,rows in groups.items()})


def verify(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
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

"""KB09 independent audit of sealed opening interventions. No simulator or scorer imports."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
import sys

import numpy as np

import check_kb08 as prior
from check_kb08 import c, old

ROOT = c.ROOT/'kb09'
PARENT = '7e89cf8966f963e4802f7c00b9e4f5ea6d3e81ef8af4775544f839f53c6adcf0'
SEAL = 'c61c13a3df7198e67bd0a3465aa557d43053576036fd8540a66b7adb738c6095'
FILES = ('KB09.md','kb09.py','kb09_metrics.py','test_kb09.py','check_kb09.py','test_check_kb09.py','kb05.py')
COUNTS = [109,116,112,125,101,97,104,119,101,126,86,95]
ARMS = ('base','dash','other')
PAIRS = (('dash','other'),('dash','base'),('other','base'))
SIGN = dict(a=1,b=-1,draw=0,ongoing=0)
FIELDS = (*prior.OUTCOMES.values(),'root_dash','root_rock','root_meteor','root_multiple','root_none')


def validate_plan(plan,pin):
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sha256(c.canonical(plan)).hexdigest()==pin
    assert c.sha(prior.ROOT/'complete.json')==SEAL
    original = c.load(prior.ROOT/'plan.json')
    assert sha256(c.canonical(original)).hexdigest()==PARENT
    files = {str((c.HERE/name).relative_to(c.HERE.parents[2])):c.sha(c.HERE/name) for name in FILES}
    expected = dict(study='KB09',parent=PARENT,seal=SEAL,counts=COUNTS,files=files,
                    env=dict(original['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs')))
    assert c.canonical(plan)==c.canonical(expected)


def trigger(tape,kit):
    """Return the first qualifying decision and its non-Dash ability ID."""
    dash = kit.index(2)
    for t,row in enumerate(tape[:75]):
        buttons = int(row[1])
        if row[2]==0 and tuple(row[6:9])==tuple(kit):
            ready = [s for s in range(3) if row[9+s] and buttons&(2<<s)]
            if dash in ready and len(ready)>1:
                other = next(s for s in ready if s!=dash)
                if all(int(row[22]) & (1<<((buttons&1)|(2<<s))) for s in (dash,other)):
                    return t,kit[other]
        # Only now look at the post-step activation counts.
        if row[12:15].any():
            break
    return -1,None


def validate_branch(base,game,root,ability):
    a,b = base['tape'],game['tape']
    if root<0:
        assert (base['ticks'],base['outcome'])==(game['ticks'],game['outcome'])
        assert np.array_equal(a,b)
        return
    assert len(b)>root and np.array_equal(a[:root],b[:root])
    row = a[root].copy()
    row[1] = (row[1]&1) | (2<<base['kit'].index(ability))
    assert row[1]!=a[root,1] and (int(row[22])>>int(row[1]))&1
    # At the root both players' post-step telemetry is free to change.
    assert np.array_equal(row[:12],b[root,:12]) and np.array_equal(row[22:],b[root,22:])


def read(path,expected):
    assert c.sha(path)==expected
    with np.load(path,allow_pickle=False) as batch:
        assert sorted(batch.files)==['result','tape','ticks']
        tape,ticks,result = batch['tape'],batch['ticks'],batch['result']
    old.validate_tape(tape,ticks,result)
    return tape,ticks,result


def records(parent,hashes):
    fixtures = [x for x in prior.fixtures() if x[1]=='mixed']
    assert {p.stem for p in ROOT.glob('*.npz')}==set(hashes)=={
        name+'_'+arm for name,*_ in fixtures for arm in ARMS[1:]}
    for (name,_,rival,order,kw,_),expected in zip(fixtures,COUNTS,strict=True):
        raw = dict(base=read(prior.ROOT/(name+'.npz'),parent[name]))
        for arm in ARMS[1:]:
            stem = name+'_'+arm
            raw[arm] = read(ROOT/(stem+'.npz'),hashes[stem])
        count = 0
        for j,m in enumerate(old.maps(kw['seed_base'])):
            kit = kw['a_kits'][j]
            for side in (0,1):
                lane = 2*j+side
                games = {}
                for arm,(tape,ticks,outcomes) in raw.items():
                    n = int(ticks[lane])
                    games[arm] = dict(kit=kit,tape=tape[:(n+3)//4,lane],ticks=n,
                                      outcome=old.OUTCOMES[outcomes[lane]])
                base = games['base']
                t,ability = trigger(base['tape'],kit)
                count += int(t>=0)
                validate_branch(base,games['dash'],t,2)
                validate_branch(base,games['other'],t,ability)
                yield dict(rival=rival,order=order,map=m,side=side,root=t,kit=kit,ability=ability,**games)
        assert count==expected


def summarize(rows):
    n = len(rows)
    levels = [m for m,_,_ in rows]
    assert np.array_equal(np.bincount(levels),np.full(124,n/124))
    event = np.asarray([ability or 0 for _,ability,_ in rows])
    active = event!=0
    triggered = int(active.sum())
    arms,signed = {},{}
    for key in ARMS:
        counts = Counter(v[key][0] for _,_,v in rows)
        counts.update(v[key][1] for _,_,v in rows if v[key][1])
        arms[key] = {f:counts[f] for f in FIELDS}
        assert sum(arms[key].values())==n+triggered
        signed[key] = np.array([v[key][2] for _,_,v in rows],dtype=np.int64)
    contrasts = {}
    for a,b in PAIRS:
        delta = signed[a]-signed[b]
        assert not delta[~active].any()
        def estimate(mask):
            by_map = np.bincount(levels,weights=delta*mask).astype(np.int64)
            return prior.estimate(by_map,n,50)
        contrasts[a+'-'+b] = dict(better=int((delta>0).sum()),worse=int((delta<0).sum()),
                                  tied=int((delta[active]==0).sum()),early_pp=estimate(active),
                                  rock_pp=estimate(event==9),meteor_pp=estimate(event==20))
    return dict(starts=n,triggered=triggered,arms=arms,contrasts=contrasts)


def reconstruct(stream):
    seen,groups = set(),defaultdict(list)
    for rec in stream:
        m,rival,o,side,t = (rec[k] for k in ('map','rival','order','side','root'))
        key = m,rival,o,side
        assert key not in seen and 0<=m<124 and rival in prior.RIVALS and 0<=o<6 and side in (0,1)
        seen.add(key)
        kit,ability = rec['kit'],rec['ability']
        assert tuple(kit)==prior.ORDERS[o] and -1<=t<75
        assert (t<0 and ability is None) or (t>=0 and ability in (9,20))
        cell = {}
        for arm in ARMS:
            game = rec[arm]
            out = game['outcome']
            root = None
            if t>=0:
                activations = game['tape'][t,12:15]
                total = int(activations.sum())
                kind = 'multiple' if total>1 else 'none'
                if total==1:
                    kind = prior.ABILITIES[kit[activations.argmax()]]
                root = 'root_'+kind
            cell[arm] = prior.OUTCOMES[out],root,SIGN[out]
        earlier = 'rock_earlier' if kit.index(9)<kit.index(20) else 'meteor_earlier'
        for label in ('all',rival,'order'+str(o),'seat'+str(side),earlier):
            groups[label].append((m,ability,cell))
    assert len(seen)==2976 and len(groups)==13
    result = {name:summarize(rows) for name,rows in groups.items()}
    return dict(starts=len(seen),triggered=result['all']['triggered'],groups=result)


def verify(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions required')
    close = ROOT/'complete.json'
    assert c.sha(close)==seal
    rec,plan = c.load(close),c.load(ROOT/'plan.json')
    assert set(rec)=={'pin','report','batches'} and rec['pin']==pin
    assert rec['report']==c.sha(ROOT/'report.json')
    validate_plan(plan,pin)
    prior.verify(PARENT,SEAL)
    parent = prior.ROOT/'complete.json'
    result = reconstruct(records(c.load(parent)['batches'],rec['batches']))
    assert result['triggered']==sum(COUNTS)==1291
    old.compare(c.load(ROOT/'report.json'),result)
    assert c.sha(close)==seal and c.sha(parent)==SEAL and c.sha(ROOT/'report.json')==rec['report']
    assert c.canonical(c.load(ROOT/'plan.json'))==c.canonical(plan)
    return dict(pin=pin,seal=seal,report=rec['report'],starts=2976,triggered=1291,
                contrasts=result['groups']['all']['contrasts'])


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

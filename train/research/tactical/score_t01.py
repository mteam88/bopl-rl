"""T01: no game generation; validate paired rows before computing effects."""
from itertools import permutations, zip_longest
import re
import numpy as np

BASE = 82461000
ARMS = 'RTU'
DEALS = 4
N = 124*DEALS*2*2


ORDERS = list(permutations((1,2,3)))


def pick(scores, arm, draw):
    if arm == 'R' or scores[0] != -1 or max(scores) == -1:
        return 0
    order = ORDERS[draw]
    return order[0] if arm=='U' else max(order,key=scores.__getitem__)


def tape(policy, side):
    return np.random.default_rng([BASE, policy, side, 917]).integers(len(ORDERS),size=2700)


def points(r):
    a,b = (bool(v&2) for v in r['players'])
    if r['flags']&2 or a==b:
        return .5
    return float((a,b)[r['side']])


def validate(r, arm, f, side):
    assert r['seed']==f['seed'] and r['side']==side and r['level']==f['level']
    assert r['kits']==[f['mine'],f['theirs']][::1-2*side] and len(r['players'])==2
    assert r['flags'] in (5,7) and 0<r['ticks']<=10800 and 0<=r['sd']<=r['ticks']
    assert bool(r['flags']&2)==(r['ticks']==10800)
    assert r['sd']==r['ticks'] or r['sd']%4==0
    n = r['decisions']
    assert (r['ticks']+3)//4==n and r['overflow']>=0 and re.fullmatch('[a-f0-9]{64}', r['history'])
    losses = r['losses']
    assert (arm!='R' or not losses) and r['branches']==(0 if arm=='R' else n+3*len(losses))
    assert r['branches']<=r['fork_ticks']<=24*r['branches']
    assert [i for i,_,_ in losses]==sorted({i for i,_,_ in losses})
    u = tape(f['policy'],side) if losses else None
    for i,s,j in losses:
        assert 0<=i<n and len(s)==4 and s[0]==-1 and all(v in (-1,0,1) for v in s)
        assert j==pick(s,arm,u[i])


def validate_group(group, f, side):
    assert set(group)==set(ARMS)
    for a in ARMS:
        validate(group[a],a,f,side)
    # Identical forecasts until the selections (not just the scores) diverge.
    for t,u in zip_longest(group['T']['losses'],group['U']['losses']):
        assert t is not None and u is not None and t[:2]==u[:2]
        if t[2]!=u[2]:
            return
    same = 'TU' if any(j for _,_,j in group['T']['losses']) else ARMS
    for k in ('history','ticks','flags','players','sd','overflow'):
        assert all(group[a][k]==group['T'][k] for a in same)
    assert group['T']['fork_ticks']==group['U']['fork_ticks']


def analyze(fs, groups):
    assert len(groups)==N==len(fs)*2
    for j,g in enumerate(groups):
        validate_group(g,fs[j//2],j%2)
    draws = np.random.default_rng(BASE+9999).integers(124,size=(20000,124))
    counts = np.stack([np.bincount(d,minlength=124) for d in draws])
    report = {}
    for track in ('all','generalist','stress'):
        rows = [g for j,g in enumerate(groups) if track=='all' or fs[j//2]['track']==track]
        levels = np.array([g['R']['level'] for g in rows])
        assert np.all(np.bincount(levels,minlength=124)==len(rows)//124)
        arms, metrics = {}, {}
        for arm in ARMS:
            subset = [g[arm] for g in rows]
            score = np.array(list(map(points,subset)))
            ticks = np.array([r['ticks'] for r in subset])
            sd = np.array([bool(r['sd']) for r in subset])
            late = ticks>=6960
            timeout = np.array([bool(r['flags']&2) for r in subset])
            changes = [sum(bool(j) for _,_,j in r['losses']) for r in subset]
            metrics[arm] = dict(score=score, late_draw=np.where(late,.5,score), sd_draw=np.where(sd,.5,score),
                                timeout=timeout*1., late=late*1., sd=sd*1., ticks=ticks)
            arms[arm] = dict(games=len(rows), wld=[int(sum(score==v)) for v in (1,0,.5)],
                 score=float(score.mean()), timeout=int(sum(timeout)), sudden=int(sum(sd)), late=int(sum(late)),
                 mean_ticks=float(ticks.mean()), median_ticks=float(np.median(ticks)), overrides=sum(changes),
                 flat_overrides=sum(j!=0 and len(set(s[1:]))==1 for r in subset for _,s,j in r['losses']),
                 games_changed=sum(c>0 for c in changes), raw_losses=sum(len(r['losses']) for r in subset),
                 **{k:sum(r[k] for r in subset) for k in ('branches','decisions','overflow','fork_ticks')})
        effects = {}
        for pair in ('T-R','T-U','U-R'):
            a,b = pair[0],pair[2]
            effects[pair] = {}
            for metric, values in metrics[a].items():
                diff = values-metrics[b][metric]
                means = np.bincount(levels,diff)/np.bincount(levels)
                estimate = counts@means/124
                effects[pair][metric] = dict(delta=float(means.mean()), ci95=np.quantile(estimate,[.025,.975]).tolist())
                if metric=='score':
                    effects[pair][metric].update(seat_deltas=[float(diff[i::2].mean()) for i in (0,1)],
                                                 better=int(sum(diff>0)),worse=int(sum(diff<0)))
        report[track] = dict(arms=arms, effects=effects)
    primary = report['all']['effects']['T-R']
    ranking = report['all']['effects']['T-U']['score']
    pos = primary['score']['ci95'][0]>0
    checks = dict(positive=pos, rank=pos and ranking['ci95'][0]>0,
        tracks=all(report[t]['effects']['T-R']['score']['delta']>0 for t in ('generalist','stress')),
        late=all(primary[k]['delta']>0 for k in ('late_draw','sd_draw')),
        timeout=primary['timeout']['delta']<=.01)
    report['gate'] = dict(checks=checks, replicate=all(checks.values()))
    return report

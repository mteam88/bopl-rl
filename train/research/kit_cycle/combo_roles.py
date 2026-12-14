"""Exploratory KM01 loadout scores, balancing pilot and rival roles equally."""
import json
from collections import defaultdict
from math import sqrt
import sys

import check_matthew16 as check


def summarize(games,kits):
    rows = [defaultdict(list) for _ in kits]
    for pilot,fixtures in games.items():
        for (rival,i,j,seat),(level,points,ticks) in fixtures.items():
            if i==j:
                continue
            rows[i][pilot].append((level,50*points,j,ticks))
            rows[j][rival].append((level,100-50*points,i,ticks))
    result = []
    for kit,groups in zip(kits,rows,strict=True):
        assert set(groups)==set(check.ROLES+check.RIVALS)
        assert all(len(x)==60 for x in groups.values())
        samples = [v for group in groups.values() for v in group]
        n = len(samples)
        score = sum(x for _,x,_,_ in samples)/n
        residual = defaultdict(float)
        by_opponent = defaultdict(list)
        for level,x,j,_ in samples:
            by_opponent[j].append(x)
            residual[level] += x-score
        assert len(by_opponent)==15 and all(len(v)==16 for v in by_opponent.values())
        m = len(residual)
        margin = 1.96*sqrt(sum(x*x for x in residual.values())*m/(m-1))/n
        result.append(dict(kit=kit,n=n,maps=m,score=score,margin=margin,
                           late_as_draw=sum(50 if t>=6960 else x for _,x,_,t in samples)/n,
                           vs=[sum(by_opponent[j])/16 if j in by_opponent else None for j in range(16)],
                           wld=[sum(x==v for _,x,_,_ in samples) for v in (100,0,50)],
                           actors={k:sum(x for _,x,_,_ in v)/len(v) for k,v in groups.items()}))
    assert abs(sum(x['score'] for x in result)/len(kits)-50)<1e-10
    return result


def report(seal):
    check.verify(seal)
    plan = check.load(check.OUT/'plan.json')
    receipt = check.load(check.OUT/'complete.json')
    games = check.collect(plan,receipt['receipts'],plan['kits'])
    result = summarize(games,plan['kits'])
    assert check.sha(check.OUT/'complete.json')==seal
    return dict(km01=seal,nonmirror_games=1920,combos=result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(report(sys.argv[1]),indent=2))

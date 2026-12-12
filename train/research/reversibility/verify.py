"""Read only after RV00 closes. Independent scalar checks, not a second test.

This is not part of the pinned analysis. The two-decisive decomposition is
exploratory; conditioning on joint termination changes the target population.
"""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parent
PIN = '32f62e472702a655cd8f66883c935592eee66904db53aec5ccccf0abc694d9c0'


def digest(name):
    return hashlib.sha256((DIR/name).read_bytes()).hexdigest()


def cell(r):
    return r['mixed'], (0 if r['age']<512 else (1 if r['age']<1613 else 2))


def flagged(r):
    length, result, ended, timeout, *_ = r['source']
    return ended==1 and not timeout and result!=0 and length in range(16,97)


def measure(r):
    # Traverse the square around its perimeter rather than reusing score.metrics.
    cycle=[r['fresh'][i] for i in [0,1,3,2,0]]
    p=Counter()
    for a,b in zip(cycle,cycle[1:]):
        if a[1]!=0 and b[1]!=0:
            p['joint_decisive']+=.25
            if a[1]!=b[1]:
                p['flip']+=.25
                if a[4]<6960 and b[4]<6960: p['pre_sd_flip']+=.25
    return p


def main():
    if not __debug__: raise RuntimeError('Requires assertions')
    report=json.loads((DIR/'report.json').read_bytes())
    assert digest('roots.jsonl')==report['roots_sha256'] and report['pin']==digest('pin.json')==PIN
    for f,h in json.loads((DIR/'pin.json').read_bytes())['files'].items():
        assert hashlib.sha256((DIR.parents[2]/f).read_bytes()).hexdigest()==h,f
    rows=[json.loads(x) for x in (DIR/'roots.jsonl').read_text().splitlines()]
    assert len(rows)==2240
    batches=defaultdict(list); counts=Counter(); support=defaultdict(set)
    for i,r in enumerate(rows):
        lane,t=divmod(i,20)
        assert (lane,t)==(r['lane'],r['block'])
        assert r['sampled']==(np.random.default_rng([82631301,lane]).random(20)[t]<.25)
        if t:
            prior=rows[i-1]
            if not prior['source'][2]:
                assert r['seed']==prior['seed'] and r['age']==prior['age']+128
            else:
                assert r['seed']>prior['seed'] and r['age']<=128-prior['source'][0]
        batches[lane//56,t].append(r)
        arm='positive' if flagged(r) else 'negative'
        assert bool(r['fresh'])==(flagged(r) or r['sampled'])
        counts[arm+'_sources']+=1
        if r['fresh']:
            counts[arm+'_simulated']+=1
            m=measure(r)
            counts[arm+'_flip_edges']+=int(m['flip']*4)
            counts[arm+'_joint_decisive_edges']+=int(m['joint_decisive']*4)
            if m['flip']:
                counts[arm+'_flip_roots']+=1
                for key in ('lane','level','seed'): support[arm+'_flip_'+key].add(r[key])
    out={key:Counter() for key in ('priority','matched','uniform')}
    sensitivity=Counter()
    for (_,block),batch in batches.items():
        assert len(batch)==56
        n=sum(map(flagged,batch))
        def prob(r):
            return min(n,8)/n if flagged(r) else (8-min(n,8))/(56-n)
        for r in batch:
            if not r['fresh']: continue
            group=[prob(b) for b in batch if cell(b)==cell(r)]
            # Post-hoc sensitivity, re-matching within strictly smaller cells.
            for width in (0,256,128,64):
                matched=[prob(b) for b in batch if cell(b)==cell(r) and (not width or b['age']//width==r['age']//width)]
                diff=(prob(r)-sum(matched)/len(matched))*measure(r)['flip']*(1 if flagged(r) else 4)
                sensitivity[f'all_{width}']+=diff/320
                if block>=10: sensitivity[f'second_half_{width}']+=diff/160
            for k,q in [('priority',prob(r)),('matched',sum(group)/len(group)),('uniform',1/7)]:
                for metric,value in measure(r).items():
                    out[k][metric]+=value*q*(1 if flagged(r) else 4)/320
    for name,total in out.items():
        for field in ('flip','pre_sd_flip'):
            assert math.isclose(total[field],report[name][field],abs_tol=1e-12),(name,field)
        total['conditional_flip_if_both_decisive']=total['flip']/total['joint_decisive'] if total['joint_decisive'] else None
    print(json.dumps(dict(report_sha256=digest('report.json'),counts=counts,unique={k:len(v) for k,v in support.items()},
                          exploratory=out,posthoc_delta_by_added_age_bin_width=sensitivity),sort_keys=True,indent=2))


if __name__=='__main__': main()

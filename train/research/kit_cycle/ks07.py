"""KS07. Two-kit practice with a matched change to Drill-before-Bow exposure."""
from contextlib import contextmanager
from itertools import permutations
import os
from pathlib import Path
import sys
from unittest.mock import patch

import scale
from scale import o, t, require, digest, A, HERE, ROOT, rsp

FILE = Path(__file__).resolve()
OUT = A/'ks07'
SEED = 149021
ARMS = dict(mixed=28000,ordinary=28000,targeted=28000)
SCHEDULE = 688128000
PROOF = dict(scale.PROOF,ks06='8dd45b94442f0e868d84f956dd3099a18a16557411b623a9c556f0f9c10b1149',
             kc11='fd711c52d452279e9ef5f64159d5e98af13a74bdc4186a7f87c69d30fce35bee')
SCORE = 'e0c810ee98f9bf549098dd7567d7e9e66040169bc96cf65368acf8e31168cf5b'
ASSIGNMENT = 'e8c3356b27bcc7ac4cf90617e244d15221f0d587f3d0f71c8fb443c632ff6701'


def tables():
    old = scale.tables()
    target = [x.copy() for x in old['mixed']]
    roll,bow = [list(permutations(kit)) for kit,_ in o.k.FILM]
    counters = [x for _,x in o.k.FILM]
    for j,kit in enumerate(roll):
        group = [r for r in target if tuple(r[:3])==kit]
        counter = next(r for r in group if r[3:]==counters[j%2])
        others = [r for r in group if r[3:] not in counters][:3]
        require(len(group)==16 and len(others)==3,'rows')
        for row in [counter,*others]:
            row[:3] = bow[3+j%3]
    require(o.mx.checksum(target)==ASSIGNMENT,'target table')
    return dict(mixed=old['mixed'],ordinary=old['ordinary'],targeted=target)


def rows(job):
    return tables()[job['name']]


def config(job):
    cfg = scale.CONFIG(job)
    cfg['fixes']['schedule_steps'] = SCHEDULE
    cfg['selfplay'].update(min_games=SCHEDULE+1,snapshot_interval=SCHEDULE+1,opponent_timeout=SCHEDULE+1)
    return cfg


def spec():
    ref = o.br.prior()
    for name,sha in PROOF.items():
        require(digest(A/name/('receipt.json' if name.startswith('kc') else 'complete.json'))==sha,name)
    require(digest(A/'kc11/score.json')==SCORE,'score')
    outcome = o.read(A/'kc11/score.json')
    require(outcome['passed']==dict(mixed=False) and outcome['teachers']==dict(roll=False,bow=False),'gates')
    require(digest(o.PARENT)==o.IDENTITY['sha256'] and
            digest(Path(str(o.PARENT)+'.json'))==o.IDENTITY['metadata_sha256'],'parent')
    require(digest(scale.OUT/'plan.json')==o.read(scale.OUT/'complete.json')['allocation'],'KS06 allocation')
    parent = o.read(scale.OUT/'plan.json')['spec']
    require(parent['tables']==scale.tables(),'KS06 assignments')
    sources = dict(parent['sources'])
    require(all(digest(ROOT/path)==sha for path,sha in sources.items()),'upstream sources')
    for path in [FILE,HERE/'KS07.md',HERE/'ks07_counts.py',HERE/'test_ks07.py',HERE/'test_ks07_counts.py']:
        sources[str(path.relative_to(ROOT))] = digest(path)
    jobs = t.jobs(False)
    tabs = tables()
    require(len({tuple(tuple(x[3:]) for x in tab) for tab in tabs.values()})==1,'defenders')
    require(all(j['updates']*rsp.BATCH==rsp.STEPS==SCHEDULE for j in jobs) and 3*SCHEDULE<2**31,'budget')
    return dict(protocol='KS07',trials=jobs,canary=[],environment=rsp.TRAIN_ENV,
                configs={j['name']:o.design.pin(t.config(j)) for j in jobs},
                tables=tabs,proof=PROOF,score=SCORE,sources=sources,
                proposal=dict(parent=o.IDENTITY,trials=ref['trials']))


@contextmanager
def bind():
    with patch.multiple(o,FILE=FILE,OUT=OUT,ARMS=ARMS,SEED=SEED,PROOF=PROOF,rows=rows), \
            patch.object(o,'spec',spec),patch.object(t,'config',config),patch.object(rsp,'STEPS',SCHEDULE):
        yield


if __name__=='__main__':
    if sys.argv[1:2] in (['check'],['verify'],['resolve']):
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','local GPU 0 only')
    with bind():
        require(o.main.__globals__['spec'] is spec and o.FILE==FILE,'binding')
        o.main()

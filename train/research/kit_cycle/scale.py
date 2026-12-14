"""KS06. Two rehearsing specialists versus single-policy training at equal total cost."""
from contextlib import contextmanager
from itertools import permutations
import os
from pathlib import Path
import sys
from unittest.mock import patch

import rehearsal as prior
from rehearsal import o, t, require, digest, A, HERE, ROOT, rsp

FILE = Path(__file__).resolve()
OUT = A/'ks06'
SEED = 141619
ARMS = dict(mixed=20000,ordinary=20000,roll=10000,bow=10000)
SCHEDULE = 491520000
PROOF = dict(prior.PROOF,ks05='184ab4d3eb20e64826fff37f210cdfb8240ccad4aedea3bd1fde40f743f0ff20',kc10='a930ce20c447243547cbda3ed07b62c65992423052e79c7783818cd135c2c1d2')
SCORE = '6f586770c8b5b849e154e804688d7be057c585d3ab8cbb320981b6311ea8816e'
CONFIG = t.config


def tables():
    old = prior.tables()
    result = {name:old[name] for name in ('mixed','ordinary')}
    orders = {key:list(permutations(kit)) for key,(kit,_) in zip(('roll','bow'),o.k.FILM,strict=True)}
    index = {kit:i for group in orders.values() for i,kit in enumerate(group)}
    for name,group in orders.items():
        rows = result[name] = []
        for row in old['mixed']:
            j = index.get(tuple(row[:3]))
            rows.append(row.copy() if j is None else list(group[j])+row[3:])
    return result


def rows(job):
    return tables()[job['name']]


def config(job):
    cfg = CONFIG(job)
    cfg['fixes']['schedule_steps'] = SCHEDULE
    cfg['selfplay'].update(min_games=SCHEDULE+1,snapshot_interval=SCHEDULE+1,opponent_timeout=SCHEDULE+1)
    return cfg


def spec():
    ref = o.br.prior()
    for study,sha in PROOF.items():
        require(digest(A/study/('receipt.json' if study.startswith('kc') else 'complete.json'))==sha,study)
    require(digest(A/'kc10/score.json')==SCORE,'score')
    result = o.read(A/'kc10/score.json')
    require(result['primary'] is True and result['passed']==dict(mixed=False),'decision')
    require(digest(o.PARENT)==o.IDENTITY['sha256'] and
            digest(Path(str(o.PARENT)+'.json'))==o.IDENTITY['metadata_sha256'],'parent')
    require(digest(prior.OUT/'plan.json')==o.read(prior.OUT/'complete.json')['allocation'],'KS05 plan')
    require(prior.tables()==o.read(prior.OUT/'plan.json')['spec']['tables'],'KS05 tables')
    files = [Path(m.__file__).resolve() for m in (prior,o,t,o.k,o.br,o.engine,o.dc,o.audit,o.mx,rsp)]
    files += [FILE,HERE/'SCALE.md',HERE/'test_scale.py',HERE/'scale_counts.py',HERE/'order_counts.py',
              HERE/'rehearsal_counts.py',HERE.parent/'gpu_guard.py',rsp.PINS,rsp.BINDING,rsp.RECORD,rsp.STYLE]
    jobs = t.jobs(False)
    tabs = tables()
    require(len({tuple(tuple(x[3:]) for x in tab) for tab in tabs.values()})==1,'defenders')
    require(sum(j['updates'] for j in jobs)*rsp.BATCH==3*SCHEDULE and rsp.STEPS==SCHEDULE,'budget')
    return dict(protocol='KS06',trials=jobs,canary=[],environment=rsp.TRAIN_ENV,
                configs={j['name']:o.design.pin(t.config(j)) for j in jobs},
                tables=tabs,proof=PROOF,score=SCORE,sources={str(f.relative_to(ROOT)):digest(f) for f in files},
                proposal=dict(parent=o.IDENTITY,trials=ref['trials']))


@contextmanager
def bind():
    # Same process-local horizon for the command factory, resolver and worker guards.
    with patch.multiple(o,FILE=FILE,OUT=OUT,ARMS=ARMS,SEED=SEED,PROOF=PROOF,rows=rows), \
            patch.object(o,'spec',spec),patch.object(t,'config',config),patch.object(rsp,'STEPS',SCHEDULE):
        yield


if __name__=='__main__':
    if sys.argv[1:2] in (['check'],['verify'],['resolve']):
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    with bind():
        require(o.main.__globals__['spec'] is spec and o.FILE==FILE,'binding')
        o.main()

"""Independent KC12 CPU reconstruction from an externally sealed KS07 and panel."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import check_kc11_fixtures as frozen
from check_kc09 import FIXED, check_parity, compare, task
from check_kc11_fixtures import c, exclusions

BASE = 636000000
COUNT = 1232
ACTORS = ('founder', 'ordinary', 'mixed', 'targeted', 'kc05', 'student', 'prior', 'oldblend',
          'pair', 'blend', 'targetblend')
RIVALS = ('dc', 'k2')
ROOT = c.ROOT/'kc12'
KS = c.ROOT/'ks07'
CONTROL = c.ROOT/'kc12-controls'
TRAIN = 'cce47c89158c1be8f9bf965c2791ce92cd80202fe30c69e60d11b147a2bc9c40'
ALLOCATION = '406a88db0e33b9c47448591891a291f3483d04353e83df01fbf3bc64cc527912'
PRIOR = '55b4234e2306c94060407d9f320acc1690e7774220dd9f6b85c1432ad715c1a4'
RECEIPT = 'fd711c52d452279e9ef5f64159d5e98af13a74bdc4186a7f87c69d30fce35bee'
SCORE = 'e0c810ee98f9bf549098dd7567d7e9e66040169bc96cf65368acf8e31168cf5b'


def _bound(stream):
    # Restore KC11 even if a caller stops after one batch. K2 writes 16 in its physical seat.
    while True:
        with patch.multiple(frozen, ACTORS=ACTORS, RIVALS=RIVALS, BASE=BASE, COUNT=COUNT, task=task):
            item = next(stream, None)
        if item is None:
            return
        yield item


def fixtures():
    return _bound(frozen.fixtures())


def batches(root, plan, receipt):
    return _bound(frozen.batches(root, plan, receipt))


def actors(previous,seal,files):
    assert c.sha(KS/'complete.json')==seal
    closure = c.load(KS/'complete.json')
    assert c.sha(KS/'plan.json')==closure['allocation']==ALLOCATION
    allocation = c.load(KS/'plan.json')
    spec = allocation['spec']
    assert sha256(c.canonical(spec)+b'\n').hexdigest()==allocation['pin']==TRAIN
    assert spec['protocol']=='KS07' and spec['sources'].items()<=files.items()
    assert spec['proof']['kc11']==RECEIPT and spec['score']==SCORE
    assert set(closure['records'])==set(spec['tables'])=={'mixed','ordinary','targeted'}
    blocked = exclusions()
    assert len(blocked)==290
    for table in spec['tables'].values():
        assert len(table)==256 and all(tuple(sorted(row[3:])) in blocked for row in table)
    paths,ids = {},{}
    rivals = c.load(c.ROOT/'kc10/plan.json')
    assert sha256(c.canonical(rivals)).hexdigest()==previous['kc10']
    for key,(relative,w,m) in FIXED.items():
        paths[key],ids[key] = str(c.ROOT/relative),[w,m]
        assert paths[key]==rivals['paths'][key] and ids[key]==rivals['models'][key]
    aliases = dict(founder='founder', student='student', prior='mixed', kc05='kc05',
                   oldblend='blend', pair='pair')
    for key,alias in aliases.items():
        paths[key],ids[key] = previous['paths'][alias],previous['models'][alias]
    for key,digest in closure['records'].items():
        path = KS/key/'receipt.json'
        assert c.sha(path)==digest
        rec = c.load(path)
        n = 688128000
        assert rec['learner_steps']==n and rec['updates']==n//24576 and rec['physical_steps']==2*n
        assert rec['pin']==TRAIN and rec['seed']==149021 and rec['initial']['sha256']==ids['founder'][0]
        paths[key] = str(KS/key/f'train/checkpoints/policy-{2*n}.bin')
        assert paths[key]==rec['path']
        side = c.load(Path(paths[key]+'.json'))
        assert side['step']==2*n and side['learner_steps']==n
        ids[key] = [rec['endpoint']['sha256'],rec['endpoint']['metadata_sha256']]
    for key,path in paths.items():
        assert ids[key]==[c.sha(Path(path+suffix)) for suffix in ('','.json')]
        assert c.load(Path(path+'.json'))['weights_sha256']==ids[key][0]
    template = Path(previous['paths']['blend']+'.json')
    assert c.sha(template)==previous['models']['blend'][1]
    for key,x,y in [('blend','founder','mixed'),('targetblend','founder','targeted')]:
        a,b = [np.fromfile(paths[k],dtype='<f4') for k in (x,y)]
        assert a.shape==b.shape and a.size>0
        mid = np.add(a,b)*np.float32(.5)
        path = CONTROL/(key+'.bin')
        assert np.isfinite(mid).all() and path.read_bytes()==mid.tobytes()
        meta = c.load(template)
        meta['weights_sha256'] = c.sha(path)
        meta['config'].update(study=seal,algorithm=f'KC12 {x} and {y}')
        sidecar = path.with_suffix('.bin.json')
        assert c.canonical(meta)==c.canonical(c.load(sidecar))
        paths[key],ids[key] = str(path),[c.sha(path),c.sha(sidecar)]
    assert len({w for w,m in ids.values()})==13
    return paths,ids


def validate_plan(plan,pin,seal):
    assert __debug__ and sha256(c.canonical(plan)).hexdigest()==pin
    assert plan['study']=='KC12' and plan['kc']==TRAIN and plan['ks']==seal
    prior = c.ROOT/'kc11'
    previous = c.load(prior/'plan.json')
    assert sha256(c.canonical(previous)).hexdigest()==plan['kc11']==PRIOR
    assert c.sha(prior/'receipt.json')==RECEIPT and c.sha(prior/'score.json')==SCORE
    assert plan['numpy']==np.__version__ and plan['torch']==previous['torch']
    assert plan['env']==dict(previous['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs'))
    assert previous['inputs']==plan['inputs'] and previous['files'].items()<=plan['files'].items()
    for name in ('KC12.md','kc12.py','kc12_score.py','check_kc12.py','check_kc12_score.py',
                 'test_kc12.py','test_kc12_score.py','test_check_kc12.py','test_check_kc12_score.py',
                 'kc12_phases.py','test_kc12_phases.py'):
        assert str((c.HERE/name).relative_to(c.HERE.parents[2])) in plan['files']
    for group in ('files','inputs'):
        assert all(c.sha(c.HERE.parents[2]/k)==v for k,v in plan[group].items())
    assert actors(previous,seal,plan['files'])==(plan['paths'],plan['models'])
    assert plan['pilots']==[[name,'founder',BASE+500000+i*1000] for i,name in enumerate(ACTORS+RIVALS)]
    assert len(plan['tasks'])==COUNT
    for fx,entry in zip(fixtures(),plan['tasks'],strict=True):
        assert c.canonical(task(*fx))==c.canonical(entry),fx[0]


def verify(seal,pin,receipt_sha):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    assert c.sha(ROOT/'receipt.json')==receipt_sha and (ROOT/'score.json').is_file()
    plan,receipt = c.load(ROOT/'plan.json'),c.load(ROOT/'receipt.json')
    validate_plan(plan,pin,seal)
    assert receipt['pin']==pin and set(receipt)=={'pin','parity','games'}
    check_parity(plan,receipt)
    from check_kc12_score import reconstruct
    result = reconstruct(batches(ROOT,plan,receipt))
    compare(c.load(ROOT/'score.json'),result)
    assert c.sha(ROOT/'receipt.json')==receipt_sha and sha256(c.canonical(c.load(ROOT/'plan.json'))).hexdigest()==pin
    return dict(pin=pin,receipt=receipt_sha,**{k:v for k,v in result.items() if k!='groups'})


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

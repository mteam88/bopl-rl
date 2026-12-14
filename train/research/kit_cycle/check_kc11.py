"""Independent KC11 CPU reconstruction from an externally sealed KS06 and panel."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from check_kc09 import check_parity, compare
from check_kc11_fixtures import ACTORS, BASE, COUNT, RIVALS, batches, c, exclusions, fixtures, task
from check_kc11_score import reconstruct

ROOT = c.ROOT/'kc11'
KS = c.ROOT/'ks06'
CONTROL = c.ROOT/'kc11-controls'
TRAIN = '7ac46485c935109f9f47f3b0688b54b8331dcef857e9840ef79629653b3cc6c4'
ALLOCATION = '44ce740bb23b880abb5dae3d1ee36eb9abf3b22955d8ddeff07dbda35895d9be'
PRIOR = '46216468be73505913f8a75c2c16757ecac95a77154e8c8bc24edc7974b3c792'
RECEIPT = 'a930ce20c447243547cbda3ed07b62c65992423052e79c7783818cd135c2c1d2'
SCORE = '6f586770c8b5b849e154e804688d7be057c585d3ab8cbb320981b6311ea8816e'


def actors(previous,seal,files):
    assert c.sha(KS/'complete.json')==seal
    closure = c.load(KS/'complete.json')
    assert c.sha(KS/'plan.json')==closure['allocation']==ALLOCATION
    allocation = c.load(KS/'plan.json')
    spec = allocation['spec']
    assert sha256(c.canonical(spec)+b'\n').hexdigest()==allocation['pin']==TRAIN
    assert spec['protocol']=='KS06' and spec['sources'].items()<=files.items()
    assert spec['proof']['kc10']==RECEIPT and spec['score']==SCORE
    assert set(closure['records'])==set(spec['tables'])=={'mixed','ordinary','roll','bow'}
    blocked = exclusions()
    assert len(blocked)==290
    for table in spec['tables'].values():
        assert len(table)==256 and all(tuple(sorted(row[3:])) in blocked for row in table)
    paths,ids = {},{}
    for key,(relative,w,m) in c.FIXED.items():
        paths[key],ids[key] = str(c.ROOT/relative),[w,m]
    assert ids['founder']==previous['models']['founder']
    for key,alias in [('student','student'),('prior','mixed'),('kc05','kc05')]:
        paths[key],ids[key] = previous['paths'][alias],previous['models'][alias]
    for key,digest in closure['records'].items():
        path = KS/key/'receipt.json'
        assert c.sha(path)==digest
        rec = c.load(path)
        n = 245760000 if key in ('bow','roll') else 491520000
        assert rec['learner_steps']==n and rec['updates']==n//24576 and rec['physical_steps']==2*n
        assert rec['pin']==TRAIN and rec['seed']==141619 and rec['initial']['sha256']==ids['founder'][0]
        paths[key] = str(KS/key/f'train/checkpoints/policy-{2*n}.bin')
        assert paths[key]==rec['path']
        ids[key] = [rec['endpoint']['sha256'],rec['endpoint']['metadata_sha256']]
    for key,path in paths.items():
        assert ids[key]==[c.sha(Path(path+suffix)) for suffix in ('','.json')]
        assert c.load(Path(path+'.json'))['weights_sha256']==ids[key][0]
    template = Path(previous['paths']['blend']+'.json')
    assert c.sha(template)==previous['models']['blend'][1]
    for key,x,y in [('blend','founder','mixed'),('pair','roll','bow')]:
        a,b = [np.fromfile(paths[k],dtype='<f4') for k in (x,y)]
        assert a.shape==b.shape and a.size>0
        mid = np.add(a,b)*np.float32(.5)
        path = CONTROL/(key+'.bin')
        assert np.isfinite(mid).all() and path.read_bytes()==mid.tobytes()
        meta = c.load(template)
        meta['weights_sha256'] = c.sha(path)
        meta['config'].update(study=seal,algorithm=f'KC11 {x} and {y}')
        sidecar = path.with_suffix('.bin.json')
        assert c.canonical(meta)==c.canonical(c.load(sidecar))
        paths[key],ids[key] = str(path),[c.sha(path),c.sha(sidecar)]
    assert len({w for w,m in ids.values()})==12
    return paths,ids


def validate_plan(plan,pin,seal):
    assert __debug__ and sha256(c.canonical(plan)).hexdigest()==pin
    assert plan['study']=='KC11' and plan['kc']==TRAIN and plan['ks']==seal
    prior = c.ROOT/'kc10'
    previous = c.load(prior/'plan.json')
    assert sha256(c.canonical(previous)).hexdigest()==plan['kc10']==PRIOR
    assert c.sha(prior/'receipt.json')==RECEIPT and c.sha(prior/'score.json')==SCORE
    assert plan['numpy']==np.__version__ and plan['torch']==previous['torch']
    assert plan['env']==dict(previous['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs'))
    assert previous['inputs']==plan['inputs'] and previous['files'].items()<=plan['files'].items()
    for group in ('files','inputs'):
        assert all(c.sha(c.HERE.parents[2]/k)==v for k,v in plan[group].items())
    assert actors(previous,seal,plan['files'])==(plan['paths'],plan['models'])
    assert plan['pilots']==[[name,'founder',BASE+500000+i*1000] for i,name in enumerate(ACTORS+RIVALS)]
    assert len(plan['tasks'])==COUNT
    for fx,entry in zip(fixtures(),plan['tasks'],strict=True):
        assert c.canonical(task(*fx))==c.canonical(entry),fx[0]


def verify(seal,pin,receipt_hash):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    assert c.sha(ROOT/'receipt.json')==receipt_hash and (ROOT/'score.json').is_file()
    plan,receipt = c.load(ROOT/'plan.json'),c.load(ROOT/'receipt.json')
    validate_plan(plan,pin,seal)
    assert receipt['pin']==pin and set(receipt)=={'pin','parity','games'}
    check_parity(plan,receipt)
    result = reconstruct(batches(ROOT,plan,receipt))
    compare(c.load(ROOT/'score.json'),result)
    assert c.sha(ROOT/'receipt.json')==receipt_hash and c.load(ROOT/'plan.json')==plan
    return dict(pin=pin,receipt=receipt_hash,**{k:v for k,v in result.items() if k!='groups'})


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

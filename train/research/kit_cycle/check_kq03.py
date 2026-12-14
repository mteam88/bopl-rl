"""Independent CPU reconstruction for KQ03. Shares the KQ02 task packer and statistics."""
import json
import os
import sys
from unittest.mock import patch

import numpy as np

import check_kq02 as c
from kq02_effects import checked_contrasts

ROOT = c.ROOT/'kq03'
T = 'e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50'


def fixtures():
    forbidden = c.exclusions()
    studied = {tuple(sorted(a)) for a,_ in c.KITS.values()}
    for index,family in enumerate(('roll','bow','other')):
        target = family!='other'
        actors = c.REFS+(family,) if target else c.REFS
        partition = np.random.default_rng(625100000+index).permutation(124)
        for block in range(4 if target else 8):
            base = 625000000+10000*index+1000*block
            maps = np.random.default_rng(base^0x5a5a5a5a).permutation(124).tolist()
            fixed = set(partition[31*block:31*(block+1)])
            gen = np.random.default_rng(base)

            def draw(exclude):
                while True:
                    kit = gen.choice(c.POOL,3).tolist()
                    if tuple(sorted(kit)) not in exclude:
                        return kit

            pairs = []
            for m in maps:
                left = None if target else draw(studied)
                right = c.KITS[family][1] if target and m in fixed else draw(forbidden)
                pairs.append((left,right))
            for order,kit in enumerate(c.ORDERS.get(family,[None])):
                rows = []
                for j,(a,b) in enumerate(pairs):
                    a = list(kit) if target else a
                    for side in (0,1):
                        rows.append(dict(seed_base=base,pair=j,seed=base+j,map=maps[j],side=side,
                                         a_kit=a,kits=b+a if side else a+b))
                for actor in actors:
                    yield f'{family}_{block}_{order}_{actor}',family,actor,('dc','r2')[block%2],rows


def validate_plan(plan,pin):
    assert c.sha256(c.canonical(plan)).hexdigest()==pin and plan['ks']==T and plan['kc']==c.TRAIN
    assert plan['study']=='KQ03' and plan['numpy']==np.__version__
    assert plan['env']['BOPL_RL_LOG_DIR']==str(ROOT/'logs')
    for name in ('inputs','files'):
        assert plan[name] and all(c.sha(c.HERE.parents[2]/k)==v for k,v in plan[name].items())
    paths,ids = c.actor_ids(T)
    assert paths==plan['paths'] and ids==plan['models']
    assert plan['pilots']==[[name,'founder',625500000+i*1000] for i,name in enumerate((*c.FIXED,*c.ARMS))]
    assert c.canonical(plan['tasks'])==c.canonical([c.task(*x) for x in fixtures()])


def verify(pin,receipt_hash):
    assert c.sha(ROOT/'receipt.json')==receipt_hash and (ROOT/'score.json').is_file()
    plan,receipt = c.load(ROOT/'plan.json'),c.load(ROOT/'receipt.json')
    validate_plan(plan,pin)
    assert receipt['pin']==pin
    for (a,b,seed),row in zip(plan['pilots'],receipt['parity'],strict=True):
        n = row['steps_per_seat']
        assert type(n) is int and 2<=n<=64
        assert row==dict(a=plan['models'][a],b=plan['models'][b],seed=seed,device='cuda',
                         gate='strided-fp32-exact-v1',steps_per_seat=n,rows=496*n,max_abs=0.)
    with patch.object(c,'fixtures',fixtures):
        batches = list(c.verify_batches(ROOT,plan,receipt))
    score = c.load(ROOT/'score.json')
    c.compare(score,c.reconstruct(batches))
    profiles = checked_contrasts(batches,score)
    assert c.sha(ROOT/'receipt.json')==receipt_hash and c.load(ROOT/'plan.json')==plan
    return dict(seal=T,pin=pin,receipt=receipt_hash,nominations=score['nominations'],profiles=profiles)


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

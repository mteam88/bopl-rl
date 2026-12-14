"""Descriptive donor signal. Equal weights over Roll, Bow and unrelated kits."""
import json
import os
import sys

import numpy as np

import check_kq03 as q

FAMILIES = ('roll','bow','other')
PANEL = '9dc835593e6d34ef107e4535f2bf9b2de86010c9a7110ce0f68d91910e7f3a75'


def estimates(batches,score):
    # First aggregate within (pilot, family, rival, map). All selected comparisons
    # share the complete panel's paired starts. Keep the covariance across families.
    results = {}
    for family,actor,rival,rows in batches:
        name = 'specialist' if actor==family else actor
        arr = results.setdefault((name,family,rival),np.zeros((124,3)))
        for x in rows:
            y = {'a':100,'draw':50,'b':0}[x['outcome']]
            arr[x['map']] += [1,y,50 if x['ticks']>=6960 else y]
    out = {}
    chosen = {f:score['nominations'].get(f) or 'founder' for f in FAMILIES}
    for group,rivals in [('both',('dc','r2')),('dc',('dc',)),('r2',('r2',))]:
        def component(f,name):
            counts,points,late = sum(results[name,f,r] for r in rivals).T
            assert (counts==(8 if f=='other' else 24)*len(rivals)).all()
            cell = score['groups'][f if group=='both' else f+'/'+group][name]
            assert counts.sum()==cell['games']
            value = np.stack([points,late])/counts
            np.testing.assert_allclose(value.mean(1),100*np.array([cell['score'],cell['late_as_draw']]),
                                       rtol=0,atol=1e-10)
            return value
        donor = np.mean([component(f,chosen[f]) for f in FAMILIES],axis=0)
        joint = np.mean([component(f,'joint') for f in FAMILIES],axis=0)
        cells = {}
        def paired(delta):
            return {metric:[float(x.mean()),float(1.96*x.std(ddof=1)/np.sqrt(124))]
                    for x,metric in zip(delta,('delta_pp','late_delta_pp'),strict=True)}
        for actor in q.c.REFS:
            ref = np.mean([component(f,actor) for f in FAMILIES],axis=0)
            cells[actor] = paired(donor-ref)
            if actor=='ordinary':
                joint_vs_ordinary = paired(joint-ref)
        out[group] = dict(donor_pct=donor[0].mean(),late_donor_pct=donor[1].mean(),minus=cells,
                          joint_pct=joint[0].mean(),joint_vs_ordinary=joint_vs_ordinary)
    return dict(routes=chosen,groups=out)


def main(seal):
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    check = q.verify(PANEL,seal)
    plan,receipt,score = [q.c.load(q.ROOT/(f+'.json')) for f in ('plan','receipt','score')]
    assert check['nominations']==score['nominations']
    with q.patch.object(q.c,'fixtures',q.fixtures):
        result = estimates(q.c.verify_batches(q.ROOT,plan,receipt),score)
    assert q.c.sha(q.ROOT/'receipt.json')==seal
    print(json.dumps(dict(receipt=seal,**result),indent=2,allow_nan=False))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    main(*sys.argv[1:])

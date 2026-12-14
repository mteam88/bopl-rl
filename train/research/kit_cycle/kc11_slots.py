"""Descriptive KC11 phase and permutation effects after closure. No qualification gates."""
import json
import os
import sys

import numpy as np

import check_kc11 as audit
from check_kc11_score import panel, PILOTS, MAPS

PHASES = ('through600','601to6959','from6960')


def estimate(x):
    assert x.shape==(MAPS,)
    return [float(x.mean()),float(1.96*x.std(ddof=1)/MAPS**.5)]


def split(diff):
    result = {k:estimate(x) for k,x in zip(PHASES,diff.T,strict=True)}
    return dict(total=estimate(diff.sum(1)),**result)


def summarize(stream,score):
    # panel() independently joins both seats of every shared order and sorts by map.
    data,subsets,weights = panel(stream)
    groups = score['groups']
    def cell(label):
        indices = subsets[label]
        times,points = data[:,indices,:].transpose(2,0,1)
        w = weights[indices] if label=='overall' else np.ones(len(indices),int)
        counts = w.reshape(MAPS,-1).sum(1)
        assert (counts==counts[0]).all()
        # Include all starts, with zero contribution outside the given phase.
        signed = (points-1)*w
        values = np.stack([(signed*mask).reshape(len(PILOTS),MAPS,-1).sum(2)
                           for mask in (times<=600,(times>600)&(times<6960),times>=6960)],axis=2)
        out = {}
        for i,name in enumerate(PILOTS):
            row = groups[label][name]
            assert row['games']==len(indices)
            d = out[name] = 50*values[i]/counts[0]
            np.testing.assert_allclose([50+d.sum(1).mean(),50+d[:,:2].sum(1).mean()],
                                       [100*row['score'],100*row['late_as_draw']],rtol=0,atol=1e-10)
        return out

    phases,teachers = {},{}
    for label in ('roll','bow','other','overall','brawl','brawl/all'):
        x = cell(label)
        def checked(actor,ref):
            d = x[actor]-x[ref]
            official = groups[label][actor]
            for field,measure in [('minus_pp',d),('late_minus_pp',d[:,:2])]:
                np.testing.assert_allclose(estimate(measure.sum(1)),official[field][ref],rtol=0,atol=1e-10)
            return split(d)
        phases[label] = dict(games=groups[label]['mixed']['games'],
                             mixed_minus={k:checked('mixed',k) for k in PILOTS if k!='mixed'})
        if label in ('roll','bow'):
            teachers[label] = x[label]-x['mixed']
            phases[label]['specialist_minus'] = {k:checked(label,k) for k in ('mixed','ordinary','founder')}
    primary = (teachers['roll']+teachers['bow'])/2
    np.testing.assert_allclose(estimate(primary.sum(1)),score['primary_pp'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(estimate(primary[:,:2].sum(1)),score['late_primary_pp'],rtol=0,atol=1e-10)

    def contrast(lhs,rhs):
        a,b = cell('brawl/'+lhs),cell('brawl/'+rhs)
        diff = {k:a[k]-b[k] for k in PILOTS}
        return dict(games_each=groups['brawl/'+lhs]['mixed']['games'],
                    change={k:split(v) for k,v in diff.items()},
                    mixed_change_minus={k:split(diff['mixed']-diff[k]) for k in ('founder','ordinary','prior')})

    # For original (A,B,Dash) the permutations are ABD ADB BAD BDA DAB DBA.
    # Compare the order of A and B with Dash held in exactly the same slot.
    pairs = [('dash0','dash2'),('dash1','dash2'),('dash0','dash1'),
             ('order3','order1'),('order5','order4')]
    pairs.extend((f'order{i}','order0') for i in range(1,6))
    return dict(primary_pp=split(primary),phases_pp=phases,
                brawl_pp={f'{a}_minus_{b}':contrast(a,b) for a,b in pairs})


def report(seal,pin,receipt_sha,score_sha):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
    root = audit.ROOT
    assert audit.c.sha(root/'score.json')==score_sha
    audit.verify(seal,pin,receipt_sha)
    plan,receipt,score = [audit.c.load(root/(k+'.json')) for k in ('plan','receipt','score')]
    result = summarize(audit.batches(root,plan,receipt),score)
    assert audit.c.sha(root/'receipt.json')==receipt_sha and audit.c.sha(root/'score.json')==score_sha
    return dict(training=seal,pin=pin,receipt=receipt_sha,score=score_sha,**result)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))

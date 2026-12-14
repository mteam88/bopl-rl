"""Diagnostic after both KC10 verifiers. Keep every start in each phase denominator."""
import json
import os
import sys

import numpy as np

import check_kc10 as audit

PIN = '46216468be73505913f8a75c2c16757ecac95a77154e8c8bc24edc7974b3c792'
FIELDS = ('wins','losses','draws')
PHASES = ('through600','601to6959','from6960')
REFERENCES = ('joint','ordinary','blend','student')


def summarize(stream,groups):
    # Full phase-by-outcome table per map. Each actor sees the same starts by design.
    totals = {f:{key:np.zeros((124,3,3),np.int64) for key in audit.ACTORS} for f in audit.FAMILIES}
    for family,key,_,rows in stream:
        for row in rows:
            tick = row['ticks']
            phase = int(tick>600)+int(tick>=6960)
            totals[family][key][row['map'],phase,('a','b','draw').index(row['outcome'])] += 1

    def estimate(x):
        assert x.shape==(124,)
        return [float(x.mean()),float(1.96*x.std(ddof=1)/124**.5)]

    def split(diff):
        return dict(total=estimate(diff.sum(1)),
                    **{k:estimate(x) for k,x in zip(PHASES,diff.T,strict=True)})

    result,points = {},{}
    for family,actors in totals.items():
        n = groups[family]['mixed']['games']
        points[family] = {}
        for key,cube in actors.items():
            assert n>0 and (cube.sum((1,2))*124==n).all()
            official = groups[family][key]
            for i,field in enumerate(FIELDS):
                assert cube[:,:,i].sum()==official[field]
                assert cube[:,0,i].sum()==official['early_'+field]
                assert cube[:,2,i].sum()==official['late_'+field]
            points[family][key] = 50*(cube[:,:,0]-cube[:,:,1])*124/n
        cell = result[family] = dict(starts_per_actor=n,mixed_minus={})
        for ref in REFERENCES:
            diff = points[family]['mixed']-points[family][ref]
            effect = cell['mixed_minus'][ref] = split(diff)
            official = groups[family]['mixed']
            np.testing.assert_allclose(effect['total'],official['minus_pp'][ref],atol=1e-10)
            np.testing.assert_allclose(estimate(diff[:,:2].sum(1)),official['late_minus_pp'][ref],atol=1e-10)
    # Subtract on each map before computing uncertainty. The two orders share the very same starts.
    rotation = {k:points['rotated'][k]-points['brawl'][k] for k in audit.ACTORS}
    return dict(phase_contributions_pp=result,
                rotation_pp={k:split(d) for k,d in rotation.items()},
                mixed_rotation_minus_pp={k:split(rotation['mixed']-rotation[k]) for k in REFERENCES})


def report(receipt_sha,score_sha):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    root = audit.ROOT
    assert audit.c.sha(root/'score.json')==score_sha
    audit.verify(PIN,receipt_sha)
    plan,receipt,score = [audit.c.load(root/(key+'.json')) for key in ('plan','receipt','score')]
    result = summarize(audit.batches(plan,receipt),score['groups'])
    assert audit.c.sha(root/'receipt.json')==receipt_sha and audit.c.sha(root/'score.json')==score_sha
    return dict(pin=PIN,receipt=receipt_sha,score=score_sha,**result)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))

"""Descriptive KC12 phase and Bow order effects after closure. No qualification gates."""
import json
import os
import sys

import numpy as np

import check_kc12 as audit
from check_kc12_score import panel, PILOTS
from kc11_slots import MAPS, estimate, split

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

    phases, effects = {}, {}
    labels = ['roll','bow','other','overall','brawl','brawl/all']
    for label in ('bow','bow/dc','bow/k2'):
        labels.extend([label+'/first',label+'/last'])
    for label in labels:
        x = cell(label)
        def checked(actor,ref):
            d = x[actor]-x[ref]
            official = groups[label][actor]
            for field,measure in [('minus_pp',d),('late_minus_pp',d[:,:2])]:
                np.testing.assert_allclose(estimate(measure.sum(1)),official[field][ref],rtol=0,atol=1e-10)
            return split(d)
        phases[label] = dict(games=groups[label]['mixed']['games'],
                             mixed_minus={k:checked('mixed',k) for k in PILOTS if k!='mixed'},
                             targeted_minus={k:checked('targeted',k) for k in PILOTS if k!='targeted'},
                             prior_minus_oldblend=checked('prior','oldblend'))
        if label.endswith(('/first','/last')):
            effects[label] = dict(targeted=x['targeted']-x['mixed'],prior=x['prior']-x['oldblend'])
    paired = {}
    for label in ('bow','bow/dc','bow/k2'):
        first,last = effects[label+'/first'],effects[label+'/last']
        pairs = paired[label] = dict(targeted=split(last['targeted']-first['targeted']),
                                     prior=split(first['prior']-last['prior']))
        for key,value in pairs.items():
            np.testing.assert_allclose(value['total'],score['interactions'][label][key],rtol=0,atol=1e-10)
    return dict(phases_pp=phases,interactions_pp=paired)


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

"""Descriptive KC14 phase and Roll coverage effects after closure. No qualification gates."""
import json
import os
import sys

import numpy as np

import check_kc14 as audit
from check_kc14_score import panel, PILOTS
from kc11_slots import MAPS, estimate, split

def summarize(stream,score):
    # panel() independently joins both seats of every shared order and sorts by map.
    data,subsets,weights = panel(stream)
    groups = score['groups']
    def cell(label):
        indices = subsets[label]
        times,points = data[:,indices,:].transpose(2,0,1)
        w = weights[indices] if label.split('/')[0]=='overall' else np.ones(len(indices),int)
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
    labels = ['roll','roll/random','roll/counter','bow','other','overall','overall/dc',
              'overall/k2','brawl','brawl/all']
    labels.extend(f'{family}/order{i}' for family in ('roll','bow','brawl') for i in range(6))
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
                             coverage_minus={k:checked('coverage',k) for k in PILOTS if k!='coverage'},
                             prior_minus_oldblend=checked('prior','oldblend'))
        if label in ('roll/random','roll/counter'):
            effects[label] = dict(coverage=x['coverage']-x['mixed'],prior=x['prior']-x['oldblend'])
    paired = {}
    for key, random in effects['roll/random'].items():
        paired[key] = split(random-effects['roll/counter'][key])
        np.testing.assert_allclose(paired[key]['total'],score['interactions'][key],rtol=0,atol=1e-10)
    return dict(phases_pp=phases, interactions_pp=paired, failures=failures(score))


def failures(score):
    # Report every failed comparison, including those after a failed prerequisite.
    failed = {k:[] for k in ('allocation', 'mixed', 'coverage')}

    def test(group, label, actor, ref, minimum=None, lower=False, value=None):
        if value is None:
            value = score['groups'][label][actor]['minus_pp'][ref]
        mean, width = value
        if (mean <= 0 if minimum is None else mean < minimum) or (lower and mean <= width):
            failed[group].append(dict(label=label, actor=actor, ref=ref, estimate_pp=value,
                                      minimum_pp=minimum, require_positive_lower=lower))

    test('allocation','roll/random','coverage','mixed',2,True)
    for rival in ('dc','k2'):
        test('allocation','roll/random/'+rival,'coverage','mixed',value=score['rival_random_pp'][rival])
    test('allocation','overall','coverage','mixed')
    for label in ('roll/counter','bow'):
        test('allocation',label,'coverage','mixed',-2)
    for actor, midpoint in [('mixed','blend'), ('coverage','coverblend')]:
        for ref in ('ordinary','kc05',midpoint):
            test(actor,'overall',actor,ref,3,True)
            for rival in ('dc','k2'):
                test(actor,'overall/'+rival,actor,ref)
        for ref in ('student','prior','pair'):
            test(actor,'overall',actor,ref)
        for label in ('roll','bow'):
            test(actor,label,actor,'founder',0)
        for label in ('other','brawl','brawl/all'):
            for ref in ('ordinary','founder'):
                test(actor,label,actor,ref,-2)
        assert bool(failed[actor]) != score['passed'][actor]
    assert bool(failed['allocation']) != score['allocation']
    return failed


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

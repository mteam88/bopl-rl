"""Exploratory split of the sealed KC09 contrast by when games finished."""
import json
import os

import numpy as np

import check_kc09 as check

P = '783add8d34787b38bb103dbd538f9dbaa0a19f68e06022007d36ac9220341941'
R = '32183354dd9481d4777f1c1cb4f1572dc6c8b30dce9d4737477c3a0b0f10cd7b'
S = 'c183ff83d73b0746182960eb101d89c3a2397c7e14b03d77502581a51e89ce5c'


def report():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    root = check.ROOT
    assert check.c.sha(root/'receipt.json')==R and check.c.sha(root/'score.json')==S
    plan,receipt,score = [check.c.load(root/(key+'.json')) for key in ('plan','receipt','score')]
    check.validate_plan(plan,P)
    assert receipt['pin']==P
    groups = score['groups']
    phases = ('through600','601to6959','from6960')
    totals = {f:{key:np.zeros((124,3,3),np.int64) for key in check.ACTORS} for f in check.FAMILIES}
    for family,key,rival,rows in check.batches(plan,receipt):
        for row in rows:
            t = row['ticks']
            totals[family][key][row['map'],int(t>600)+int(t>=6960),('a','b','draw').index(row['outcome'])] += 1
    result = {}
    for family,actors in totals.items():
        cell = result[family] = {}
        n = groups[family]['ordinary']['games']
        for key,cube in actors.items():
            assert (cube.sum((1,2))*124==n).all()
            official = groups[family][key]
            for i,field in enumerate(('wins','losses','draws')):
                assert cube[:,:,i].sum()==official[field]
                assert cube[:,0,i].sum()==official['early_'+field]
                assert cube[:,2,i].sum()==official['late_'+field]
        for key in check.CANDIDATES:
            def delta(a):
                return 50*(a[:,:,0]-a[:,:,1])*124/n
            diff = delta(actors[key])-delta(actors['ordinary'])
            def estimate(x):
                return [x.mean(),1.96*x.std(ddof=1)/124**.5]
            cell[key] = {phase:estimate(x) for phase,x in zip(phases,diff.T,strict=True)}
            np.testing.assert_allclose(estimate(diff.sum(1)),groups[family][key]['minus_pp']['ordinary'])
            np.testing.assert_allclose(estimate(diff[:,:2].sum(1)),groups[family][key]['late_minus_pp']['ordinary'])
    assert check.c.sha(root/'receipt.json')==R and check.c.sha(root/'score.json')==S
    return dict(receipt=R,reference='ordinary',phases_pp=result)


if __name__=='__main__':
    print(json.dumps(report(),indent=2,allow_nan=False))

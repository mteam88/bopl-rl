"""Map-paired contributions of the four registered KC11 teaching assignments."""
from itertools import product
import json
import sys

import numpy as np

import check_kc11 as audit
from check_kc11_score import MAPS, PILOTS, RIVALS, decisions, panel
from kc11_slots import estimate

FAMILIES = ('roll','bow','other')
REFS = tuple(x for x in PILOTS if x not in ('roll','bow'))


def summarize(stream,score):
    data,subsets,_ = panel(stream)
    groups = score['groups']
    passed,teachers = decisions(groups)
    assert passed==score['passed'] and teachers==score['teachers']
    result = {}
    for suffix in ('',*(f'/{rival}' for rival in RIVALS)):
        tables = {}
        for family in FAMILIES:
            label = family+suffix
            ticks,points = data[:,subsets[label]].transpose(2,0,1)
            fields = np.stack((points,np.where(ticks>=6960,1,points)))
            # Each family contributes equally despite unequal numbers of games.
            maps = fields.reshape(2,len(PILOTS),MAPS,-1).mean(-1)*50
            for i,actor in enumerate(PILOTS):
                row = groups[label][actor]
                assert points.shape[1]==row['games']
                np.testing.assert_allclose(maps[:,i].mean(1),[100*row['score'],100*row['late_as_draw']],
                                           atol=1e-10,rtol=0)
                tables[family,actor] = maps[:,i]
        def assign(actors):
            return np.stack([tables[f,a] for f,a in zip(FAMILIES,actors,strict=True)])

        refs = {name:assign([name]*3) for name in REFS}
        for actor,values in refs.items():
            row = groups['overall'+suffix][actor]
            np.testing.assert_allclose(values.mean((0,2)),[100*row['score'],100*row['late_as_draw']],
                                       atol=1e-10,rtol=0)
        cases = result[suffix[1:] or 'all'] = {}
        for flags in product((False,True),repeat=2):
            selected = [f if use else 'mixed' for f,use in zip(FAMILIES[:2],flags,strict=True)]
            selected.append('ordinary')
            name = '_'.join(selected[:2])
            rows = [groups[f+suffix][a] for f,a in zip(FAMILIES,selected,strict=True)]
            case = cases[name] = {k:sum(x[k] for x in rows) for k in ('games','wins','losses','draws')}
            assert case['games']==(7936 if suffix else 15872)==case['wins']+case['losses']+case['draws']
            values = assign(selected)
            for i,key in enumerate(('terminal','late_as_draw')):
                contrib = (values[:,i]-refs['mixed'][:,i])/3
                case[key] = dict(score_pct=float(values[:,i].mean()),
                    minus_pp={k:estimate((values[:,i]-v[:,i]).mean(0)) for k,v in refs.items()},
                    vs_mixed_contributions_pp={f:estimate(d) for f,d in zip(FAMILIES,contrib,strict=True)})
        for key in ('terminal','late_as_draw'):
            for ref in REFS:
                def delta(case):
                    return np.array(cases[case][key]['minus_pp'][ref])
                # Swapping one teacher has the same marginal effect with either other teacher.
                assert abs(delta('roll_bow')[0]+delta('mixed_mixed')[0]-
                           delta('roll_mixed')[0]-delta('mixed_bow')[0])<1e-10
    chosen = '_'.join(f if teachers[f] else 'mixed' for f in FAMILIES[:2]) if any(teachers.values()) else None
    return dict(qualified_assignment=chosen,groups=result)


def report(seal,pin,receipt_sha,score_sha):
    root = audit.ROOT
    official = audit.verify(seal,pin,receipt_sha)
    assert audit.c.sha(root/'score.json')==score_sha
    plan,receipt,score = [audit.c.load(root/(k+'.json')) for k in ('plan','receipt','score')]
    assert official['teachers']==score['teachers']
    result = summarize(audit.batches(root,plan,receipt),score)
    assert audit.c.sha(root/'receipt.json')==receipt_sha and audit.c.sha(root/'score.json')==score_sha
    return dict(training=seal,pin=pin,receipt=receipt_sha,score=score_sha,**result)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))

"""Exploratory Bow vs Drill placement contrast, after both KC11 checks."""
import json
from pathlib import Path
import sys
import numpy as np

import check_kc11 as audit
from check_kc11_score import panel, PILOTS, RIVALS
from kc11_slots import estimate


def report(seal,pin,receipt_sha,score_sha):
    root = audit.ROOT
    assert audit.c.sha(root/'score.json')==score_sha
    audit.verify(seal,pin,receipt_sha)
    plan,receipt,score = [audit.c.load(root/(k+'.json')) for k in ('plan','receipt','score')]
    data,subsets,_ = panel(audit.batches(root,plan,receipt))
    result = {}
    for label in ('bow',*(f'bow/{r}' for r in RIVALS)):
        def scores(orders):
            table = np.stack([data[:,subsets[f'{label}/order{i}'],1] for i in orders])
            return 50*table.reshape(3,len(PILOTS),124,-1).mean((0,3))
        first,last = scores(range(3)),scores(range(3,6))
        cases = result[label] = dict(games_per_half=len(subsets[label])//2)
        mixed = PILOTS.index('mixed')
        for name in ('ordinary','blend','mixed'):
            idx = PILOTS.index(name)
            a,b = first[mixed]-first[idx],last[mixed]-last[idx]
            np.testing.assert_allclose(estimate((a+b)/2),score['groups'][label]['mixed']['minus_pp'][name],
                                       atol=1e-10,rtol=0)
            cases[name] = dict(own_order_change=estimate(first[idx]-last[idx]),
                mixed_minus_bow_earlier=estimate(a),mixed_minus_drill_earlier=estimate(b),
                interaction=estimate(a-b))
    assert audit.c.sha(root/'receipt.json')==receipt_sha and audit.c.sha(root/'score.json')==score_sha
    return dict(pin=pin,receipt=receipt_sha,score=score_sha,source=audit.c.sha(Path(__file__)),groups=result)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))

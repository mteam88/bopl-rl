"""Preflight only. Measure KB18 trigger support on closed KB16 original play."""
from collections import Counter, defaultdict
import json
import os

import numpy as np

import check_kb18 as audit
import kb18 as study


def historical():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    root, c = audit.parent.ROOT, audit.c
    assert c.sha(root/'complete.json') == study.SEAL
    receipt = c.load(root/'complete.json')
    assert receipt['pin'] == study.PARENT and receipt['report'] == c.sha(root/'report.json') == study.REPORT
    audit.parent.validate_plan(c.load(root/'plan.json'), study.PARENT)
    counts = defaultdict(Counter)
    for name, _, rival, order, kw, _ in audit.parent.fixtures():
        kit = kw['a_kits'][0]
        beam = kit.index(28)
        stem = name+'_base'
        data = audit.full.read(root/(stem+'.npz'), receipt['batches'][stem])
        x = data['tape']
        idx, bits = study.roots(x, kit)
        assert (bits == 2 << beam).all()
        for i, t in enumerate(idx.tolist()):
            a = x[:(int(data['ticks'][i])+3)//4, i]
            assert t == audit.trigger(a, kit)
            row = dict(assigned=1, natural=int(audit.parent.trigger(a, kit) >= 0), eligible=int(t >= 0))
            if t >= 0:
                entries = (a[:, 6:9] == kit).all(1) & (a[:, 12+beam] > 0)
                row.update(prior=int((a[:t, 1] & (2 << beam)).any()), immediate=int(entries[t]),
                           through3=int(entries[t:t+4].any()), through15=int(entries[t:t+16].any()),
                           by600=int(entries[t:150].any()))
            for key in ('all', rival, f'order{order}'):
                counts[key].update(row)
    assert counts['all']['assigned'] == 2976 and counts['all']['natural'] == 927
    assert c.sha(root/'complete.json') == study.SEAL and c.sha(root/'report.json') == study.REPORT
    return dict(kb16=study.SEAL, groups=counts)


if __name__ == '__main__':
    print(json.dumps(historical(), indent=2, sort_keys=True))

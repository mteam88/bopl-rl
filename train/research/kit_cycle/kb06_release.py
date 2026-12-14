"""Exploratory timing audit on the verified KB06 pairs. No new decisions."""
from collections import Counter
import json
import sys

import check_kb06 as audit


def count(stream):
    counts = {name: Counter() for name in ('all', *audit.old.RIVALS)}
    for game in stream:
        t = game['root']
        b = game['kit'].index(4)
        a, y = [game[key]['tape'] for key in ('base','add')]
        v = Counter(starts=1)
        if t >= 0:
            v['edits'] += 1
            for key, rows in [('base', a), ('add', y)]:
                v[key+'_arrows_24'] += int(rows[t:t+6, 15].sum())
                v[key+'_hits_24'] += int(rows[t:t+6, 16].sum())
            bit = 2 << b
            if t+1 < min(len(y), len(a)):
                v['paired_next'] += 1
                mask = sum(1 << i for i in range(16) if not i & bit)
                v['release_mask_vs_free'] += int(y[t+1,22] == mask and a[t+1,22] == 65535)
            if y[t,12+b]:
                v['casts'] += 1
                if t+1 < len(y):
                    v['cast_next'] += 1
                    assert y[t,1] & bit and not y[t+1,1] & bit
                    v['nonzero_release'] += int(y[t+1,0] != 0)
                    v['aim_changed'] += int(y[t+1,0] != y[t,0])
                if t+2 < len(y):
                    v['arrows_at_plus_two'] += int(y[t+2,15])
                    v['different_aim_when_fired'] += int(y[t+2,15] and y[t+2,0] != y[t+1,0])
        for key in ('all', game['rival']):
            counts[key].update(v)
    return counts


def report(pin,seal):
    result = audit.verify(pin,seal)
    path = audit.ROOT/'complete.json'
    counts = count(audit.records(audit.c.load(path)['batches']))
    assert audit.c.sha(path) == seal
    for key in ('edits','starts'):
        assert counts['all'][key] == result['all'][key]
    assert counts['all']['casts'] == result['all']['add']['bow_at_edit']
    return dict(pin=pin,seal=seal,groups=counts)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))

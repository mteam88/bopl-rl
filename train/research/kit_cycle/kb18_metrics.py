"""KB18. Terminal effects and Beam entries after the first ready decision."""
from unittest.mock import patch

import numpy as np

import kb15_metrics as parent
from kb15_metrics import ARMS, COUNTS, ORDERS, WIDTH, need

PAIRED = ('beam', 'beam4', 'beam16', 'beam600')


def events(base, early, t, roll):
    a, b = base['tape'], early['tape']
    need(type(t) is int and (t == -1 or 32 <= t <= 149) and t < min(len(a), len(b)), 'root')
    if t == -1:
        need(base['ticks'] == early['ticks'] and base['outcome'] == early['outcome']
             and np.array_equal(a, b), 'non-edit drift')
        return (0,)*WIDTH
    need(np.array_equal(a[:t], b[:t]), 'prefix')
    kit = tuple(a[t, 6:9])
    need(kit in ORDERS and kit[roll] == 16, 'kit')
    beam = kit.index(28)
    expected = a[t, :12].copy()
    need(expected[1] in (0, 1), 'prior request')
    expected[1] |= 2 << beam
    need(np.array_equal(expected, b[t, :12]) and np.array_equal(a[t, 22:], b[t, 22:]), 'edit')

    def flags(x):
        observed = x[t:max(t+16, 150)]
        entries = (observed[:, 6:9] == kit).all(1) & (observed[:, 12+beam] > 0)
        return entries[0], entries[:4].any(), entries[:16].any(), entries[:150-t].any()

    return (1, t+1 < min(len(a), len(b)), a[t, 1] & 1, np.array_equal(a[t, 12:15], b[t, 12:15]),
            *flags(a), *flags(b))


def score(stream):
    need(WIDTH == len(COUNTS)+2*len(PAIRED), 'trace width')
    with patch.multiple(parent, PAIRED=PAIRED, events=events):
        return parent.score(stream)

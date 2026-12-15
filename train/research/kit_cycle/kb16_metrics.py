"""KB16. Terminal effects, observed activations and requests following omission."""
from unittest.mock import patch

import numpy as np

import kb15_metrics as parent
from kb15_metrics import ARMS, COUNTS, END, ORDERS, WIDTH, contrast, need

PAIRED = ('roll', 'other', 'next_roll', 'roll4')
BASE_SUMMARY = parent.summarize


def events(base, early, t, slot):
    a, b = base['tape'], early['tape']
    need(type(t) is int and (t == -1 or 31 <= t <= 59) and t < min(len(a), len(b)), 'root')
    if t == -1:
        need(base['ticks'] == early['ticks'] and base['outcome'] == early['outcome']
             and np.array_equal(a, b), 'non-edit drift')
        return (0,)*WIDTH
    need(np.array_equal(a[:t], b[:t]), 'prefix')
    bit = 2 << slot
    expected = a[t, :12].copy()
    need(expected[1] & bit and expected[1] & (14 ^ bit), 'missing combination')
    expected[1] ^= bit
    need(np.array_equal(expected, b[t, :12]) and np.array_equal(a[t, 22:], b[t, 22:]), 'edit')

    def flags(x):
        activation = x[t, 12:15]
        return (activation[slot] > 0, activation.sum() > activation[slot],
                t+1 < len(x) and bool(x[t+1, 1] & bit), x[t:t+4, 12+slot].any())

    return (1, t+1 < min(len(a), len(b)), a[t, 1] & 1, np.array_equal(a[t, 12:15], b[t, 12:15]),
            *flags(a), *flags(b))


def summarize(games, trace):
    result = BASE_SUMMARY(games, trace)
    change = games[..., 1, :] - games[..., 0, :]
    score = change[..., END.index('wins')] - change[..., END.index('losses')]
    jump = trace[..., COUNTS.index('jump_start')]
    edits = trace[..., COUNTS.index('edits')]
    result.update(jump_on_pp=contrast(score*jump), jump_off_pp=contrast(score*(edits-jump)))
    return result


def score(stream):
    need(WIDTH == len(COUNTS)+2*len(PAIRED), 'trace width')
    with patch.multiple(parent, PAIRED=PAIRED, events=events, summarize=summarize):
        return parent.score(stream)

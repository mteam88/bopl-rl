"""Inspect next-decision inputs by replaying verified KB09 tapes. No new policy calls."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kb09 as q
from kb09 import k, h, need


class Capture:
    """Copy just the first live observations after each selected decision."""
    def __init__(self, lib, roots):
        self.lib = lib
        self.roots = roots
        self.rows = {}

    def __getattr__(self, name):
        return getattr(self.lib, name)

    def opening_tap(self, pool, t, after, tape):
        ok = self.lib.opening_tap(pool, t, after, tape)
        if ok and not after and t:
            for lane in np.flatnonzero((self.roots == t-1) & (tape[:, 22] >= 0)):
                def view(fn, width):
                    x = np.ctypeslib.as_array(fn(pool), shape=(248, width))
                    return x[lane].copy()
                self.rows[lane] = (view(self.gpu_eval_obs_a, 4836), view(self.gpu_eval_obs_b, 4836),
                                   view(self.gpu_eval_mask_a, 277), view(self.gpu_eval_mask_b, 277))
        return ok


def collect(lib, kw, rival, roots, game):
    tap = Capture(lib, roots)
    replay = k.play(tap, kw, rival, replay=game['tape'])
    need(all(np.array_equal(game[key], value) for key, value in replay.items()), 'replay')
    expected = np.flatnonzero((roots >= 0) & (game['ticks'] > 4*(roots+1)))
    need(set(tap.rows) == set(expected), 'coverage')
    return tap.rows


def run(lib, hashes):
    counts = Counter()
    changed = {name:Counter() for name in ('pilot', 'rival', 'pilot_mask', 'rival_mask')}
    for name, rival, _, kw, kit, base, roots, bits, alt, _ in q.sources():
        original = collect(lib, kw, rival, roots, base)
        for arm in bits:
            stem = name+'_'+arm
            game = q.branch.read(q.OUT/(stem+'.npz'), hashes[stem])
            q.compare(base, game, roots, bits[arm])
            edited = collect(lib, kw, rival, roots, game)
            for lane in np.flatnonzero(roots >= 0):
                earlier = 'dash' if kit.index(2) < kit.index(alt[lane]) else 'other'
                if arm != earlier:
                    continue
                t = roots[lane]
                counts['triggers'] += 1
                need(np.array_equal(base['tape'][t,lane,12:], game['tape'][t,lane,12:]), 'root telemetry')
                if lane not in original or lane not in edited:
                    counts['one_continues' if lane in original or lane in edited else 'neither_continues'] += 1
                    continue
                counts['both_continue'] += 1
                for key, a, b in zip(changed, original[lane], edited[lane], strict=True):
                    need(np.isfinite(a).all() and np.isfinite(b).all(), 'nonfinite')
                    changed[key].update(np.flatnonzero(a != b).tolist())
                for packet, obs in [(base, original[lane][0]), (game, edited[lane][0])]:
                    need(obs[169:173] @ [1,2,4,8] == packet['tape'][t,lane,1], 'button history')
                a, b = (x['tape'][t+1,lane,:6] for x in (base, game))
                counts['pilot_changed'] += int((a[:3] != b[:3]).any())
                counts['rival_changed'] += int((a[3:] != b[3:]).any())
                for j, key in enumerate(('aim', 'buttons', 'hold')):
                    counts[key+'_changed'] += int(a[j] != b[j])
                dropped = base['tape'][t,lane,1] & ~game['tape'][t,lane,1]
                counts['repeated_original'] += int(bool(a[1] & dropped))
                counts['repeated_edited'] += int(bool(b[1] & dropped))
    return dict(counts=counts, changed_columns=changed)


def report(pin, seal):
    k.guard()
    need(q.digest(q.plan()) == pin and h.sha(q.OUT/'complete.json') == seal, 'pin or seal')
    rec = h.read(q.OUT/'complete.json')
    need(rec['pin'] == pin and rec['report'] == h.sha(q.OUT/'report.json'), 'receipt')
    with TemporaryDirectory() as temp:
        result = run(k.library(Path(temp)), rec['batches'])
    need(h.sha(q.OUT/'complete.json') == seal and q.digest(q.plan()) == pin, 'drift')
    return dict(pin=pin, seal=seal, **result)


if __name__ == '__main__':
    print(json.dumps(report(*sys.argv[1:]), indent=2, sort_keys=True, allow_nan=False))

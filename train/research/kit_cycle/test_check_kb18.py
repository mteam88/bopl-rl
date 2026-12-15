"""Independent KB18 tests with synthetic tapes only."""
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb18 as v


def sample(kit, r=31, t=60, jump=0):
    tape = np.zeros((151, 24), np.int32)
    tape[:, 6:9] = kit
    tape[:, 22:] = 65535
    tape[r, 1] = 15
    tape[r, 9+kit.index(16)] = 1
    tape[r, 12+kit.index(16)] = 2
    tape[t:, 9+kit.index(28)] = 1
    tape[t, 1] = jump
    return dict(tape=tape, ticks=604, outcome='draw')


class Check(unittest.TestCase):
    def test_assignment(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(), v.SCHEDULE)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(v.parent.BASE, 648000000)
        orders = list(permutations((16, 28, 14)))
        worlds = set()
        for name, pilot, rival, order, kw, _ in tasks:
            self.assertEqual((name, pilot), (f'{rival}_counter_{order}_mixed', 'mixed'))
            self.assertEqual(kw['a_kits'], [list(orders[order])]*124)
            self.assertEqual(kw['b_kits'], [[3, 2, 10]]*124)
            self.assertEqual(kw['seed_base'], {'dc': 650000000, 'r2': 650001000}[rival])
            worlds.update(kw['seed_base']+j for j in range(124))
        self.assertEqual(len(worlds), 248)

    def test_boundaries_and_buttons(self):
        for kit in permutations((16, 28, 14)):
            for r in (30, 31, 59, 60):
                for t in (r+1, 149, 150):
                    for code in range(16):
                        base = sample(kit, r, t, code)
                        early = deepcopy(base)
                        edit = 31 <= r <= 59 and t <= 149 and code < 2
                        if edit:
                            early['tape'][t, 1] |= 2 << kit.index(28)
                        self.assertEqual(v.validate_pair(base, early, kit), t if edit else -1)

    def test_no_second_chance(self):
        kit = (28, 16, 14)
        for t, col, value in [(30, 1, 15), (31, 1, 4), (31, 13, 0), (31, 14, 1),
                              (31, 6, -1), (40, 7, 14), (59, 12, 1), (59, 14, 1),
                              (60, 6, -1), (60, 2, 1), (60, 22, 65534),
                              (60, 10, 1), (60, 11, 1)]:
            base = sample(kit)
            base['tape'][t, col] = value
            self.assertEqual(v.validate_pair(base, base, kit), -1)
        # A request while unready is allowed, as is a second Roll entry.
        a = sample(kit)['tape']
        a[50, 1] = 15
        a[50, 13] = 1
        self.assertEqual(v.trigger(a, kit), 60)
        for stop in (0, 31, 32, 60):
            self.assertEqual(v.trigger(a[:stop], kit), -1)

    def test_prefix_and_telemetry(self):
        kit = (14, 28, 16)
        base = sample(kit, 59, 86, 1)
        base['tape'][86, 12:22] = 1
        early = deepcopy(base)
        early['tape'][86, 1] = 5
        early['tape'][86, 12:22] = 0
        early['tape'][87, :6] = 1
        early['outcome'] = 'b'
        self.assertEqual(v.validate_pair(base, early, kit), 86)
        for t, col in [(85, 17), *((86, i) for i in (*range(12), 22, 23))]:
            bad = deepcopy(early)
            bad['tape'][t, col] ^= 1
            with self.assertRaises(AssertionError):
                v.validate_pair(base, bad, kit)
        with self.assertRaises(AssertionError):
            v.validate_pair(base, base, kit)
        no_edit = sample(kit, 31, 150)
        for delta in (dict(ticks=603), dict(outcome='b'), dict(tape=base['tape'])):
            with self.assertRaises(AssertionError):
                v.validate_pair(no_edit, dict(no_edit, **delta), kit)

    def test_archive(self):
        fx = next(v.fixtures())
        tape = np.full((2700, 248, 24), -1, np.int32)
        tape[:33] = 0
        tape[:33, :, 6:9] = fx[4]['a_kits'][0]
        tape[:33, :, 22:] = 65535
        tape[31, 1, 9] = 1
        tape[31, 1, 12] = 1
        tape[31, 1, 1] = 7
        tape[32, 1, 10] = 1
        with TemporaryDirectory() as tmp, patch.object(v, 'ROOT', Path(tmp)), \
                patch.object(v, 'fixtures', lambda: iter([fx])):
            hashes = {}
            for arm in v.ARMS:
                tape[32, 1, 1] = 1 if arm == 'base' else 5
                stem = fx[0]+'_'+arm
                path = v.ROOT/(stem+'.npz')
                np.savez_compressed(path, tape=tape, ticks=np.full(248, 129, np.int32),
                                    result=np.arange(248, dtype=np.int32)%3)
                hashes[stem] = v.c.sha(path)
            rows = list(v.records(hashes))
            self.assertEqual([x['root'] for x in rows], [-1, 32]+[-1]*246)
            self.assertEqual([x['base']['outcome'] for x in rows[:3]], ['b', 'a', 'draw'])
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes, extra='bad')))
            hashes[stem] = 'bad'
            with self.assertRaises(AssertionError):
                list(v.records(hashes))
        self.assertEqual(v.full.ROOT, v.c.ROOT/'kb10')


if __name__ == '__main__':
    unittest.main()

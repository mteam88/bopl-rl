"""Independent KB15 tests with synthetic tapes only."""
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb15 as v


def sample(kit, t, code=15):
    tape = np.zeros((62, 24), np.int32)
    tape[:, 1] = 1
    tape[:, 6:9] = kit
    tape[:, 9+kit.index(16)] = 1
    tape[:, 22:] = 65535
    tape[t, 1] = code
    return dict(tape=tape, ticks=248, outcome='draw')


class Check(unittest.TestCase):
    def test_assignment(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(), v.SCHEDULE)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(v.parent.BASE, 644000000)
        orders = list(permutations((16, 28, 14)))
        worlds = set()
        for name, pilot, rival, order, kw, _ in tasks:
            self.assertEqual((name, pilot), (f'{rival}_counter_{order}_mixed', 'mixed'))
            self.assertEqual(kw['a_kits'], [list(orders[order])]*124)
            self.assertEqual(kw['b_kits'], [[3, 2, 10]]*124)
            self.assertEqual(kw['seed_base'], {'dc': 645000000, 'r2': 645001000}[rival])
            worlds.update(kw['seed_base']+j for j in range(124))
        self.assertEqual(len(worlds), 248)

    def test_first_press(self):
        for kit in permutations((16, 28, 14)):
            roll = 2 << kit.index(16)
            for t in (0, 30, 31, 45, 59, 60):
                for code in range(16):
                    base = sample(kit, t, code)
                    early = deepcopy(base)
                    edit = 31 <= t <= 59 and code & roll and (code >> 1).bit_count() >= 2
                    if edit:
                        early['tape'][t, 1] = (code & 1) | roll
                    self.assertEqual(v.validate_pair(base, early, kit), t if edit else -1)

    def test_no_second_chance(self):
        kit = (28, 16, 14)
        for t, col, value in [(0, 1, 15), (31, 1, 3), (44, 1, 5), (44, 12, 1), (0, 14, 1),
                              (45, 2, 1), (45, 6, -1), (45, 10, 0), (45, 9, 1), (45, 11, 1),
                              (45, 22, 65534)]:
            base = sample(kit, 45)
            base['tape'][t, col] = value
            base['tape'][59, 1] = 15
            self.assertEqual(v.validate_pair(base, base, kit), -1)
        short = dict(tape=sample(kit, 45)['tape'][:31], ticks=124, outcome='draw')
        self.assertEqual(v.validate_pair(short, short, kit), -1)
        for delta in (dict(ticks=123), dict(outcome='b'), dict(tape=sample(kit, 31)['tape'])):
            with self.assertRaises(AssertionError):
                v.validate_pair(short, dict(short, **delta), kit)

    def test_prefix_and_telemetry(self):
        kit = (14, 28, 16)
        base = sample(kit, 59, 13)
        base['tape'][58, 17] = 1
        base['tape'][59, 14] = 2
        early = deepcopy(base)
        early['tape'][59, 1] = 9
        early['tape'][59, 12:22] = 0
        early['tape'][60, :6] = 1
        early['outcome'] = 'b'
        self.assertEqual(v.validate_pair(base, early, kit), 59)
        for t, col in [(58, 17), *((59, i) for i in (*range(12), 22, 23))]:
            bad = deepcopy(early)
            bad['tape'][t, col] ^= 1
            with self.assertRaises(AssertionError):
                v.validate_pair(base, bad, kit)
        with self.assertRaises(AssertionError):
            v.validate_pair(base, base, kit)

    def test_archive(self):
        fx = next(v.fixtures())
        tape = np.full((2700, 248, 24), -1, np.int32)
        tape[:32] = 0
        tape[:32, :, 6:9] = fx[4]['a_kits'][0]
        tape[:32, :, 22:] = 65535
        tape[31, 1, 9] = 1
        with TemporaryDirectory() as tmp, patch.object(v, 'ROOT', Path(tmp)), \
                patch.object(v, 'fixtures', lambda: iter([fx])):
            hashes = {}
            for arm in v.ARMS:
                tape[31, 1, 1] = 7 if arm == 'base' else 3
                stem = fx[0]+'_'+arm
                path = v.ROOT/(stem+'.npz')
                np.savez_compressed(path, tape=tape, ticks=np.full(248, 125, np.int32),
                                    result=np.arange(248, dtype=np.int32)%3)
                hashes[stem] = v.c.sha(path)
            rows = list(v.records(hashes))
            self.assertEqual([x['root'] for x in rows], [-1, 31]+[-1]*246)
            self.assertEqual([x['base']['outcome'] for x in rows[:3]], ['b', 'a', 'draw'])
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes, extra='bad')))
            hashes[stem] = 'bad'
            with self.assertRaises(AssertionError):
                list(v.records(hashes))
        self.assertEqual(v.full.ROOT, v.c.ROOT/'kb10')


if __name__ == '__main__':
    unittest.main()

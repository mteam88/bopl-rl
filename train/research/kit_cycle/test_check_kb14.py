"""Independent KB14 checks using invented game data only."""
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb14 as v


def sample(kit):
    tape = np.zeros((33, 24), np.int32)
    tape[:, 6:9] = kit
    tape[:, 22:] = 65535
    tape[31:, 9+kit.index(16)] = 1
    return dict(tape=tape, ticks=132, outcome='draw')


class Check(unittest.TestCase):
    def test_assignment(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(), v.SCHEDULE)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(v.opening.BASE, 642000000)
        orders = list(permutations((16, 28, 14)))
        worlds = set()
        for name, pilot, rival, order, kw, _ in tasks:
            self.assertEqual((name, pilot), (f'{rival}_counter_{order}_mixed', 'mixed'))
            self.assertEqual(kw['a_kits'], [list(orders[order])]*124)
            self.assertEqual(kw['b_kits'], [[3, 2, 10]]*124)
            self.assertEqual(kw['seed_base'], {'dc': 644000000, 'r2': 644001000}[rival])
            worlds.update(kw['seed_base']+j for j in range(124))
        self.assertEqual(len(worlds), 248)

    def test_orders_and_requests(self):
        for kit in permutations((16, 28, 14)):
            for code in range(16):
                base = sample(kit)
                base['tape'][31, 1] = code
                early = deepcopy(base)
                if code <= 1:
                    early['tape'][31, 1] |= 2 << kit.index(16)
                self.assertEqual(v.validate_pair(base, early, kit), 31 if code <= 1 else -1)

    def test_rejections(self):
        kit = (28, 16, 14)
        for t, col, value in [(0, 1, 8), (30, 1, 3), (30, 12, 1), (0, 14, 1),
                              (31, 2, 1), (31, 6, -1), (31, 10, 0), (31, 22, 65534)]:
            base = sample(kit)
            base['tape'][t, col] = value
            self.assertEqual(v.validate_pair(base, base, kit), -1)
        short = dict(tape=sample(kit)['tape'][:31], ticks=124, outcome='draw')
        self.assertEqual(v.validate_pair(short, short, kit), -1)
        for delta in (dict(ticks=123), dict(outcome='b'), dict(tape=sample(kit)['tape'])):
            with self.assertRaises(AssertionError):
                v.validate_pair(short, dict(short, **delta), kit)

    def test_prefix_and_telemetry(self):
        kit = (14, 28, 16)
        base = sample(kit)
        a = base['tape']
        a[:31, 1] = 1
        a[:31, 8] = -1
        a[:31, 11] = 1
        a[30, 17] = 1
        a[31, 14] = 1
        a[32, 1] = 15
        early = deepcopy(base)
        early['tape'][31, 1] = 8
        early['tape'][31, 12:22] = 2
        early['tape'][32, :6] = 1
        early['outcome'] = 'b'
        self.assertEqual(v.validate_pair(base, early, kit), 31)
        for t, col in [(30, 17), *((31, i) for i in (*range(12), 22, 23))]:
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
                if arm == 'early':
                    tape[31, 1, 1] = 2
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

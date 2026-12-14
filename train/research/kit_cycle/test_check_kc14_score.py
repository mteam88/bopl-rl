"""KC14 synthetic worlds with unequal random starts and correlated map effects."""
from itertools import permutations
from math import sqrt
import unittest
from unittest.mock import patch

import check_kc14_score as check


def synthetic():
    brawl = [(9, 20, 2), (20, 6, 2), (9, 37, 2), (20, 11, 2)]
    for i, (family, blocks) in enumerate([('other', 16), ('bow', 4), ('brawl', 8), ('roll', 4)]):
        for block in range(blocks):
            rival = ('dc', 'k2')[block % 2]
            for order in reversed(range(1 if family == 'other' else 6)):
                starts = []
                for m in reversed(range(124)):
                    base = {'roll': (16, 28, 14), 'bow': (4, 37, 26), 'other': (8, 8, 7),
                            'brawl': brawl[(m + block // 2) % 4]}[family]
                    kit = list(tuple(permutations(base))[order])
                    enemy = [5, 7, 11]
                    if m % 4 == block:
                        enemy = {'roll': [3, 2, 10], 'bow': [4, 2, 30]}.get(family, enemy)
                    for side in (1, 0):
                        starts.append(dict(seed=(i+1)*100000+block*1000+m, pair=m, map=m, side=side, b=rival,
                                           a_kit=kit, kits=enemy + kit if side else kit + enemy))
                for actor in reversed(check.PILOTS):
                    rows = []
                    for start in starts:
                        m = start['map']
                        t, y = 10800, 'draw'
                        if family == 'roll':
                            counter = m % 4 == block
                            if actor == 'coverage' and not counter:
                                # Each rival wins where it has 24 random starts and loses
                                # where it has 12. The mean over unweighted maps is zero.
                                t, y = (600, 'a') if m % 2 != block % 2 else (6960, 'b')
                            if actor == 'prior':
                                if not counter and m % 2:
                                    t, y = 601, 'a'
                                if counter and not m % 2:
                                    t, y = 6959, 'b'
                        elif family in ('bow', 'other') and actor in ('mixed', 'coverage'):
                            t, y = 601, 'a'
                        rows.append(dict(start, ticks=t, outcome=y))
                    yield family, actor, rival, rows


class Independent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = check.reconstruct(synthetic())
        cls.groups = cls.result['groups']
        cls.rivals = cls.result['rival_random_pp']

    def decision(self):
        return check.decisions(self.groups, self.rivals)

    def test_groups(self):
        self.assertEqual(len(self.groups), 107)
        for cell in self.groups.values():
            self.assertEqual(set(cell), set(check.PILOTS))
            for actor, row in cell.items():
                self.assertEqual(row['games'], row['wins'] + row['losses'] + row['draws'])
                for field in ('minus_pp', 'late_minus_pp'):
                    if actor in ('mixed', 'coverage', 'prior'):
                        self.assertEqual(set(row[field]), set(check.PILOTS))
                        self.assertEqual(row[field][actor], [0., 0.])
                    else:
                        self.assertNotIn(field, row)
        self.assertEqual(self.groups['overall']['mixed']['score'], 5/6)
        self.assertEqual(self.groups['overall']['coverage']['games'], 15872)
        self.assertEqual(self.groups['brawl/all']['coverage']['games'], 11904)
        self.assertEqual(self.groups['bow/first']['mixed']['games'], 2976)
        row = self.groups['roll/random']['coverage']
        self.assertEqual((row['games'], row['early_wins'], row['late_losses']), (4464, 2976, 1488))
        self.assertEqual(row['late_minus_pp']['mixed'], [100/3, 0])
        self.assertEqual(self.groups['roll/counter']['coverage']['timeouts'], 1488)

    def test_ratio_and_paired_interactions(self):
        self.assertEqual(set(self.rivals), {'dc', 'k2'})
        for mean, width in self.rivals.values():
            self.assertEqual(mean, 50/3)
            # On each map the centered sum is either +800 or -800 percentage points.
            self.assertAlmostEqual(width, 1.96*800/(18*sqrt(123)))
        for label, mean in [('roll/random', 25), ('roll/counter', -25)]:
            value, width = self.groups[label]['prior']['minus_pp']['oldblend']
            self.assertEqual(value, mean)
            self.assertAlmostEqual(width, 1.96*25/sqrt(123))
        # Both prior terms vary but all within-map differences are exactly 50.
        self.assertEqual(self.result['interactions'], dict(coverage=[50/3, 0], prior=[50, 0]))
        self.assertEqual(self.groups['roll/random']['coverage']['minus_pp']['mixed'], [50/3, 0])

    def test_allocation(self):
        self.assertIs(self.result['allocation'], True)
        self.assertEqual(self.result['nominee'], 'coverage')
        self.assertEqual(self.result['passed'], dict(mixed=True, coverage=True))
        for rival in self.rivals:
            with patch.dict(self.rivals, {rival: [0., 0.]}):
                self.assertFalse(self.decision()['allocation'])
                self.assertEqual(self.decision()['nominee'], 'mixed')
        for label, threshold, inclusive in [('roll/random', 2, True), ('overall', 0, False),
                                            ('roll/counter', -2, True), ('bow', -2, True)]:
            for shift, expected in [(0, inclusive), (-1e-10, False), (1e-10, True)]:
                with self.subTest(label=label, shift=shift), patch.dict(
                        self.groups[label]['coverage']['minus_pp'], {'mixed': [threshold + shift, 0.]}):
                    self.assertEqual(self.decision()['allocation'], expected)
        with patch.dict(self.groups['roll/random']['coverage']['minus_pp'], {'mixed': [3., 3.]}):
            self.assertFalse(self.decision()['allocation'])
            with patch.dict(self.groups['overall']['mixed']['minus_pp'], {'blend': [0., 0.]}):
                self.assertEqual(self.decision()['nominee'], 'coverage')
                with patch.dict(self.groups['overall']['coverage']['minus_pp'], {'coverblend': [0., 0.]}):
                    self.assertIsNone(self.decision()['nominee'])

    def test_direct(self):
        for actor, midpoint in [('mixed', 'blend'), ('coverage', 'coverblend')]:
            cases = []
            for ref in ('ordinary', 'kc05', midpoint):
                cases.extend([('overall', ref, 3, True), ('overall/dc', ref, 0, False), ('overall/k2', ref, 0, False)])
                with patch.dict(self.groups['overall'][actor]['minus_pp'], {ref: [4., 4.]}):
                    self.assertFalse(self.decision()['passed'][actor])
            cases.extend(('overall', ref, 0, False) for ref in ('student', 'prior', 'pair'))
            cases.extend((f, 'founder', 0, True) for f in ('roll', 'bow'))
            cases.extend((f, ref, -2, True) for f in ('other', 'brawl', 'brawl/all') for ref in ('ordinary', 'founder'))
            for label, ref, threshold, inclusive in cases:
                for shift, expected in [(0, inclusive), (-1e-10, False), (1e-10, True)]:
                    with self.subTest(actor=actor, label=label, ref=ref, shift=shift), patch.dict(
                            self.groups[label][actor]['minus_pp'], {ref: [threshold + shift, 0.]}):
                        self.assertEqual(self.decision()['passed'][actor], expected)

    def test_reject_duplicate_and_restore(self):
        before = check.prior.PILOTS
        batch = next(synthetic())
        with self.assertRaises(AssertionError):
            check.reconstruct([batch, batch])
        self.assertIs(check.prior.PILOTS, before)


if __name__ == '__main__':
    unittest.main()

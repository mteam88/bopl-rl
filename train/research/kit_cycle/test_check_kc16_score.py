"""Invented games for KC16. Check correlated outcomes and all qualification boundaries."""
from itertools import permutations
from math import sqrt
import unittest
from unittest.mock import patch

import check_kc16_score as check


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
                        odd = start['map'] % 2
                        t, y = 10800, 'draw'
                        if family == 'roll':
                            if actor == 'mixed':
                                t, y = 600, 'a'
                            if actor == 'standard' and odd:
                                t, y = 6960, 'a'
                        if family == 'bow' and not odd and actor in ('mixed', 'standard'):
                            t, y = 6959, 'a'
                        if family == 'brawl' and order and actor == 'mixed':
                            t, y = 601, ('a' if start['side'] else 'b')
                        rows.append(dict(start, ticks=t, outcome=y))
                    yield family, actor, rival, rows


class Independent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = check.reconstruct(synthetic())
        cls.groups = cls.result['groups']

    def test_panel(self):
        self.assertEqual(set(self.result), {'groups', 'primary', 'passed', 'nominee'})
        self.assertEqual(len(self.groups), 107)
        for cell in self.groups.values():
            self.assertEqual(set(cell), set(check.PILOTS))
            for actor, row in cell.items():
                self.assertEqual(row['games'], row['wins'] + row['losses'] + row['draws'])
                for field in ('minus_pp', 'late_minus_pp'):
                    if actor in ('mixed', 'standard'):
                        self.assertEqual(set(row[field]), set(check.PILOTS))
                        self.assertEqual(row[field][actor], [0., 0.])
                    else:
                        self.assertNotIn(field, row)
        self.assertEqual(self.groups['brawl'], self.groups['brawl/order0'])
        self.assertEqual(self.groups['brawl']['mixed']['timeouts'], 1984)
        self.assertEqual(self.groups['brawl/all']['mixed']['losses'], 4960)
        self.assertEqual(self.groups['brawl/all']['mixed']['early_losses'], 0)
        self.assertEqual(self.groups['roll/random']['mixed']['early_wins'], 4464)
        self.assertEqual(self.groups['roll/counter']['standard']['late_wins'], 744)
        self.assertEqual(self.groups['bow/last']['mixed']['late_wins'], 0)
        self.assertEqual(self.groups['bow/first']['standard']['wins'], 1488)

    def test_paired(self):
        mixed, standard = (self.groups['overall'][name] for name in ('mixed', 'standard'))
        self.assertEqual((mixed['games'], mixed['wins'], mixed['score']), (15872, 8928, .75))
        self.assertEqual(standard['score'], 2/3)
        self.assertEqual(standard['minus_pp']['stdblend'], [50/3, 0])
        self.assertEqual(mixed['late_minus_pp']['standard'], [50/3, 0])
        for group in ('overall', 'overall/dc', 'overall/k2'):
            mean, width = self.groups[group]['mixed']['minus_pp']['standard']
            self.assertEqual(mean, 25/3)
            self.assertAlmostEqual(width, 1.96*(25/3)/sqrt(123))
            self.assertEqual(self.groups[group]['standard']['minus_pp']['mixed'], [-mean, width])

    def test_rules(self):
        self.assertEqual(check.decisions(self.groups),
                         dict(primary=True, passed=dict(mixed=True), nominee='mixed'))
        cases = []
        for ref, threshold in [('standard', 1), ('ordinary', 3), ('kc05', 3), ('blend', 3)]:
            cases.extend([('overall', ref, threshold, True), ('overall/dc', ref, 0, False),
                          ('overall/k2', ref, 0, False)])
            with patch.dict(self.groups['overall']['mixed']['minus_pp'], {ref:[4., 4.]}):
                decision = check.decisions(self.groups)
                self.assertEqual(decision['primary'], ref != 'standard')
                self.assertEqual(decision['passed'], dict(mixed=False))
                self.assertIsNone(decision['nominee'])
        cases.extend(('overall', ref, 0, False) for ref in ('student', 'prior', 'previous', 'pair'))
        cases.extend((family, 'founder', 0, True) for family in ('roll', 'bow'))
        cases.extend((family, ref, -2, True) for family in ('other', 'brawl', 'brawl/all')
                     for ref in ('founder', 'ordinary'))
        for label, ref, threshold, inclusive in cases:
            for shift, expected in [(0, inclusive), (-1e-10, False), (1e-10, True)]:
                with self.subTest(label=label, ref=ref, shift=shift), patch.dict(
                        self.groups[label]['mixed']['minus_pp'], {ref:[threshold+shift, 0.]}):
                    decision = check.decisions(self.groups)
                    self.assertEqual(decision['primary'], expected or ref != 'standard')
                    self.assertEqual(decision['passed'], dict(mixed=expected))
                    self.assertEqual(decision['nominee'], 'mixed' if expected else None)

    def test_pairing_and_restore(self):
        before = check.prior.PILOTS
        batch = next(synthetic())
        with self.assertRaises(AssertionError):
            check.reconstruct([batch, batch])
        with self.assertRaises(AssertionError):
            check.reconstruct([(batch[0], batch[1], 'r2', batch[3])])
        self.assertIs(check.prior.PILOTS, before)


if __name__ == '__main__':
    unittest.main()

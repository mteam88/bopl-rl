"""Invented KC12 worlds only. Never open experiment files or launch a game."""
from itertools import chain, permutations
from math import sqrt
import unittest
from unittest.mock import patch

import check_kc11_score as old
import check_kc12_score as check


def synthetic():
    brawl = [(9, 20, 2), (20, 6, 2), (9, 37, 2), (20, 11, 2)]
    for i, (family, blocks) in enumerate([('bow', 4), ('other', 16), ('roll', 4), ('brawl', 8)]):
        for block in range(blocks):
            rival = ('k2', 'dc')[block % 2]
            for order in reversed(range(1 if family == 'other' else 6)):
                fixtures = []
                for m in reversed(range(124)):
                    seed = (i + 1) * 100000 + block * 1000 + m
                    base = {'roll': (16, 28, 14), 'bow': (4, 37, 26), 'other': (8, 8, 7),
                            'brawl': brawl[(m + block // 2) % 4]}[family]
                    kit = list(tuple(permutations(base))[order])
                    enemy = [5, 7, 11]
                    if m % 4 == block:
                        enemy = {'roll': [3, 2, 10], 'bow': [4, 2, 30]}.get(family, enemy)
                    for side in (1, 0):
                        fixtures.append(dict(seed=seed, pair=m, map=m, side=side, b=rival,
                                             a_kit=kit, kits=enemy + kit if side else kit + enemy))
                for actor in reversed(check.PILOTS):
                    rows = []
                    for start in fixtures:
                        even = start['map'] % 2 == 0
                        t, y = 10800, 'draw'
                        if family == 'bow':
                            first = start['a_kit'].index(4) < start['a_kit'].index(26)
                            if actor in ('mixed', 'targeted'):
                                if first == even:
                                    t, y = 600, 'a'
                                elif actor == 'targeted' and not first and (rival == 'dc' or start['side']):
                                    t, y = 6960, 'a'
                            elif actor == 'prior' and first == even:
                                t, y = 6959, ('a' if first else 'b')
                        elif family == 'roll' and actor in ('mixed', 'targeted'):
                            t, y = 601, 'a'
                        elif family == 'brawl' and actor == 'pair' and order != 0:
                            t, y = 600, ('a' if start['side'] else 'b')
                        rows.append(dict(start, ticks=t, outcome=y))
                    yield family, actor, rival, rows


class Score(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = check.reconstruct(synthetic())
        cls.groups = cls.result['groups']

    def test_estimates(self):
        self.assertEqual(set(self.result), {'groups', 'interactions', 'allocation', 'passed', 'nominee'})
        self.assertIs(self.result['allocation'], True)
        self.assertEqual(self.result['passed'], dict(mixed=True, targeted=True))
        self.assertEqual(self.result['nominee'], 'targeted')
        self.assertEqual(len(self.groups), 107)
        for cell in self.groups.values():
            self.assertEqual(set(cell), set(check.PILOTS))
            for actor, row in cell.items():
                self.assertEqual(row['games'], row['wins'] + row['losses'] + row['draws'])
                for key in ('minus_pp', 'late_minus_pp'):
                    if actor in ('mixed', 'targeted', 'prior'):
                        self.assertEqual(set(row[key]), set(check.PILOTS))
                        self.assertEqual(row[key][actor], [0., 0.])
                    else:
                        self.assertNotIn(key, row)
        mixed = self.groups['overall']['mixed']
        self.assertEqual(mixed['games'], 15872)
        self.assertEqual(mixed['wins'], 8928)
        self.assertEqual(mixed['timeouts'], 6944)
        self.assertEqual(mixed['score'], .75)
        self.assertEqual(mixed['minus_pp']['ordinary'], [25., 0.])
        self.assertEqual(self.groups['overall']['targeted']['minus_pp']['mixed'][0], 3.125)
        self.assertEqual(self.groups['roll']['mixed']['early_wins'], 0)
        self.assertEqual(self.groups['bow']['mixed']['early_wins'], 2976)
        self.assertEqual(self.groups['bow']['prior']['late_losses'], 0)
        self.assertEqual(self.groups['bow/last']['targeted']['late_wins'], 1116)
        self.assertEqual(self.groups['bow/last']['targeted']['late_minus_pp']['mixed'], [0., 0.])
        self.assertEqual(self.groups['bow/dc/order1']['prior']['games'], 496)
        self.assertEqual(self.groups['bow/counter']['mixed']['games'], 1488)
        self.assertEqual(self.groups['bow/random']['mixed']['games'], 4464)
        self.assertEqual(self.groups['brawl'], self.groups['brawl/order0'])
        self.assertEqual(self.groups['brawl']['pair']['draws'], 1984)
        self.assertEqual(self.groups['brawl/all']['pair']['early_wins'], 4960)
        self.assertEqual(self.groups['brawl/all']['pair']['early_losses'], 4960)
        self.assertEqual(self.groups['brawl/kit2/order4']['pair']['early_wins'], 248)

    def test_paired_interactions(self):
        self.assertEqual(set(self.result['interactions']), {'bow', 'bow/dc', 'bow/k2'})
        for label, mean in [('bow', 18.75), ('bow/dc', 25.), ('bow/k2', 12.5)]:
            first, last = self.groups[label + '/first'], self.groups[label + '/last']
            self.assertEqual(first['mixed']['games'], 2976 if label == 'bow' else 1488)
            self.assertEqual(first['targeted']['minus_pp']['mixed'], [0., 0.])
            effect = self.result['interactions'][label]
            self.assertEqual(last['targeted']['minus_pp']['mixed'], effect['targeted'])
            self.assertEqual(effect['targeted'][0], mean)
            self.assertAlmostEqual(effect['targeted'][1], 1.96 * mean / sqrt(123))
            # Both prior margins vary between maps. Their paired difference never varies.
            for cell, delta in [(first, 25.), (last, -25.)]:
                value, width = cell['prior']['minus_pp']['oldblend']
                self.assertEqual(value, delta)
                self.assertAlmostEqual(width, 1.96 * 25 / sqrt(123))
            self.assertEqual(effect['prior'], [50., 0.])

    def test_direct_gates(self):
        for actor, midpoint, alternate in [('mixed', 'blend', 'targeted'), ('targeted', 'targetblend', 'mixed')]:
            cases = []
            for ref in ('ordinary', 'kc05', midpoint):
                cases.extend([('overall', ref, 3, True), ('overall/dc', ref, 0, False),
                              ('overall/k2', ref, 0, False)])
                with patch.dict(self.groups['overall'][actor]['minus_pp'], {ref: [4., 4.]}):
                    self.assertFalse(check.decisions(self.groups)['passed'][actor])
            cases.extend(('overall', ref, 0, False) for ref in ('student', 'prior', 'pair'))
            cases.extend((f, 'founder', 0, True) for f in ('roll', 'bow'))
            cases.extend((f, ref, -2, True) for f in ('other', 'brawl', 'brawl/all')
                         for ref in ('ordinary', 'founder'))
            for label, ref, threshold, inclusive in cases:
                for shift, expected in [(0, inclusive), (-1e-10, False), (1e-10, True)]:
                    with self.subTest(actor=actor, label=label, ref=ref, shift=shift), patch.dict(
                            self.groups[label][actor]['minus_pp'], {ref: [threshold + shift, 0.]}):
                        decision = check.decisions(self.groups)
                        self.assertTrue(decision['allocation'])
                        self.assertEqual(decision['passed'], {actor: expected, alternate: True})
                        self.assertEqual(decision['nominee'], 'targeted' if expected else alternate)

    def test_allocation_and_nomination(self):
        for label, threshold, inclusive in [('bow/last', 2, True), ('bow/dc/last', 0, False),
                                            ('bow/k2/last', 0, False), ('overall', 0, False),
                                            ('roll', -2, True), ('bow/first', -2, True)]:
            for shift, expected in [(0, inclusive), (-1e-10, False), (1e-10, True)]:
                with self.subTest(label=label, shift=shift), patch.dict(
                        self.groups[label]['targeted']['minus_pp'], {'mixed': [threshold + shift, 0.]}):
                    decision = check.decisions(self.groups)
                    self.assertEqual(decision['passed'], dict(mixed=True, targeted=True))
                    self.assertEqual(decision['allocation'], expected)
                    self.assertEqual(decision['nominee'], 'targeted' if expected else 'mixed')
        with patch.dict(self.groups['bow/last']['targeted']['minus_pp'], {'mixed': [3., 3.]}):
            self.assertFalse(check.decisions(self.groups)['allocation'])
            with patch.dict(self.groups['overall']['mixed']['minus_pp'], {'blend': [0., 0.]}):
                self.assertEqual(check.decisions(self.groups)['nominee'], 'targeted')
                with patch.dict(self.groups['overall']['targeted']['minus_pp'], {'targetblend': [0., 0.]}):
                    self.assertIsNone(check.decisions(self.groups)['nominee'])

    def test_invalid_evidence_and_restoration(self):
        self.assertEqual(old.RIVALS, ('dc', 'r2'))
        self.assertNotIn('targeted', old.PILOTS)
        batch = next(synthetic())
        with self.assertRaises(AssertionError):
            check.reconstruct([batch, batch])
        with self.assertRaises(AssertionError):
            check.reconstruct([(batch[0], batch[1], 'r2', batch[3])])
        for change in [dict(ticks=0), dict(side=False), dict(a_kit=[1, 2, 3]), dict(map=5)]:
            stream = synthetic()
            first = next(stream)
            with patch.dict(first[3][0], change), self.assertRaises(AssertionError):
                check.reconstruct(chain([first], stream))
        stream = synthetic()
        next(stream)
        with self.assertRaises(AssertionError):
            check.reconstruct(stream)
        self.assertEqual(old.RIVALS, ('dc', 'r2'))
        self.assertNotIn('targeted', old.PILOTS)


if __name__ == '__main__':
    unittest.main()

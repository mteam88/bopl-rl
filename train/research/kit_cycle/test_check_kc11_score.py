"""Invented full-size KC11 panels. No native code, training files or real results."""
from itertools import chain, permutations
from math import sqrt
import unittest
from unittest.mock import patch

import check_kc11_score as check


def synthetic():
    # Complementary maps give noisy individual effects but exactly constant primary.
    # Begin with non-original permutations and finish each crossing with founder.
    for i, (family, blocks) in enumerate([('roll', 4), ('bow', 4), ('other', 16), ('brawl', 8)]):
        for b in range(blocks):
            rival = ('dc', 'r2')[b % 2]
            for order in reversed(range(1 if family == 'other' else 6)):
                fixtures = []
                for m in range(124):
                    seed = (i + 1) * 100000 + b * 1000 + m
                    base = {'roll': (16, 28, 14), 'bow': (4, 37, 26), 'other': (8, 8, 7),
                            'brawl': check.BRAWL[(m + b // 2) % 4]}[family]
                    kit = list(tuple(permutations(base))[order])
                    enemy = [5, 7, 11]
                    if m % 4 == b:
                        enemy = {'roll': [3, 2, 10], 'bow': [4, 2, 30]}.get(family, enemy)
                    for side in (1, 0):
                        fixtures.append(dict(seed=seed, pair=m, map=m, side=side, b=rival,
                                             a_kit=kit, kits=enemy + kit if side else kit + enemy))
                for actor in reversed(check.PILOTS):
                    rows = []
                    for start in fixtures:
                        m = start['map']
                        t, y = 10800, 'draw'
                        if actor == family:
                            t, y = (6960 if family == 'roll' and m >= 62 else 6959), 'a'
                        elif actor == 'mixed':
                            if (family == 'roll' and m < 62) or (family == 'bow' and m >= 62):
                                t, y = 600, 'a'
                            elif family == 'brawl':
                                t, y = (601, 'a') if order == 0 else (6960, 'b')
                        elif actor == 'pair' and family == 'brawl' and order == 4:
                            t, y = 600, ('a' if start['side'] else 'b')
                        elif actor == 'prior' and family == 'brawl' and rival == 'r2':
                            if start['a_kit'] == [20, 11, 2] and start['side'] == 0:
                                t, y = 6959, 'a'
                        rows.append(dict(start, ticks=t, outcome=y))
                    yield family, actor, rival, rows


class Score(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = check.reconstruct(synthetic())
        cls.groups = cls.result['groups']

    def test_estimates(self):
        self.assertEqual(set(self.result), {'groups', 'primary_pp', 'late_primary_pp', 'passed', 'teachers'})
        self.assertEqual(self.result['teachers'], dict(roll=True, bow=True))
        self.assertEqual(self.result['passed'], dict(mixed=True))
        self.assertEqual(self.result['primary_pp'], [25., 0.])
        self.assertEqual(self.result['late_primary_pp'][0], 12.5)
        self.assertAlmostEqual(self.result['late_primary_pp'][1], 1.96 * 12.5 / sqrt(123))
        for f in ('roll', 'bow'):
            effect = self.groups[f][f]['minus_pp']['mixed']
            self.assertEqual(effect[0], 25.)
            self.assertAlmostEqual(effect[1], 1.96 * 25 / sqrt(123))
            self.assertEqual(self.groups[f + '/counter']['mixed']['early_wins'], 744)
            self.assertEqual(self.groups[f + '/random']['mixed']['games'], 4464)
            self.assertEqual(self.groups[f + '/r2/order5']['mixed']['games'], 496)
        self.assertEqual(self.groups['roll']['roll']['late_wins'], 2976)
        self.assertEqual(self.groups['bow']['bow']['late_wins'], 0)
        self.assertEqual(self.groups['roll']['roll']['late_minus_pp']['mixed'], [0., 0.])
        overall = self.groups['overall']['mixed']
        self.assertEqual(overall['games'], 15872)
        self.assertEqual(overall['wins'], 5952)
        self.assertEqual(overall['draws'], 9920)
        self.assertEqual(overall['timeouts'], 9920)
        self.assertEqual(overall['score'], 2 / 3)
        self.assertEqual(overall['minus_pp']['ordinary'], [50 / 3, 0.])
        self.assertEqual(len(self.groups), 101)
        for cell in self.groups.values():
            self.assertEqual(set(cell), set(check.PILOTS))
            for actor, row in cell.items():
                self.assertEqual(row['games'], row['wins'] + row['losses'] + row['draws'])
                for key in ('minus_pp', 'late_minus_pp'):
                    if actor in ('mixed', 'roll', 'bow'):
                        self.assertEqual(set(row[key]), set(check.PILOTS))
                        self.assertEqual(row[key][actor], [0., 0.])
                    else:
                        self.assertNotIn(key, row)

    def test_slot_slices(self):
        self.assertEqual(self.groups['brawl'], self.groups['brawl/order0'])
        self.assertEqual(self.groups['brawl']['mixed']['wins'], 1984)
        self.assertEqual(self.groups['brawl']['mixed']['early_wins'], 0)
        self.assertEqual(self.groups['brawl/seat0']['mixed']['wins'], 992)
        self.assertEqual(self.groups['brawl/dc']['mixed']['wins'], 992)
        self.assertEqual(self.groups['brawl/all']['mixed']['late_losses'], 9920)
        self.assertEqual(self.groups['brawl/all']['mixed']['late_as_draw'], 7 / 12)
        self.assertEqual(self.groups['brawl/dash2']['mixed']['score'], .5)
        self.assertEqual(self.groups['brawl/dash0']['pair']['early_wins'], 992)
        self.assertEqual(self.groups['brawl/dash1']['pair']['early_losses'], 0)
        self.assertEqual(self.groups['brawl/kit3/order0']['prior']['wins'], 124)
        self.assertEqual(self.groups['brawl/seat0']['prior']['wins'], 124)
        self.assertEqual(self.groups['brawl/seat1']['prior']['wins'], 0)
        self.assertEqual(self.groups['brawl/r2']['prior']['wins'], 124)
        self.assertEqual(self.groups['brawl/dc']['prior']['wins'], 0)
        for i in range(4):
            self.assertEqual(self.groups[f'brawl/kit{i}']['mixed']['wins'], 496)
            self.assertEqual(self.groups[f'brawl/kit{i}/order4']['pair']['losses'], 248)

    def test_gates(self):
        # A feasible map vector with sum 1519 and sum of squares 614389.
        # Its mean and paired half-width coincide exactly.
        diffs = [13] + [12] * 13
        for center, offset in zip([13] * 15 + [12] * 40, [75] * 52 + [73, 7, 1], strict=True):
            diffs.extend([center + offset, center - offset])
        estimate = check.contrast(check.np.array(diffs), 48)
        self.assertEqual(estimate[0], estimate[1])
        cases = [('overall', 'mixed', 'ordinary', 3, True), ('overall', 'mixed', 'kc05', 3, True),
                 ('overall', 'mixed', 'blend', 3, True), ('overall/dc', 'mixed', 'blend', 0, False),
                 ('overall', 'mixed', 'prior', 0, False), ('overall', 'mixed', 'student', 0, False),
                 ('roll', 'mixed', 'founder', 0, True), ('other', 'mixed', 'ordinary', -2, True),
                 ('brawl', 'mixed', 'founder', -2, True), ('bow', 'bow', 'mixed', 2, True),
                 ('roll', 'roll', 'ordinary', 3, True), ('bow/r2', 'bow', 'mixed', 0, False),
                 ('roll/order5', 'roll', 'founder', -5, True)]
        for label, actor, ref, boundary, allowed in cases:
            with self.subTest(label=label, actor=actor, ref=ref):
                contrasts = self.groups[label][actor]['minus_pp']
                for mean, expected in [(boundary, allowed), (boundary - 1e-10, False), (boundary + 1e-10, True)]:
                    with patch.dict(contrasts, {ref: [mean, 0.]}):
                        passed, teachers = check.decisions(self.groups)
                        self.assertEqual({**passed, **teachers}, dict(mixed=True, roll=True, bow=True) |
                                         {actor: expected})
        for label, actor, ref in [('overall', 'mixed', 'kc05'), ('roll', 'roll', 'mixed')]:
            with patch.dict(self.groups[label][actor]['minus_pp'], {ref: [4., 4.]}):
                passed, teachers = check.decisions(self.groups)
                self.assertFalse({**passed, **teachers}[actor])

    def test_bad_starts(self):
        batch = next(synthetic())
        with self.assertRaises(AssertionError):
            check.reconstruct([batch, batch])
        with self.assertRaises(AssertionError):
            check.reconstruct([batch])
        for change in [dict(ticks=0), dict(side=False), dict(a_kit=[1, 2, 3]), dict(map=5),
                       dict(kits=[5, 7, 10] + batch[3][0]['a_kit'])]:
            stream = synthetic()
            first = next(stream)
            with patch.dict(first[3][0], change), self.assertRaises(AssertionError):
                check.reconstruct(chain([first], stream))
        # One absent crossing in an otherwise complete panel.
        stream = synthetic()
        next(stream)
        with self.assertRaises(AssertionError):
            check.reconstruct(stream)


if __name__ == '__main__':
    unittest.main()

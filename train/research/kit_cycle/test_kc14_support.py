"""Frozen assignments, invented outcomes. No evaluation files or simulator access."""
import math
import unittest

import numpy as np

import kc14_support as s


def example(change):
    for _, family, pilot, rival, rows in s.audit.fixtures():
        if family != 'roll':
            return
        if pilot not in ('mixed', 'coverage'):
            continue
        # The schedule shares row dictionaries across pilots. Keep invented outcomes private.
        rows = [row.copy() for row in rows]
        for row in rows:
            order, side = tuple(row['a_kit']), row['side']
            rival_kit = row['kits'][:3] if side else row['kits'][3:]
            added, lost = change[order]
            hit = any(a in added for a in rival_kit) and not any(a in lost for a in rival_kit)
            if pilot == 'mixed':
                row['outcome'] = 'draw' if side else 'b'
            else:
                row['outcome'] = 'a' if hit else 'b'
        yield family, pilot, rival, rows


def official(added):
    """+75 per added-only pair and -25 elsewhere, paired over maps."""
    n = sum(x+y for x, y in added)
    mean = 100*sum(x for x, _ in added)/n-25
    residual = [75*x-25*y-mean*(x+y) for x, y in added]
    return [mean, 1.96*math.sqrt(124/123*sum(v*v for v in residual))/n]


class Support(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = s.audit.KS/'plan.json'
        assert s.audit.c.sha(plan) == s.audit.ALLOCATION
        cls.change = s.changes(s.audit.c.load(plan)['spec']['tables'])
        cls.stream = list(example(cls.change))
        cls.worlds = list(s.paired_worlds(reversed(cls.stream), cls.change))
        checks = {}
        for r in ('dc', 'k2', 'all'):
            counts = [[0, 0] for _ in range(124)]
            for m, rival, values in cls.worlds:
                if r in ('all', rival):
                    n = len(values.get('added_only', []))
                    counts[m][0] += n
                    counts[m][1] += 12-n
            checks[r] = official(counts)
        cls.score = dict(groups={'roll/random': {'coverage': {'minus_pp': {'mixed': checks.pop('all')}}}},
                         rival_random_pp=checks)

    def test_labels(self):
        change = {1, 2}, {4}
        self.assertEqual(s.label([1, 1, 5], change), 'added_only')
        self.assertEqual(s.label([1, 4, 5], change), 'both')
        self.assertEqual(s.label([4, 4, 4], change), 'lost_only')
        self.assertEqual(s.label([5, 5, 5], change), 'neither')

    def test_cells(self):
        result = s.summarize(self.worlds, self.score)
        for panel, row in result.items():
            self.assertEqual(row['starts'], sum(s.EXPECTED[panel]))
            for name, cell in row['cells'].items():
                value = 75 if name == 'added_only' else -25
                np.testing.assert_allclose(cell['effect_pp'], [value, 0])
                self.assertAlmostEqual(cell['contribution_pp'][0], value*cell['starts']/row['starts'])
            np.testing.assert_allclose(row['within_world_added_minus_neither_pp'], [100, 0])
        self.assertEqual(result['all']['eligible_worlds'], 355)
        self.assertEqual([(result[r]['eligible_worlds'], result[r]['eligible_maps'])
                          for r in ('dc', 'k2', 'all')], [(177, 122), (178, 119), (355, 124)])
        self.assertEqual(result['dc']['eligible_worlds']+result['k2']['eligible_worlds'], 355)

    def test_unequal_world_counts(self):
        # Keep every world's total fixed while varying the added vs neither difference.
        worlds = []
        differences = [[] for _ in range(124)]
        for j, (m, rival, values) in enumerate(self.worlds):
            x, y = values.get('added_only'), values.get('neither')
            if x and y:
                delta = j % 4
                values = dict(values, added_only=[v-delta*len(y) for v in x],
                              neither=[v+delta*len(x) for v in y])
                differences[m].append(100-delta*(len(x)+len(y)))
            worlds.append((m, rival, values))
        mean = sum(map(sum, differences))/355
        ss = sum((sum(v)-mean*len(v))**2 for v in differences)
        row = s.summarize(worlds, self.score)['all']
        np.testing.assert_allclose(row['within_world_added_minus_neither_pp'],
                                   [mean, 1.96*math.sqrt(ss*124/123)/355])

    def test_corruption(self):
        for stream in (self.stream[:-1], self.stream+self.stream[:1]):
            with self.assertRaises(AssertionError):
                list(s.paired_worlds(stream, self.change))
        with self.assertRaises(AssertionError):
            s.summarize(self.worlds, dict(self.score, rival_random_pp={'dc': [0, 0]}))


if __name__ == '__main__':
    unittest.main()

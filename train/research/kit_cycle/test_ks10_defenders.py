"""Check assignment changes on the closed input tables without starting any job."""
from collections import Counter
from copy import deepcopy
import unittest

import ks10_defenders as design


class Allocation(unittest.TestCase):
    def setUp(self):
        def tables(name):
            return design.read(design.A/name/'plan.json')['spec']['tables']
        self.source = tables('ks09')
        self.joint = tables('ks03')['joint']

    def test_changes(self):
        before = deepcopy(self.source)
        new, indices = design.replace(self.source, self.joint)
        self.assertEqual(before, self.source)
        self.assertEqual(new['standard'], before['standard'])
        self.assertEqual(Counter(design.label(new['mixed'][i]) for i in indices),
                         {'roll/random':12, 'bow/random':12})
        for name in ('mixed','ordinary'):
            self.assertEqual([i for i in range(256) if new[name][i] != before[name][i]], indices)
            self.assertEqual([r[:3] for r in new[name]], [r[:3] for r in before[name]])
            added = design.support(new[name])-design.support(before[name])
            self.assertEqual(len(added), 24)
            self.assertTrue(added <= design.support(self.joint))
        self.assertEqual([r[3:] for r in new['mixed']], [r[3:] for r in new['ordinary']])
        self.assertEqual(design.replace(self.source, self.joint[::-1]), (new, indices))

    def test_reject_drift(self):
        for name in self.source:
            source = deepcopy(self.source)
            source[name][0][3] = -1
            with self.assertRaises(AssertionError):
                design.replace(source, self.joint)
        with self.assertRaises(AssertionError):
            design.replace(self.source, self.joint[:-1]+[self.joint[1]])

    def test_proposal(self):
        report = design.proposal()
        self.assertEqual(report['table_hashes']['mixed'],
                         '59ad6f79cff3cd8b0a53e00e3da35058bd37b25380e73d2677f30de9b731ce29')
        for arm, total in [('mixed', 110995), ('standard', 107676)]:
            rows = report['historical'][arm]
            self.assertEqual(sum(rows[x+'/cross']['games'] for x in ('roll','bow')), total)


if __name__ == '__main__':
    unittest.main()

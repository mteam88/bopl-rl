"""CPU fixtures, synthetic complete outcomes, paired uncertainty and failure cases."""
from copy import deepcopy
import json
from math import sqrt
import unittest
from unittest.mock import patch

import numpy as np

import check_kc12 as check
import kc17_design as d
import kc17_score as s


def synthetic(panel, lose_displaced=False):
    for _, family, actor, rival, kw in panel:
        rows = d.h.schedule(kw)
        for row in rows:
            # Proportional to map parity, so both target deltas are correlated.
            win = actor == 'mixed' and row['map'] % 2 and family in d.ORDERS
            if lose_displaced:
                win = actor == 'standard' and family == 'bow'
            row.update(b=rival, ticks=600 if win else 10800, outcome='a' if win else 'draw')
        yield family,actor,rival,rows


def boundary():
    cells = {}
    for label in ('overall','overall/dc','overall/k2','roll','bow','roll/random','bow/random',
                  'roll/counter','bow/counter','brawl','brawl/all','other'):
        raw = np.zeros((len(d.PILOTS),124),dtype=np.int64)
        if label.startswith('overall'):
            raw[d.PILOTS.index('mixed')] = 6
            raw[d.PILOTS.index('standard')] = 5
        elif label.endswith('/random'):
            raw[d.PILOTS.index('mixed')] = 2
        elif label.endswith('/counter'):
            raw[d.PILOTS.index('standard')] = 4
        elif label in ('brawl','brawl/all','other'):
            raw[d.PILOTS.index('founder')] = 4
        cells[label] = raw,raw,100
    return cells


class Fixtures(unittest.TestCase):
    def test_schedule(self):
        full = d.tasks(d.main_panel(),1456)
        extra = d.tasks(d.displaced_panel(),48)
        self.assertEqual(d.digest(full),'a383e46ebc23eb7430f5f0cc82b1a1aa72b6c9b42095fa66b703e32f9512dff1')
        self.assertEqual(d.digest(extra),'59a430f475a77e403ac14a7616a64f0aff4a723faadae0690db81a646832279c')
        with patch.multiple(check, BASE=652000000, ACTORS=d.PILOTS, COUNT=1456):
            for task,fx in zip(full,check.fixtures(),strict=True):
                self.assertEqual(task,check.task(*fx))
        for tasks, count in [(full,3968),(extra,496)]:
            self.assertEqual(len({t[4]['seed_base']+i for t in tasks for i in range(124)}),count)
        self.assertFalse({t[4]['seed_base'] for t in full} & {t[4]['seed_base'] for t in extra})
        for task in extra:
            name,family,actor,rival,kw,sha = task
            rows = [dict(x,seed_base=kw['seed_base']) for x in d.h.schedule(kw)]
            self.assertEqual(task,check.task(name,family,actor,rival,rows))
            self.assertEqual(kw['b_kits'],[[4,2,30] if family=='roll' else [3,2,10]]*124)

    def test_paired(self):
        main = s.primary_panel(synthetic(d.main_panel()))
        extra = s.displaced_score(synthetic(d.displaced_panel()))
        self.assertNotIn('nominee',main)
        self.assertEqual(len(main['groups']),107)
        self.assertEqual(len(extra),46)
        self.assertEqual(sum(main['groups'][g][a]['games'] for g in ('overall','brawl/all') for a in d.PILOTS),361088)
        self.assertEqual(sum(extra[g][a]['games'] for g in ('roll','bow') for a in d.PAIR),11904)
        self.assertEqual(main['groups']['roll/random']['mixed']['games'],4464)
        self.assertEqual(main['groups']['bow/counter']['mixed']['games'],1488)
        self.assertEqual(main['groups']['brawl']['mixed']['games'],1984)
        np.testing.assert_allclose(main['random_pp']['standard'],[25,1.96*25/sqrt(123)])
        np.testing.assert_allclose(main['without_counters_pp']['pair'],[50/3,1.96*50/3/sqrt(123)])
        for rival in d.RIVALS:
            # Reconstruct unequal denominators from the counter partitions.
            sums = []
            for i in range(2):
                partition = np.random.default_rng(652100000+i).permutation(124).reshape(4,31)
                counter = partition[d.RIVALS.index(rival)::2].flatten()
                n = np.full(124,24)
                n[counter] = 12
                self.assertEqual(n.sum(),2232)
                scores = 50*(np.arange(124)%2)
                mean = (scores@n)/2232
                sums.append((mean,n*(scores-mean)/2232))
            mu = sum(x[0] for x in sums)/2
            residual = sum(x[1] for x in sums)/2
            width = 1.96*sqrt(124/123*sum(residual**2))
            np.testing.assert_allclose(main['random_rival_pp'][rival]['targets'],[mu,width])
        self.assertEqual(s.decision(main,extra),dict(primary=True,passed=dict(mixed=True),failures=[],nominee='mixed'))
        bad = s.displaced_score(synthetic(d.displaced_panel(),True))
        self.assertEqual(s.decision(main,bad),dict(primary=True,passed=dict(mixed=False),
                                                    failures=['bow/displaced/standard'],nominee=None))
        self.assertEqual(s.decision(main,extra)['nominee'],'mixed')

        main['rules'].update({'overall/standard':False, 'bow/founder':False})
        verdict = s.decision(main,bad)
        self.assertEqual(verdict,s.decision(json.loads(json.dumps(main,sort_keys=True)),bad))
        main['rules']['incorrect'] = main['rules'].pop('overall/standard')
        with self.assertRaisesRegex(ValueError,'main rules'):
            s.decision(main,extra)

    def test_thresholds(self):
        initial = boundary()
        self.assertTrue(all(s.main_rules(initial)['rules'].values()))
        cases = [('roll/counter','standard',5),('bow/counter','standard',5),('overall','standard',6),
                 ('bow','founder',1),('other','founder',5),('brawl','ordinary',5),('brawl/all','founder',5),
                 ('overall','ordinary',1),('overall','blend',1),('overall/dc','kc05',6),('overall/k2','ordinary',6)]
        cases.extend(('overall',a,6) for a in ('pair','higher','original','prior','previous','student'))
        for label,ref,value in cases:
            with self.subTest(label=label,ref=ref):
                cells = deepcopy(initial)
                cells[label][0][d.PILOTS.index(ref)] = value
                self.assertFalse(s.main_rules(cells)['rules'][f'{label}/{ref}'])
        for ref in s.REFERENCES:
            cells = deepcopy(initial)
            cells['other'][0][d.PILOTS.index(ref)] = 4
            self.assertFalse(s.main_rules(cells)['rules']['without_counters/'+ref])
        for value in (1,np.tile([-80,80],62)):
            cells = deepcopy(initial)
            cells['roll/random'][0][d.PILOTS.index('standard')] = value
            self.assertFalse(s.main_rules(cells)['rules']['primary/standard'])

    def test_invalid(self):
        batch = next(synthetic(d.displaced_panel()))
        with self.assertRaises(ValueError):
            s.displaced_score([batch])
        batch[-1][0]['kits'][3] += 1
        with self.assertRaisesRegex(ValueError,'displaced world'):
            s.displaced_score([batch])
        before = s.main.PILOTS
        batch = next(synthetic(d.main_panel()))
        with self.assertRaisesRegex(ValueError,'duplicate'):
            s.primary_panel([batch,batch])
        self.assertIs(s.main.PILOTS,before)


if __name__ == '__main__':
    unittest.main()

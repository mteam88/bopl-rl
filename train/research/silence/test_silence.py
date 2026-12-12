import itertools
import unittest

import numpy as np

from report import bootstrap, bounds, schedule


def longest(bits):
    return max((len(list(g)) for v,g in itertools.groupby(bits) if not v),default=0)


class Tests(unittest.TestCase):
    def test_lower_bounds_exhaustive(self):
        # Every pair of silence histories for five decision epochs, all terminal
        # lengths, with/without chords, jumpless and jump-only epochs included.
        n = 5
        for a,b in itertools.product(itertools.product([0,1],repeat=n), repeat=2):
            for chord in (0,1):
                h = dict(decisions=n)
                for name, bits in [('a',a), ('b',b)]:
                    h['free_'+name] = n
                    h['latched_'+name] = 0
                    h['idle_max_s_'+name] = round(longest(bits)/15,2)
                    h['buttons_'+name] = [n*chord,sum(bits),sum(bits)*chord,sum(bits)*chord]
                for size in range(4*n-3,4*n+1):
                    either = [a[i//4] or b[i//4] for i in range(size)]
                    run, total = bounds(h,size)
                    self.assertLessEqual(run,longest(either))
                    self.assertLessEqual(total,either.count(0))

    def test_roundtrip(self):
        self.assertEqual([round(round(i/15,2)*15) for i in range(2701)], list(range(2701)))

    def test_bootstrap_keeps_roles_and_seeds(self):
        # Variation within pairs and between training seeds, none between pairs
        # within a seed. Both must stay balanced; time shares use tick weights.
        blocks = []
        for seed in range(2):
            d = {k:np.array([1,0,0,1]) for k in ('run30','run60','run90',
                 'run30_pre_cutoff','late','never_close','credit_games')}
            d['never_close'] = np.full(4,seed)
            d['ticks'] = np.full(4,6000+4000*seed)
            d['run_ticks'] = d['run30']*d['ticks']
            d['total_silent_ticks'] = d['ticks'] if seed else d['run_ticks']
            blocks.append(d)
        ranges = bootstrap(blocks,np.random.default_rng(0))
        for k in ('run30','never_close','run_share'):
            self.assertEqual(ranges[k],[0.5,0.5])
        self.assertEqual(ranges['total_silent_share'],[0.8125,0.8125])

    def test_schedule(self):
        for track, pairs in [('order',500), ('any3',1000)]:
            kw,tasks = schedule(track,0,list(range(124)))
            self.assertEqual(len(tasks),2*pairs)
            self.assertEqual(kw['delay_a'],kw['delay_b'])
            self.assertEqual(kw['delay_a'],0)
            x,y=tasks[:2]
            self.assertEqual(x['map'],y['map'])
            self.assertEqual(x['seed'],y['seed'])
            self.assertEqual(x['kits']==y['kits'],track=='any3')
            self.assertEqual(x['a_kit']==y['a_kit'],track=='order')

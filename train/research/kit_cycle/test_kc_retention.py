import unittest

import numpy as np

import kc_retention as r


class Retention(unittest.TestCase):
    def test_unequal_clusters_and_empty_maps(self):
        n = np.zeros(124, int)
        n[:2] = [2, 4]
        totals = np.zeros(124)
        totals[0] = 150
        mean, u = r.estimate(n, totals)
        self.assertEqual(mean, 25)
        self.assertAlmostEqual(r.interval(mean, u)[1], 1.96*100/6*np.sqrt(2*124/123))
        with self.assertRaises(AssertionError):
            r.estimate(n*0, totals)

    def test_shuffled_seats_duplicate_abilities_and_shared_map_noise(self):
        actors = {'mixed', 'ordinary'}
        stream = []
        for actor in actors:
            for i in range(16):
                rows = []
                for m in range(124):
                    kit = [[4]*3, [2]*3, [3]*3, [3]*3][i % 4]
                    enemy = [16, 28, 14]
                    for side in (1, 0):
                        outcome = 'draw' if actor == 'ordinary' else ('a' if m % 2 else 'b')
                        rows.append(dict(map=m, seed=i*124+m, side=side, a_kit=kit,
                                         kits=enemy+kit if side else kit+enemy, outcome=outcome))
                stream.append(('other', actor, ('dc', 'k2')[i % 2], rows))
        # Balance the same kit distribution for the two rivals.
        stream = [(f, a, ('dc', 'k2')[(i//4) % 2], rows) for i, (f, a, _, rows) in enumerate(stream)]
        np.random.default_rng(91).shuffle(stream)
        starts = list(r.paired(stream, actors))
        official = {k: {'mixed': {'minus_pp': {'ordinary': [0, 98/np.sqrt(123)]}}}
                    for k in ('other', 'other/dc', 'other/k2')}
        groups = r.summarize(starts, [('mixed', 'ordinary')], official)
        self.assertEqual(groups['all']['target']['any']['starts'], 992)
        self.assertEqual(groups['dc']['target_brawl']['none']['worlds'], 496)
        for panel in groups.values():
            for split in panel.values():
                self.assertEqual(split['none_minus_any_pp']['mixed-ordinary'], [0, 0])
        with self.assertRaises(AssertionError):
            list(r.paired(stream + stream[:1], actors))
        with self.assertRaises(AssertionError):
            list(r.paired(stream[1:], actors))

    def test_refuse_interrupted(self):
        for panel in ('kc12', 'kc14'):
            with self.assertRaises(ValueError):
                r.report(panel, '', '', '', '')


if __name__ == '__main__':
    unittest.main()

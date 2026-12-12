import random
import unittest
from unittest.mock import patch

import design as d
from dc_train import deals


class TestDesign(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(len(d.history()), 512)
        self.assertNotEqual(d.draw(d.rsp.SEEDS[1], set())[1], d.training.lineups(d.rsp.SEEDS[1]))
        report = d.report()
        self.assertEqual(report['fixtures'], 'faaf341111f2abd0db29af10bc4a181d75a23714a260826ae741863c405d3fd8')
        self.assertEqual(report['streams']['streams'], 22987)
        self.assertEqual(min(report['shared_defenders'].values()), 3)
        self.assertEqual(max(report['shared_defenders'].values()), 14)
        for seed in (*d.SEEDS, d.CANARY):
            rows = d.lineups(seed)
            self.assertEqual(len({tuple(sorted(k[3:])) for k in rows}), 256)
            rng = random.Random(f'DC01:{seed}')
            self.assertEqual([r[:3] for r in rows], [rng.choices(d.rsp.IDS, k=3) for _ in rows])
        with self.assertRaises(ValueError):
            d.lineups(d.rsp.SEEDS[0])

    def test_seeds(self):
        blocks = {}
        for seed in random.Random('BR01:replication:unit:1').sample(range(18000,40000), 12):
            blocks.setdefault(seed >> 8, seed)
        fresh = (*d.SEEDS, d.CANARY)
        self.assertEqual(tuple(blocks.values())[:7], fresh)
        self.assertEqual(d.workers(fresh)['initial_states'], 2688)
        for seed in fresh:
            keys = iter(d.worker_keys(seed))
            for w in range(192):
                world, side = deals.xorshift(next(keys)), deals.xorshift(next(keys))
                self.assertEqual(next(deals.reset_stream(seed,w,[0])),
                                 (world,0,deals.xorshift(deals.xorshift(world)) % 256,side & 1))
        for bad in (d.SEEDS[0], d.SEEDS[0]^1, 16403, True, -1):
            with self.assertRaises(ValueError):
                d.workers((*d.SEEDS, bad))
        with patch.object(d,'worker_keys', return_value=(1, 2)), self.assertRaises(ValueError):
            d.workers(fresh)
        with patch.object(d,'base',return_value=518_000_000), self.assertRaises(ValueError):
            d.streams()

    def test_scenes(self):
        authored = {tuple(sorted(k)) for k in d.dc.f.lineups(d.dc.p.MIX)}
        for s in d.SEEDS:
            self.assertEqual(len(list(d.scenes(s))), 12)
            for i, kw in d.scenes(s):
                rows, tasks = d.screen.schedule('base', 'r2', kw)
                self.assertEqual(len(rows), 248)
                order = list(d.screen.MAPS)
                d.screen.h.gpu.np.random.default_rng(d.base(s,i) ^ 0x5a5a5a5a).shuffle(order)
                for j, (a,b) in enumerate(zip(kw['a_kits'],kw['b_kits'],strict=True)):
                    if i >= 6:
                        self.assertEqual(len({tuple(sorted(a)), tuple(sorted(b))} & authored), 2)
                    for side in (0,1):
                        task = tasks[2*j + side]
                        self.assertEqual((task.seed,task.map,task.side_a), (d.base(s,i)+j,order[j],side))
                        self.assertEqual(list(task.kits), b+a if side else a+b)


if __name__ == '__main__':
    unittest.main()

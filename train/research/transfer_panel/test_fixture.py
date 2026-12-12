"""CPU-only fixture checks; no model inference, games, or result reads."""
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
import unittest

import fixture as f


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = f.roster()
        cls.blocks = {name: kw for name, _, kw in f.blocks(cls.models)}

    def test_frozen_assets_and_schedule(self):
        self.assertEqual(json.loads(json.dumps(f.manifest())), f.load(f.HERE / 'frozen.json'))
        self.assertEqual(len(self.blocks), 2 * 6 * (3 + 2 * 3))
        self.assertEqual(len({m['sha256'] for m in self.models.values()}), 4)
        self.assertEqual([m['trained_delay'] for m in self.models.values()], [9, 5, 5, 9])
        names = {a['id']: a['name'] for a in f.load(f.ROOT / 'native/data/ability-coverage.json')['abilities']}
        self.assertEqual([[names[x] for x in k] for k in f.KITS], [
            ['Drill', 'Teleport', 'Gust'], ['Rock', 'Grappling hook', 'Missile'],
            ['Black hole', 'Growth ray', 'Beam'], ['Engine', 'Dash', 'Grappling hook']])

    def test_real_task_abi_and_pairing(self):
        worlds = {}
        for name, kw in self.blocks.items():
            self.assertEqual(kw['n_slots'], 248)
            self.assertFalse(kw['use_bf16'] or kw['swap_kits'])
            self.assertEqual(kw['temp_a'] + kw['temp_b'], [1.]*6)
            seed = int(name.split('/')[0])
            for flags in (0, 5):
                rows, tasks = f.schedule(kw, flags)
                self.assertEqual(len(rows), len(tasks))
                self.assertEqual(sorted(r['map'] for r in rows[::2]), list(range(124)))
                for n, (r, t) in enumerate(zip(rows, tasks, strict=True)):
                    pair, side = divmod(n, 2)
                    a, b = kw['a_kits'][pair], kw['b_kits'][pair]
                    expected = b + a if side else a + b
                    self.assertEqual(r, dict(map=t.map, pair=pair, seed=f.BASE[seed]+pair,
                                            side=side, a_kit=a, kits=expected))
                    self.assertEqual((t.seed, t.map), worlds.setdefault((seed, pair), (r['seed'], r['map'])))
                    self.assertEqual((t.side_a, list(t.kits), t.max_ticks), (side, expected, 10800))
                    self.assertEqual((list(t.delay), list(t.ablate)), ([0, 0], [112, 112]))
                    self.assertEqual((t.actflags[side], t.actflags[1-side]), (flags, 0))
        self.assertEqual(len({s for s, m in worlds.values()}), 248)

    def test_roles_orders_and_matched_controls(self):
        for seed in f.BASE:
            def cell(track, order, opp='s2'):
                return self.blocks[f'{seed}/{track}/{opp}/{order}']
            for order in range(6):
                xy, yx = cell('xy', order), cell('yx', order)
                self.assertEqual((xy['a_kits'], xy['b_kits']), (yx['b_kits'], yx['a_kits']))
                for k in f.SPECIAL:
                    self.assertEqual(cell(k, order), cell(k, order, k))
            edges, mirror, combos = Counter(), defaultdict(Counter), Counter()
            kit_id = {frozenset(k): i for i, k in enumerate(f.KITS)}
            for p in range(124):
                for track in ('xy', 'yx', 'same', *f.SPECIAL):
                    a, b = [[tuple(cell(track, o)[key][p]) for o in range(6)] for key in ('a_kits', 'b_kits')]
                    i = kit_id[frozenset(a[0])]
                    self.assertCountEqual(a, permutations(f.KITS[i]))
                    if track == 'xy':
                        edges[tuple(sorted((i, kit_id[frozenset(b[0])])))] += 1
                    if track in ('xy', 'yx'):
                        continue
                    self.assertEqual(len(set(b)), 1)
                    if track == 'same':
                        self.assertIn(b[0], a)
                        mirror[i][b[0]] += 1
                    else:
                        self.assertIn(list(b[0]), self.models[track]['kits'])
                        combos[track, i, b[0]] += 1
            self.assertEqual(set(edges), set(combinations(range(4), 2)))
            self.assertEqual(sorted(edges.values()), [20, 20, 20, 20, 22, 22])
            self.assertEqual(len(mirror), 4)
            for counts in mirror.values():
                self.assertEqual(sorted(counts.values()), [5]*5 + [6])
            self.assertEqual((len(combos), min(combos.values()), max(combos.values())), (48, 7, 8))


if __name__ == '__main__':
    unittest.main()

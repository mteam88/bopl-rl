"""CPU checks on the KC12 assignment and invented result rows only."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import unittest
from unittest.mock import patch

import check_kc12 as v


SCHEDULE = 'a6e3ad9e774b170312e088fff6ba3713501240ee97699dd22e69227a90ca7754'


class CheckFixtures(unittest.TestCase):
    def test_tasks(self):
        tasks = [v.task(*fx) for fx in v.fixtures()]
        self.assertEqual(sha256(v.c.canonical(tasks)).hexdigest(), SCHEDULE)
        self.assertEqual(len(tasks), 1232)
        self.assertEqual(len({t[0] for t in tasks}), 1232)
        self.assertEqual(sum(t[4]['n_slots'] for t in tasks), 305536)
        for start in range(0, len(tasks), 11):
            group = tasks[start:start+11]
            self.assertEqual(tuple(t[2] for t in group), v.ACTORS)
            self.assertTrue(all(t[3:] == group[0][3:] for t in group))

    def test_worlds(self):
        blocked = v.exclusions()
        self.assertEqual(len(blocked), 290)
        targets = {tuple(sorted(k)) for k in v.frozen.BRAWL + [x for x, _ in v.c.KITS.values()]}
        worlds = defaultdict(list)
        counters = defaultdict(Counter)
        for name, family, actor, rival, rows in v.fixtures():
            if actor != 'founder':
                continue
            block, order = map(int, name.split('_')[1:3])
            self.assertEqual(rival, ('dc', 'k2')[block % 2])
            self.assertEqual(sorted(x['map'] for x in rows[::2]), list(range(124)))
            for x, y in zip(rows[::2], rows[1::2], strict=True):
                a, b = x['a_kit'], x['kits'][3:]
                self.assertEqual(x['kits'], a+b)
                self.assertEqual(x['side'], 0)
                self.assertEqual(y, dict(x, side=1, kits=b+a))
                m = x['map']
                worlds[family, x['seed'], m, tuple(b), rival].append(tuple(a))
                if family == 'other':
                    self.assertNotIn(tuple(sorted(a)), targets)
                else:
                    original = (v.frozen.BRAWL[(m+block//2) % 4] if family == 'brawl'
                                else v.c.KITS[family][0])
                    self.assertEqual(tuple(a), list(permutations(original))[order])
                if family in v.c.KITS and b == v.c.KITS[family][1]:
                    if order == 0:
                        counters[family][m] += 1
                else:
                    self.assertNotIn(tuple(sorted(b)), blocked)
        self.assertEqual(len(worlds), 3968)
        self.assertEqual(len({k[1] for k in worlds}), 3968)
        for (family, *_), kits in worlds.items():
            self.assertEqual(kits, [kits[0]] if family == 'other' else list(permutations(kits[0])))
        for family in ('roll', 'bow'):
            self.assertEqual(counters[family], Counter(range(124)))

    def test_bindings(self):
        keys = ('ACTORS', 'RIVALS', 'BASE', 'COUNT', 'task')

        def values():
            return tuple(getattr(v.frozen, key) for key in keys)

        before = values()
        stream = v.fixtures()
        next(stream)
        self.assertEqual(values(), before)
        self.assertEqual(next(v.frozen.fixtures())[-1][0]['seed'], 632000000)
        with self.assertRaises(AssertionError):
            next(v.batches(Path('/invented'), dict(tasks=[]), dict(games={})))
        self.assertEqual(values(), before)
        self.assertEqual(next(stream)[-1][0]['seed'], 636000000)

    def test_native_bytes(self):
        # Construct the two physical seat records by byte offset, without struct.pack.
        name, family, pilot, _, rows = next(v.fixtures())
        for rival, writer in [('dc', 112), ('k2', 16)]:
            records = bytearray(72)
            for side, x in enumerate(rows[:2]):
                offset = 36*side
                for i, value in enumerate((x['seed'], x['map'], 10800)):
                    records[offset+4*i:offset+4*i+4] = value.to_bytes(4, 'little')
                records[offset+12:offset+19] = bytes([side] + x['kits'])
                records[offset+28+4*side] = 112
                records[offset+32-4*side] = writer
            task = v.task(name, family, pilot, rival, rows[:2])
            self.assertEqual(task[-1], sha256(records).hexdigest())

    def test_validation(self):
        fx = next(fx for fx in v.fixtures() if fx[3] == 'k2')
        name, family, actor, rival, scheduled = fx
        paths = {k: '/fake/'+k for k in v.ACTORS + v.RIVALS}
        plan = dict(paths=paths, tasks=[v.task(*fx)])
        rows = [dict(x, a=paths[actor], b=paths[rival], outcome='draw', draw_kind='both-dead',
                     ticks=5, behavior=dict(decisions=2, free_a=2, latched_a=0, free_b=1, latched_b=1))
                for x in scheduled]
        root = Path('/invented')
        path = root/(name+'.jsonl')
        with patch.object(v, 'COUNT', 1), patch.object(v.frozen, 'fixtures', lambda: iter([fx])), \
                patch.object(Path, 'glob', return_value=[path]) as listing, \
                patch.object(Path, 'read_bytes') as read:

            def run(**changes):
                raw = b'\n'.join(map(v.c.canonical, rows))
                read.return_value = raw
                stats = dict(games=248, pairs=124, delay_a=0, delay_b=0, wins=0, losses=0,
                             draws=248, sha256=sha256(raw).hexdigest())
                stats.update(changes)
                return list(v.batches(root, plan, dict(games={name: stats})))

            self.assertEqual(run(), [(family, actor, rival, rows)])
            for field, value in [('side', False), ('seed', 0), ('map', 8.5), ('ticks', 5.0),
                                 ('ticks', 10800), ('a', paths[rival]), ('b', paths[actor])]:
                with patch.dict(rows[0], {field: value}), self.assertRaises(AssertionError):
                    run()
            for edits in [dict(decisions=3), dict(free_a=1), dict(free_b=2),
                          dict(latched_a=-1, free_a=3), dict(latched_b=True)]:
                with patch.dict(rows[1]['behavior'], edits), self.assertRaises(AssertionError):
                    run()
            for edits in [dict(delay_a=False), dict(delay_b=1), dict(draws=247), dict(sha256='bad')]:
                with self.assertRaises(AssertionError):
                    run(**edits)
            with patch.dict(plan['tasks'][0][4], delay_b=1), self.assertRaises(AssertionError):
                run()
            with patch.object(v, 'task', v.c.task), self.assertRaises(AssertionError):
                run()
            listing.return_value = [path, root/'extra.jsonl']
            with self.assertRaises(AssertionError):
                run()
            listing.return_value = []
            with self.assertRaises(AssertionError):
                list(v.batches(root, plan, dict(games={name: {}})))


if __name__ == '__main__':
    unittest.main()

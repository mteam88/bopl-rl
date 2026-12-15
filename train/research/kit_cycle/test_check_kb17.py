"""KB17 independent fixture and synthetic archive checks. No games run."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb17 as v


class Checks(unittest.TestCase):
    def test_fixtures(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(), v.SCHEDULE)
        self.assertEqual(len(set(row[0] for row in tasks)), 32)
        slots = [{row[j] for row in v.training(7)[0]['spec']['tables']['mixed']} for j in range(3)]
        blocked = v.opening.exclusions()
        worlds, assigned, multisets = {}, {}, {}
        for name, pilot, rival, condition, kw, _ in tasks:
            seed = kw['seed_base']
            block = (seed-v.BASE)//1000
            self.assertEqual(name, f'b{block}_{condition}_{pilot}')
            self.assertEqual(rival, ('dc', 'r2')[block % 2])
            for j, m in enumerate(v.old.maps(seed)):
                kit, enemy = kw['a_kits'][j], kw['b_kits'][j]
                self.assertEqual(len(set(kit)), 3)
                self.assertNotIn(tuple(sorted(enemy)), blocked)
                self.assertEqual(sum(x in s for x, s in zip(kit, slots, strict=True)),
                                 3 if condition == 'supported' else 0)
                self.assertEqual(worlds.setdefault(seed+j, (m, rival, enemy)), (m, rival, enemy))
                self.assertEqual(assigned.setdefault((block//2, m, condition), kit), kit)
                self.assertEqual(multisets.setdefault((block//2, m), tuple(sorted(kit))), tuple(sorted(kit)))
        self.assertEqual((len(worlds), len(assigned), len(set(multisets.values()))), (496, 496, 248))

    def test_archive(self):
        fx = list(v.fixtures())[-1]
        tape = np.full((2700, 248, 24), -1, np.int32)
        tape[0] = 0
        tape[0, :, 6:9] = np.repeat(fx[4]['a_kits'], 2, axis=0)
        tape[0, :, 22:] = 65535
        with TemporaryDirectory() as tmp, patch.object(v, 'ROOT', Path(tmp)), \
                patch.object(v, 'fixtures', lambda: iter([fx])):
            path = v.ROOT/(fx[0]+'.npz')

            def save():
                np.savez_compressed(path, tape=tape, ticks=np.full(248, 4, np.int32),
                                    result=np.arange(248, dtype=np.int32)%3)
                return {fx[0]: v.c.sha(path)}

            hashes = save()
            rows = list(v.records(hashes))
            self.assertEqual(len(rows), 248)
            self.assertEqual(rows[0], dict(block=3, pilot='ordinary8', rival='r2', condition='missing',
                                           map=v.old.maps(649003000)[0], side=0, ticks=4, outcome='b'))
            self.assertEqual(rows[1], dict(rows[0], side=1, outcome='a'))
            self.assertEqual(rows[2]['outcome'], 'draw')
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes, extra='invalid')))
            with self.assertRaises(AssertionError):
                list(v.records({fx[0]: 'invalid'}))
            tape[0, 0, 6:9] = tape[0, 0, 6:9][::-1]
            with self.assertRaises(AssertionError):
                list(v.records(save()))

    def test_active_seals_required(self):
        with TemporaryDirectory() as tmp, patch.object(v, 'ROOT', Path(tmp)):
            (v.ROOT/'complete.json').write_bytes(b'{}')
            with self.assertRaises(AssertionError):
                v.verify('plan', 'wrong seal')


if __name__ == '__main__':
    unittest.main()

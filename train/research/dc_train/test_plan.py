"""Synthetic CPU tests; neither the training extension nor a simulated world is loaded."""
from collections import Counter
from itertools import chain
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import plan as p, deals as d
else:
    import plan as p, deals as d


class Planner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.manifest()
        cls.seed = 12881
        cls.rows = p.lineups(cls.seed)
        cls.maps = cls.plan['trials'][str(cls.seed)]['maps']

    def test_recipe(self):
        self.assertEqual(self.plan['per_seed'], dict(updates=10000, learner=245760000,
                                                    physical=491520000, padded=737280000))
        self.assertEqual(self.plan['environment']['BOPL_GPU_SPLIT'], '0')
        self.assertNotIn('pufferlib._C', sys.modules)
        self.assertEqual(p.pin(p.manifest()), p.pin(self.plan))
        for seed, stats in [(12881, (256, 22, 0)), (13137, (253, 26, 1))]:
            t = self.plan['trials'][str(seed)]
            self.assertEqual(t['learner_table'], dict(zip(('distinct','repeated_slot_rows',
                                                             'specialist_order_rows'), stats)))
            self.assertEqual(t['lineups_sha256'], p.sha256(p.rsp.table(p.lineups(seed))).hexdigest())
            self.assertTrue(t['final'].endswith('/train/checkpoints/policy-491520000.bin'))
        with patch.object(p, 'RESPONSE_PIN', 'stale'), self.assertRaisesRegex(ValueError, 'recipe pin'):
            p.manifest()

    def test_reject_drift(self):
        with self.assertRaises(ValueError):
            p.lineups(12882)
        for col, val, reason in [(0, 12, 'invalid'), (0, 1, 'invalid'), (1, 17, 'broad table')]:
            rows = p.lineups(self.seed)
            rows[0][col] = val
            with self.assertRaisesRegex(ValueError, reason):
                p.check_table(self.seed, rows)
        rows = p.lineups(self.seed)
        rows[0][3:] = rows[0][3:][::-1]
        with self.assertRaisesRegex(ValueError, 'ordering'):
            p.check_table(self.seed, rows)
        base = p.rsp.manifest(p.FAMILY)['trials'][str(self.seed)]
        base['argv'][base['argv'].index('--learner-delay')+1] = '9'
        with self.assertRaisesRegex(ValueError, 'arguments'):
            p.trial(self.seed, base, self.rows)

    def test_compact_slots(self):
        import native_vector as vec
        with patch.object(vec.C, 'CDLL'), patch.object(vec.counters, 'bind'):
            v = vec.NativeVector(SimpleNamespace(__file__='unused'), 192, 4, 2, 1)
        before = vec.np.zeros((192, 22), dtype=int)
        before[:, [0,1,2,3,5]] = v.expected_layout()
        self.assertEqual(v.permutation(before).reshape(192,3).tolist(),
                         [list(d.slots(i)[:3]) for i in range(192)])

    def test_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = tmp + '/draw'
            subprocess.run(['cc', '-O2', '-Itrain', '-Isim/abi', str(p.HERE/'draw.c'),
                            '-o', binary, '-lm'], check=True)
            draws = 128
            for seed in p.TABLE_PINS:
                rows = p.lineups(seed)
                args = [seed, draws, *self.maps, *chain.from_iterable(rows)]
                raw = subprocess.check_output([binary], input=' '.join(map(str, args)).encode())
                samples = struct.iter_unpack('=9I', raw)
                for i in range(192):
                    stream = d.reset_stream(seed, i, self.maps)
                    for _ in range(draws):
                        world, arena, deal, seat = next(stream)
                        r = rows[deal]
                        expected = r[3:]+r[:3] if seat else r
                        self.assertEqual(next(samples), (world, arena, seat, *expected))
                self.assertIsNone(next(samples, None))

    def sample(self, n, completed=0):
        layout, kits, pins, counts = [], [], [], Counter()
        for i in range(192):
            stream = d.reset_stream(self.seed, i, self.maps)
            next(stream)
            done = completed if i == 3 else 0
            for _ in range(done):
                counts[str(next(stream)[1])] += 1
            _, arena, deal, seat = next(stream)
            bank = i%2
            layout.append([3,2,2,1+bank,seat,bank,2+done,n*128,*d.slots(i)])
            r = self.rows[deal]
            kits.append(r[3:]+r[:3] if seat else r.copy())
            pins.append([arena,0,0,0])
        return layout, kits, pins, dict(learner_steps=n*24576, game_steps=n*49152,
                                       opponent_game_decisions=n*24576, matches=completed,
                                       map_matches=dict(counts))

    def test_initial_host_slots(self):
        v4 = p.rsp.trainer_module().layout
        self.assertEqual((v4.V4_SLOTS, v4.V4_SLOT_FEATURES, v4.V4_SLOT_ABILITY_ID), (24,18,17))
        a = d.BoundaryAudit(self.seed, self.rows, self.maps)
        layout, kits, pins, counts = self.sample(0)
        a.observe(layout, kits, pins, counts)
        host = p.rsp.trainer_module().native_selfplay.np.zeros((576,24,18), dtype='float32')
        for worker, row in enumerate(layout):
            for phys, seat in ((row[8], row[4]), (row[9+row[5]], 1-row[4])):
                for j, ability in enumerate(kits[worker]):
                    host[phys, j, [0,1,3,17]] = (1, j//3 == seat, (j%3)/2, ability)
        a.check_setup_slots(host)
        host[48,0,17] = 1  # bank 0, first active frozen row
        with self.assertRaisesRegex(ValueError, 'ownership'):
            a.check_setup_slots(host)

    def test_skipped_and_censored(self):
        a = d.BoundaryAudit(self.seed, self.rows, self.maps)
        with patch.object(d, 'ROLLOUTS', 3):
            a.observe(*self.sample(0))
            a.observe(*self.sample(1))
            a.observe(*self.sample(2, 3))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                a.finish()
            a.observe(*self.sample(3, 4))
            out = a.finish()
            self.assertEqual(sum(map(sum, out['boundary_witnessed'])), 2)
            self.assertEqual(sum(map(sum, out['reconstruction_only'])), 2)

    def test_bad_boundaries(self):
        for kind in ('seat', 'mix', 'pair', 'map', 'pin', 'slots', 'extra_reset', 'interval', 'counts'):
            with self.subTest(kind=kind):
                a = d.BoundaryAudit(self.seed, self.rows, self.maps)
                a.observe(*self.sample(0))
                lay, kits, pins, counts = self.sample(2 if kind == 'interval' else 1, 1)
                if kind == 'seat':
                    lay[0][4] ^= 1
                    kits[0] = kits[0][3:]+kits[0][:3]
                if kind == 'mix': kits[0][:3] = kits[1][:3]
                if kind == 'pair': kits[0] = kits[1]
                if kind == 'map': pins[0][0] = (pins[0][0]+1)%124
                if kind == 'pin': pins[0][3] = 1
                if kind == 'slots': lay[0][8] += 1
                if kind == 'extra_reset': lay[0][6] += 1
                if kind == 'counts': counts['map_matches'] = {}
                with self.assertRaises(ValueError):
                    a.observe(lay, kits, pins, counts)
                with self.assertRaisesRegex(ValueError, 'invalidated'):
                    a.observe(*self.sample(1))


if __name__ == '__main__':
    unittest.main()

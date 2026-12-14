"""KB11 independent assignment and single-bit release checks on invented games."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kb11 as v
from test_check_kb10 import batch


def sample(kit, t=74, buttons=15):
    tape = np.zeros((t+3, 24), np.int32)
    tape[:, 6:9] = kit
    tape[:, 22:] = 65535
    tape[t, 9:12] = 1
    tape[t, 1] = 15
    tape[t, 12+kit.index(20)] = 1
    tape[t+1, 1] = buttons
    return dict(tape=tape, ticks=len(tape)*4, outcome='a')


class Check(unittest.TestCase):
    def test_design(self):
        tasks = list(v.fixtures())
        self.assertEqual(v.sha256(v.c.canonical(tasks)).hexdigest(),
                         '49557790e41213932f665c71916399ac6915502aa18471421bcc2d3ed41abd31')
        self.assertEqual(len(tasks), 12)
        self.assertEqual(v.prior.BASE, 637000000)
        worlds = {}
        for name, pilot, rival, order, kw, _ in tasks:
            self.assertEqual((name, pilot), (f'{rival}_{order}_mixed', 'mixed'))
            self.assertEqual(kw['a_kits'], [list(v.prior.opening.ORDERS[order])]*124)
            for j, m in enumerate(v.old.maps(kw['seed_base'])):
                cell = rival, m, kw['b_kits'][j]
                self.assertEqual(worlds.setdefault(kw['seed_base']+j, cell), cell)
        self.assertEqual(len(worlds), 248)
        self.assertEqual((min(worlds), max(worlds)), (639000000, 639001123))

    def test_all_codes_and_orders(self):
        for kit in v.prior.opening.ORDERS:
            required = (2 << kit.index(20)) | (2 << kit.index(2))
            for code in range(16):
                base = sample(kit, t=0, buttons=code)
                release = deepcopy(base)
                if code & required == required:
                    release['tape'][1, 1] -= 2 << kit.index(20)
                    self.assertEqual(v.validate_pair(base, release, kit), 1)
                else:
                    self.assertEqual(v.validate_pair(base, release, kit), -1)

    def test_no_edit(self):
        kit = (20, 2, 9)
        # Earlier qualifying contest, earlier activation, multiple activations,
        # wrong or missing IDs, sampled hold, or an illegal replacement.
        for t, col, value in [(73, 12, 1), (74, 1, 3), (74, 12, 0), (74, 12, 2),
                              (74, 14, 1), (75, 8, -1), (75, 2, 1), (75, 22, 65535-(1<<13))]:
            game = sample(kit)
            game['tape'][t, col] = value
            self.assertEqual(v.validate_pair(game, game, kit), -1)
        first = sample(kit)
        first['tape'][5, 1] = 7
        first['tape'][5, 9:12] = 1
        self.assertEqual(v.validate_pair(first, first, kit), -1)
        ended = sample(kit)
        ended.update(tape=ended['tape'][:75], ticks=300)
        self.assertEqual(v.validate_pair(ended, ended, kit), -1)
        late = sample(kit, t=75)
        self.assertEqual(v.validate_pair(late, late, kit), -1)
        for change in (dict(outcome='b'), dict(ticks=311), dict(tape=sample(kit)['tape'])):
            with self.assertRaises(AssertionError):
                v.validate_pair(late, dict(late, **change), kit)

    def test_prefix_and_free_continuation(self):
        kit = (20, 2, 9)
        base = sample(kit)
        release = deepcopy(base)
        release['tape'][75, 1] = 13
        release['tape'][75, 12:22] = 2
        release['tape'][76, :6] = 1
        release['outcome'] = 'b'
        self.assertEqual(v.validate_pair(base, release, kit), 75)
        for t, col in [(74, 12), (74, 17), *((75, i) for i in (*range(12), 22, 23))]:
            bad = deepcopy(release)
            bad['tape'][t, col] ^= 1
            with self.assertRaises(AssertionError):
                v.validate_pair(base, bad, kit)
        with self.assertRaises(AssertionError):
            v.validate_pair(base, base, kit)

    def test_archive(self):
        fx = next(v.fixtures())
        data = batch()
        tape = data['tape']
        tape[0, 1, 9:12] = 1
        tape[0, 1, 13] = 1  # Rock / Meteor / Dash
        tape[1, 1, 1] = 15
        with TemporaryDirectory() as tmp, patch.object(v, 'ROOT', Path(tmp)), \
                patch.object(v, 'fixtures', lambda: iter([fx])):
            hashes = {}
            for arm in v.ARMS:
                if arm == 'release':
                    tape[1, 1, 1] = 11
                stem = fx[0]+'_'+arm
                path = v.ROOT/(stem+'.npz')
                np.savez_compressed(path, **data)
                hashes[stem] = v.c.sha(path)
            rows = list(v.records(hashes))
            self.assertEqual([x['root'] for x in rows], [-1, 1]+[-1]*246)
            self.assertEqual([x['base']['outcome'] for x in rows[:3]], ['b', 'a', 'draw'])
            with self.assertRaises(AssertionError):
                list(v.records(dict(hashes, extra='bad')))
            hashes[stem] = 'bad'
            with self.assertRaises(AssertionError):
                list(v.records(hashes))


if __name__ == '__main__':
    unittest.main()

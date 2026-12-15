"""Synthetic queries without any simulator or study artifacts."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import kb18_readiness as q
from kb18_readiness import L, torch
from test_check_kb18 import sample


def observations(kit, side, n=8):
    x = np.zeros((n, L.V4_ENTITY_OFFSET), np.float32)
    rows = x[:, L.V4_SLOT_OFFSET:].reshape(n, 24, 18)
    for j, ability in enumerate(kit):
        row = rows[:, j+side*4]
        row[:, :2] = 1
        row[:, 3] = j/2
        row[:, 17] = ability
        row[:, 4:9] = [.3+side, .5, side, side, 1-side]
        row[:, 13] = 1-side
    return x, rows


class Readiness(unittest.TestCase):
    def test_selection(self):
        for kit in q.study.metrics.ORDERS:
            tape = np.stack([sample(kit, 31, 32+i%2*117, i%16)['tape'] for i in range(248)], axis=1)
            tape[32, 0, 12:15] = 1  # current activation cannot affect selection
            tape[148, 1, 22] = 7
            tape[32, 2, 2] = 1  # no second chance
            tape[33, 3, 12+kit.index(28)] = 1
            tape[31, 4, 12+kit.index(16)] = 0
            tape[100, 5, 6] = -1
            t, code, fail = q.selection(tape, kit)
            self.assertEqual(t[:6].tolist(), [32, 149, -1, -1, -1, -1])
            self.assertEqual(np.flatnonzero(fail).tolist(), [1])
            np.testing.assert_array_equal(code[16:32], np.arange(16))

    def test_owned_only(self):
        for kit in q.study.metrics.ORDERS:
            x, a = observations(kit, 0)
            y, b = observations(kit, 1)
            b[1, 4, 17] = -1
            b[2, 6, 3] = 0
            a[3, 8] = a[3, 0]
            b[4, 5, 1] = 0
            take = np.arange(len(x)) != 5
            l, r, valid = q.swap(x, y, kit, take)
            self.assertEqual(valid.tolist(), [True, False, False, False, False, True, True, True])
            for got, ref, pos in ((l, x, 0), (r, y, 4)):
                off = L.V4_SLOT_OFFSET + (pos+kit.index(28))*18
                self.assertEqual(set(zip(*np.nonzero(got != ref))),
                                 {(lane, off+i) for lane in (0,6,7) for i in (4,6,7,13)})
            beam = 4+kit.index(28)
            b[0, beam, 5] += .25
            with self.assertRaises(AssertionError):
                q.swap(x, y, kit, take)
            b[0, beam, 7] = 0
            with self.assertRaisesRegex(ValueError, 'transition'):
                q.swap(x, y, kit, take)

    def test_adjacent_capture(self):
        times = np.array([32, 33, 50, 149, -1])
        pilot = q.Adjacent(None, None, times)

        def fake(self):
            t = self.t
            self.t += 1
            x = torch.full((5, 1), t)
            self.frames[t] = x.numpy(), x+10, x[None]+20, x+30
            return x, x[None]+40

        with patch.object(q.history.Playback, 'act', fake):
            for _ in range(150):
                pilot.act()
        self.assertTrue((pilot.seen == (times >= 0)).all())
        for side, frame in enumerate(pilot.packed):
            for i, array in enumerate(frame):
                np.testing.assert_array_equal(array.reshape(-1)[:4], times[:4]+side-1+10*i)

    def test_query(self):
        kit = (28, 14, 16)
        off = L.decoder_buttons_offset(4, 1)

        def step(obs, state):
            ready = obs[:, L.V4_SLOT_OFFSET:].reshape(8, 24, 18)[:, [0,4], 7].sum(1)
            logits = torch.zeros(8, off+16)
            logits[:, off+2] = ready + state[0, :, 0]
            return logits, state+ready[None, :, None]

        policy = SimpleNamespace(aim_fourier=4, aim_ar=1, step_raw=step)
        frames = []
        for side in range(2):
            x = observations(kit, side)[0]
            state = torch.full((1, 8, 1), 2.*side)
            frames.append((x, torch.ones((8, 277)), state, *step(torch.from_numpy(x), state)))
        times = np.array([40]*7+[-1])
        fail = np.arange(8) == 6
        prob, bad = q.query(policy, frames, kit, times, fail)
        self.assertFalse(bad.any())
        self.assertFalse(prob[6:].any())
        z = np.exp(np.arange(4))
        np.testing.assert_allclose(prob[0, :, 0], (7+z)/(15+z), atol=1e-7)
        np.testing.assert_allclose(prob[0, :, 1], (13+z)/(15+z), atol=1e-7)
        frames[1][2][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'repacked'):
            q.query(policy, frames, kit, times, fail)

    def test_summary(self):
        prob = np.zeros((7, 4, 2))
        prob[:3, :, :] = np.array([[0, .25, .5, .75], [0, .25, .5, .75], [0, .25, .75, .25]])[:, :, None]
        group = q.summarize(np.array([0, 0, 1, 1, 2, 2, 3]), np.array([1, 2, 4, 1, 3, 5, -1]),
                            np.full(7, 2), np.array([0,0,0,1,0,1,0], bool), np.array([0,0,0,0,1,1,0], bool), prob)
        self.assertEqual([group[key] for key in ('candidates','any','beam','no_ability','both_fail')], [6,4,2,2,1])
        self.assertEqual(group['missed']['n'], 1)
        values = group['analyzed']['beam_pp']
        np.testing.assert_allclose(values['D_minus_C'], [0, 196*np.sqrt(124/123*2)*.5/3])
        self.assertAlmostEqual(values['absolute_D_minus_C'][0], 100/3)
        self.assertEqual(values['timer'][0], 12.5)
        self.assertIsNone(q.effects(np.array([], int), np.zeros((0, 4)))['timer'])


if __name__ == '__main__':
    unittest.main()

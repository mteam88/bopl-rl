"""Synthetic KB18 context checks without native play or study archives."""
from types import SimpleNamespace
import unittest

import numpy as np

import kb18_context as q
from kb18_context import L, torch
from test_kb18_readiness import observations


class Context(unittest.TestCase):
    def test_cells(self):
        kit = (14, 28, 16)
        off = L.decoder_buttons_offset(4, 1)
        keep = np.arange(8) != 1

        def step(x, state):
            slots = x[:, L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(len(x), 24, 18)
            ready = (slots[:, :, 7]*(slots[:, :, 17] == 28)).sum(1)
            bits = x[:, q.ACTIONS].mean(1)+2*state[0, :, 0]+4*x[:, 0]+8*ready
            y = torch.zeros(len(x), off+16)
            y[:, off+4] = bits/4
            return y, state+bits[None, :, None]

        frames = []
        for side in range(2):
            x = np.zeros((8, L.V4_OBS_TOTAL), np.float32)
            x[:, :L.V4_ENTITY_OFFSET] = observations(kit, side)[0]
            x[:, 0] = x[:, q.ACTIONS] = side
            state = torch.full((1, 8, 1), float(side))
            frames.append((x, torch.ones((8, 277)), state, *step(torch.from_numpy(x), state)))
        policy = SimpleNamespace(step_raw=step, aim_fourier=4, aim_ar=1)
        actual = q.query(policy, frames, kit, keep)
        z = np.exp(np.arange(16)/4)
        np.testing.assert_allclose(actual[0, :, 0], (7+z)/(15+z), atol=1e-7)
        np.testing.assert_allclose(actual[0, :, 1], (13+z)/(15+z), atol=1e-7)
        self.assertFalse(actual[1].any())
        self.assertFalse(frames[0][0][:, q.ACTIONS].any())
        q.check_prob(actual, actual[:, [0,8,7,15]], keep)
        with self.assertRaises(AssertionError):
            q.check_prob(actual, actual[:, [0,7,8,15]], keep)
        frames[1][4][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'natural'):
            q.query(policy, frames, kit, keep)

    def test_display(self):
        x = np.zeros((2, L.V4_OBS_TOTAL), np.float32)
        tape = np.zeros((60, 2, 24), np.int32)
        tape[20:40, 1, 1] = 3
        tape[39, 1, 0] = 1
        prev = x[1, q.ACTIONS]
        prev[[1, 3, 4, 8, 9, 12, 15, 16, 19, 22, 23]] = 1
        q.check_actions(x, tape, np.array([-1,40]))
        prev[8] = 0
        with self.assertRaises(AssertionError):
            q.check_actions(x, tape, np.array([-1,40]))

    def test_paths(self):
        x, m, w, t = (np.arange(16) >> np.arange(4)[:, None]) & 1
        p = np.stack((x*m*w*t, 1-x*m), axis=-1)[None].astype(float)
        signed, interaction = q.decompose(p)
        np.testing.assert_allclose(signed[0, :, 0], [1/6]*3)
        np.testing.assert_allclose(signed[0, :, 1], [-.5,-.5,0])
        np.testing.assert_allclose(interaction[0, :, 0], [1/3]*3)
        np.testing.assert_allclose(interaction[0, :, 1], 0)

    def test_map_weights(self):
        x = np.arange(16) & 1
        p = np.stack((x, 1-x, x), axis=0)[:, :, None].repeat(2, axis=2)
        g = q.summarize(np.array([3, 3, 123]), p)
        self.assertEqual((g['n'], g['maps']), (3, 2))
        for key in ('beam_pp', 'any_pp'):
            v = g[key]['actions']
            np.testing.assert_allclose(v['signed'], [100/3, 196*np.sqrt(124/123*2)*2/9])
            np.testing.assert_allclose(v['absolute'], [100,0], atol=1e-12)
            np.testing.assert_allclose(v['interaction'], [0,0])


if __name__ == '__main__':
    unittest.main()

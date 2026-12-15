import unittest
from itertools import permutations

import numpy as np

import kb19_aim as q
from kb19_aim import k, torch


class Dummy:
    aim_ar, aim_blocks, aim_block_w = 1, 16, 9

    def __init__(self):
        self.w_actor_t = torch.eye(165)
        self.fourier_t = k.gpu.policy_v4.fourier_aim_matrix(4).T
        self.policy = self
        self.width = 165

    def step_raw(self, x, state):
        return x, state+1

    def act(self, obs, mask, state, *, temperature, gen):
        y = obs @ self.w_actor_t
        def sample(logits, offset):
            allowed = mask[:, offset:offset+logits.shape[1]].bool()
            return k.gpu._sample_categorical(logits, allowed, 1., gen)
        buttons = sample(y[:, 144:160], 256)
        hold = sample(y[:, 160:], 272)
        block = y[:, :144].reshape(-1, 16, 9).gather(1, buttons[:, None, None].expand(-1, 1, 9))
        aim = sample(block.squeeze(1) @ self.fourier_t, 0)
        return torch.stack((aim, buttons, hold), 1).float(), state+1


class TestAim(unittest.TestCase):
    def test_full_call(self):
        actor = Dummy()
        x, mask, state = torch.zeros(8, 165), torch.ones(8, 277), torch.zeros(1, 8, 5)
        mask[:, 20:40] = 0
        x[:, 144:160] = -1000
        x[::2, 144] = x[1::2, 145] = 1
        x[:, 0] = x[:, 9] = 60
        edit = torch.arange(8) % 3 == 0
        for bit in (2, 4, 8):
            g = torch.Generator().manual_seed(100)
            control = torch.Generator().manual_seed(100)
            base, hidden = actor.act(x, mask, state, temperature=(1.,)*3, gen=control)
            pkt, nxt, aims, p, pre = q.dual(actor, x, mask, state, g, edit, bit)
            self.assertTrue(torch.equal(pkt, base) and torch.equal(nxt, hidden))
            self.assertTrue(torch.equal(g.get_state(), control.get_state()))
            self.assertFalse(torch.equal(pre, g.get_state()))
            self.assertTrue((aims[:, 0] == 0).all() and (aims[:, 1] != 0).all())
            self.assertFalse(p[:, :, 20:40].any())

    def test_trigger(self):
        for kit in permutations((16, 28, 14)):
            roll, beam, platform = map(kit.index, (16, 28, 14))
            tape = np.zeros((150, 4, 24), np.int32)
            tape[:, :, 6:9] = kit
            tape[:, :, 22] = 65535
            tape[31, :, 1] = (2 << roll) | (2 << platform)
            tape[31, :, 9+roll] = tape[31, :, 12+roll] = tape[60:62, :, 9+beam] = 1
            tape[60, :, 1] = [1, 2 << beam, 0, 0]
            tape[60, 2, 2] = 1
            tape[59, 3, 12+platform] = 1
            times, codes, _ = q.ready.selection(tape, kit)
            np.testing.assert_array_equal(times, [60, 60, -1, -1])
            np.testing.assert_array_equal(codes, [1, 2 << beam, -1, -1])

    def test_geometry(self):
        pairs = np.array([[1, 255], [7, 7], [4, 0], [0, 3], [0, 0], [0, 0], [0, 0]])
        x = np.arange(7)
        a = q.summarize(x, x < 6, x < 5, pairs, (x < 5)*.25)
        self.assertEqual([a[s] for s in ('beam', 'changed', 'directional', 'to_neutral',
                                        'from_neutral', 'both_neutral')], [1, 3, 2, 1, 1, 1])
        np.testing.assert_allclose(a['distance_bins'], [.5, .98*np.sqrt(62/123)])
        self.assertAlmostEqual(a['changed_assigned_pp'][0], 300/7)
        self.assertAlmostEqual(a['tv_edits_pp'][0], 25)
        z = q.summarize(x, x < 1, x < 0, pairs*0, x*0.)
        self.assertIsNone(z['distance_bins'])
        self.assertIsNone(z['changed_edits_pp'])
        self.assertEqual(z['changed_assigned_pp'], [0, 0])

    def test_invalid(self):
        times, lanes = np.array([1, 1, -1]), np.array([0, 1])
        tape = np.zeros((2, 3, 24), np.int32)
        data = dict(times=times, lanes=lanes, aims=np.zeros((2, 2), np.int32),
                    prob=np.full((2, 2, 256), 1/256, np.float32),
                    rng=np.tile(torch.Generator().get_state().numpy(), (2, 1)))
        self.assertEqual(q.validate(times, lanes, tape, data)['edits'], 2)
        for field in ('prob', 'aims', 'rng'):
            broken = data[field].copy()
            broken.flat[0] += 1
            with self.assertRaises((ValueError, AssertionError, RuntimeError, SystemExit)):
                q.validate(times, lanes, tape, dict(data, **{field:broken}))


if __name__ == '__main__':
    unittest.main()

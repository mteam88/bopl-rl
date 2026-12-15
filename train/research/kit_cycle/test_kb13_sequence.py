import unittest

import numpy as np

import kb13_sequence as seq
from kb13_sequence import s, torch
from test_kb13_history import fixture


class Sequence(unittest.TestCase):
    def test_memory_and_prefix_support(self):
        class Policy:
            aim_ar, aim_fourier = 1, 4
            off = s.L.decoder_buttons_offset(4, 1)

            def initial(self, n):
                return torch.zeros(n)

            def step_raw(self, obs, carry):
                raw = torch.full((len(obs), self.off+16), -torch.inf)
                raw[:, self.off] = 0
                counter = (obs[:, s.L.V4_SLOT_OFFSET+17] == 3).float()
                raw[:, self.off+2] = counter + 2*carry + 4*obs[:, 0]
                return raw, carry + counter*obs[:, 1]

        kit = (16, 28, 14)
        def record(b):
            enemy = np.tile([3, 2, 10] if b else [7, 8, 9], (5, 1))
            tape = np.zeros((32, 5, 24), np.int32)
            tape[:, :, 6:9] = kit
            tape[31, :, 22] = 65535
            tape[31, :, 9] = 1
            tape[1, 1, 17] = 1
            tape[30, 2, 1] = 8
            frames = {}
            for t in range(32):
                obs, rows = fixture(enemy, (0, 1, 2))
                obs[:, 0] = b
                obs[:, 1] = .5 if t in (0, 30) else 0
                if t == 15 and b:
                    rows[3, 1, 17] = -1
                frames[t] = obs, torch.ones(5, 277), torch.full((5,), float(b)), None
            return tape, frames, np.arange(5), enemy
        result = seq.query(Policy(), [record(0), record(1)], kit)
        np.testing.assert_array_equal(result['ready'], [1, 1, 0, 0, 1])
        np.testing.assert_array_equal(result['quiet'], [1, 0, 0, 0, 1])
        expected = torch.sigmoid(torch.arange(8).float()).numpy()
        np.testing.assert_allclose(result['probs'][[0, 1, 4]], np.tile(expected, (3, 1)), atol=1e-7)
        self.assertFalse(result['probs'][[2, 3]].any())

    def test_past_present(self):
        cols = np.arange(8)
        c, h, b = cols%2, (cols//2)%2, cols//4
        p = (c+2*h+4*b+3*h*c+2*b*c)/16
        changes = seq.contrasts(p[None, :])
        expected = dict(natural=12, fixed=3.5, joint=7, joint_random=6, joint_counter=8,
                        earlier=3.5, remainder=5, interaction=3)
        self.assertEqual({key: 16*v.item() for key, v in changes.items()}, expected)


if __name__ == '__main__':
    unittest.main()

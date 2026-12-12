"""Synthetic observations only; no simulator or game launch."""
from types import SimpleNamespace as NS
import unittest

import numpy as np
if __package__:
    from . import probe as p
else:
    import probe as p


class Net:
    def __init__(self, buttons):
        self.buttons = buttons
        self.state = np.zeros(2, np.float32)
        self.seen = []

    def step(self, obs):
        assert obs.shape == (1, 4836) and not obs[0, p.TRUTH].any() and obs[0, -1] == 7
        prev = obs[0, p.layout.V4_PREVIOUS_OFFSET+3:][:4] @ [1, 2, 4, 8]
        self.seen.append(int(prev))
        self.state += (self.buttons, prev)

    def game_logits(self, combo):
        # Different choices even when buttons are latched. Aim uses the sampled combo.
        x = np.full((1, 277), -1000, np.float32)
        x[0, combo*10+self.buttons] = x[0, 256+self.buttons] = 0
        x[0, 272+(2 if len(self.seen) == 150 else 0)] = 0
        return x


class Tape:
    def __init__(self, stop):
        self.stop = stop
        self.state = NS(header=NS(episode_ticks=0, flags=4), players=[NS(flags=0), NS(flags=2)])
        self.rows = np.zeros((2, 4836), np.float32)
        self.rows[:, p.TRUTH] = np.nan
        self.rows[:, -1] = 7
        self.mask = np.ones((2, 277), np.uint8)
        self.telemetry = np.zeros(2, np.uint32)
        self.ended = False
        self.observation_overflow = 0
        self.applied = []

    def step(self, actions):
        self.applied.append(actions.astype(int).tolist())
        h = self.state.header
        h.episode_ticks = min(self.stop, h.episode_ticks+4)
        if h.episode_ticks == self.stop:
            h.flags = 5
            self.ended = True
            return
        self.rows[:, 2] = h.episode_ticks/p.LIMIT
        self.mask.fill(1)
        # Forced 4-decision hold on decision 149. Model this independently of Tail.
        left = max(0, 153-len(self.applied)) if len(self.applied) >= 150 else 0
        for i, (_, b, _) in enumerate(self.applied[-1]):
            bits = [(b >> k) & 1 for k in range(4)]
            j = p.layout.V4_PREVIOUS_OFFSET
            tail = self.rows[i, j:j+12]
            tail[3:8] = bits + [left/16]
            tail[8:12] = np.minimum(1., (tail[8:12]+1/16)*bits)
            if left:
                self.mask[i, 256:] = 0
                self.mask[i, 256+b] = self.mask[i, 272] = 1


def run(arm, stop, side=0):
    tape, nets = Tape(stop), [Net(2), Net(4), Net(8)]
    row = p.leg(tape, nets, side, 123, arm, lambda: None, lambda s: s.header.episode_ticks.to_bytes(4, 'little'))
    return row, tape.applied, nets


class ProbeTest(unittest.TestCase):
    def test_draws(self):
        # First three SplitMix64 reference words with zero seed.
        for j, w in enumerate((0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x06c45d188009454f)):
            self.assertEqual(p.uniform(j*p.GAMMA), (w >> 11)/(1 << 53))
        # 3/4 - 2^-53; +0.5 as in K1 rounds to 3/4 and would choose bin 3.
        self.assertEqual(p.head(np.zeros(4, np.float32), np.ones(4), 0xe8739d710ff6c50f), 2)
        with self.assertRaises(ValueError):
            p.head(np.zeros(4, np.float32), np.zeros(4), 0)

    def test_crossing_hold_both_seats(self):
        for side in (0, 1):
            group = {}
            for arm in p.ARMS:
                group[arm], actions, (b, r, rival) = run(arm, 618, side)
                early, late = [{'B': 2, 'R': 4}[k] for k in arm]
                self.assertEqual(actions[149][side], [early*10+early, early, 2])
                self.assertEqual(actions[150][side], [early*10+late, early, 0])
                self.assertEqual(actions[153][side], [late*10+late, late, 0])
                self.assertEqual(b.seen, r.seen)
                self.assertEqual(r.seen, [0]+[early]*153+[late])
                self.assertEqual(rival.seen, [0]+[8]*154)
                self.assertEqual(group[arm]['score'], side)
            p.validate(group)
            group['RB']['boundary'] = 'bad'
            with self.assertRaises(AssertionError):
                p.validate(group)

    def test_terminal_no_censoring(self):
        for stop in (1, 599, 600, 601):
            group = {a: run(a, stop)[0] for a in p.ARMS}
            p.validate(group)
            self.assertEqual(group['BR']['boundary'] is None, stop <= p.CUT)
            if stop <= p.CUT:
                group['BR']['score'] = 1
                with self.assertRaises(AssertionError):
                    p.validate(group)

    def test_latch_corruption(self):
        tail = p.Tail()
        tail.apply((1, 4, 2))
        with self.assertRaises(AssertionError):
            tail.check(np.zeros(4836), np.ones(277))


if __name__ == '__main__':
    unittest.main()

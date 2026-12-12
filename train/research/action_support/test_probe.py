"""Independent tick-grid reference: carry residual lock state, not jump edges."""
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from probe import build, mode_error, np, possible, project, tap_certain


def reference(buttons, masks, flags):
    @lru_cache(None)
    def visit(t, current, left):
        if t >= len(masks):
            return 0
        def pay(b):
            return sum(int(v) != b for v in buttons[4*t:4*t+4])
        if left:
            return pay(current)+visit(t+1, current, left-1)
        costs = []
        for b in range(16):
            if flags & 1 and (b >> 1).bit_count() > 1:
                continue
            if not flags & 4 and current & b & int(masks[t]):
                continue
            for length in ((1,) if flags & 4 else (1,2,4,8,16)):
                costs.append(pay(b)+visit(t+1, b, length-1))
        return min(costs)
    return visit(0,0,0)


def intervals(masks, bit):
    # Enumerate complete isolated strings of presses ending in observed release.
    result = set()
    def extend(i, t, remaining):
        if t >= len(masks):
            return
        if remaining:
            extend(i,t+1,remaining-1)
        else:
            if i != t:
                result.add((4*i,4*t))
                if masks[t] & bit:
                    return
            for length in [1,2,4,8,16]:
                extend(i,t+1,length-1)
    for i in range(len(masks)):
        extend(i,i,0)
    return result


class TestSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.lib = build(Path(cls.temp.name))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check(self, buttons, masks):
        b = np.asarray(buttons,np.uint16)
        m = np.asarray(masks,np.uint8)
        for f in [0,1,4,5]:
            value, _ = project(self.lib,b,m,f)
            self.assertEqual(value, reference(b,m,f))
        for r in (2,4):
            self.assertEqual(mode_error(b,r), sum(min(np.sum(b[i:i+r]!=x) for x in set(b[i:i+r]))
                                                   for i in range(0,len(b),r)))

    def test_random(self):
        rng = np.random.default_rng(182387)
        for _ in range(90):
            n = int(rng.integers(1,34))
            self.check(rng.integers(16,size=n), 2*rng.integers(8,size=(n+3)//4))

    def test_latches(self):
        for seq in [[2]*15+[0], [2]*9, [2,3,3,0], [6,6,4,0], [2,3,4,5,6,1], [15,0,15]]:
            for masks in [[14]*len(seq), [2,0,4,0]*len(seq)]:
                self.check(np.repeat(seq,4)[:-3],masks[:len(seq)])
        # 9 blocks with no visible release: 16 is legal. Changing jump during
        # a 2-block Bow run is forbidden unless the Bow mask goes away.
        for seq, masks, want in [([2]*9,[2]*9,0), ([2,3,0],[2,2,2],4), ([2,3,0],[2,0,2],0)]:
            self.assertEqual(project(self.lib,np.repeat(seq,4),np.uint8(masks),0)[0],want)

    def test_edges(self):
        for bits in product((0,4),repeat=6):
            masks = np.uint8(bits)
            allowed = intervals(masks,4)
            for a in range(24):
                for b in range(a+1,24):
                    self.assertEqual(possible(a,b,4,masks),
                                     any(abs(a-i)<=2 and abs(b-j)<=2 for i,j in allowed))
        self.assertFalse(possible(0,64,2,np.full(16,2)))
        self.assertTrue(possible(0,64,2,np.full(17,2)))
        self.assertFalse(possible(0,36,2,np.full(17,2)))

    def test_sampler(self):
        self.assertTrue(tap_certain([0,-50,-50,-50,-50]))
        self.assertFalse(tap_certain([0,-25,-50,-50,-50]))
        self.assertFalse(tap_certain([-50,0,-50,-50,-50]))


if __name__ == '__main__':
    unittest.main()

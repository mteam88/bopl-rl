"""Apply one pre-triggered rank_next intervention. Caller owns the gate and live game."""
import ctypes as C
import operator

import numpy as np
from environment import LIB

THRESHOLD = -0.10971687138080596


def decision_key(seed, decision, side):
    seed, decision, side = map(operator.index, (seed, decision, side))
    if not (0 <= seed < 2**32 and 0 <= decision < 2**24 and side in (0, 1)):
        raise ValueError('invalid fixture seed, decision or side')
    return (seed << 32) | (decision << 8) | (side << 6)


Ptr = np.ctypeslib.ndpointer
LIB.gate_proposals.argtypes = [C.c_void_p, C.c_int, C.c_uint64, C.c_int, Ptr(np.int32, shape=(19, 3), flags='C')]
LIB.gate_proposals.restype = C.c_int
LIB.gate_rank.argtypes = [C.c_void_p, C.c_int, C.c_uint64, Ptr(np.int32, shape=(4, 3), flags='C'),
                          Ptr(np.float64, shape=(4,), flags='C'), C.POINTER(C.c_long)]
LIB.gate_rank.restype = C.c_int


class Gate:
    def __init__(self, handle, arm):
        if arm not in ('N', 'D'):
            raise ValueError('expected N or D')
        self.handle = handle
        self.diverse = arm == 'D'
        self.terminals = self.overflows = 0
        self._rows = np.empty((19, 3), np.int32)
        self._scores = np.empty(4, np.float64)

    def _rank(self, side, menu, seed):
        overflow = C.c_long()
        rc = LIB.gate_rank(self.handle.ptr, side, seed + 2, np.ascontiguousarray(menu, dtype=np.int32),
                           self._scores, C.byref(overflow))
        if rc < 0:
            raise RuntimeError(f'gate_rank: {rc}, decision key {seed}')
        self.terminals += rc
        self.overflows += overflow.value
        return int(self._scores.argmax()), self._scores.tolist()

    def choose(self, side, raw, seed):
        """Call only after raw = handle.act(side); seed = decision_key(fixture_seed, i, side).

        The three raw scalars are the candidate's own action. Never supply the
        joint action. Return (chosen, index, scores, menu), all JSON-native.
        """
        seed = operator.index(seed)
        if side not in (0, 1) or not 0 <= seed < 2**64 or seed & 255 != side << 6:
            raise ValueError('invalid decision key or side')
        a, b, h = map(operator.index, raw)
        if not (0 <= a < 256 and 0 <= b < 16 and 0 <= h < 5):
            raise ValueError('raw action out of range')
        n = LIB.gate_proposals(self.handle.ptr, side, seed + 1, self.diverse, self._rows)
        if not 0 <= n <= 3:
            raise RuntimeError(f'gate_proposals: {n}, decision key {seed}')
        menu = [[a, b, h]]
        if b >> 1 and self.handle.env.mask[side, 256]:
            menu.append([a, 0, 0])
        priority = []
        if n:
            shuffle = np.random.default_rng([seed >> 32, (seed >> 8) & 0xffffff, int(side), 104])
            priority = shuffle.permutation(np.arange(16, 16+n)).tolist()
        for i in priority + list(range(16)):
            row = self._rows[i].tolist()
            if row not in menu:
                menu.append(row)
            if len(menu) == 4:
                break
        if len(menu) != 4:
            raise RuntimeError('could not fill distinct menu')
        index, scores = self._rank(side, menu, seed)
        return menu[index], index, scores, menu

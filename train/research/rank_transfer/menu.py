"""Pure X01 sampler. Does not import the simulator, teacher, policy or world."""
import ctypes as C
import operator

import numpy as np


def _uint(x):
    x = operator.index(x)
    if not 0 <= x < 2**64:
        raise ValueError('expected uint64')
    return x


def _inputs(row, mask):
    row, mask = np.asarray(row), np.asarray(mask)
    if row.shape not in ((165,), (166,)) or row.dtype != np.float32:
        raise ValueError('expected one float32 K4 AR actor row with optional last value')
    if mask.shape != (277,) or mask.dtype not in (np.uint8, np.bool_):
        raise ValueError('expected one 277-element uint8 or boolean mask')
    return np.ascontiguousarray(row[:165]), np.ascontiguousarray(mask, np.uint8)


class Menu:
    def __init__(self, lib):
        def ptr(dtype, shape):
            return np.ctypeslib.ndpointer(dtype=dtype, shape=shape, flags='C')
        args = [ptr(np.float32, (165,)), ptr(np.uint8, (277,))]
        self._raw = lib.x01_raw
        self._raw.argtypes = [*args, C.POINTER(C.c_uint64), ptr(np.int32, (3,))]
        self._raw.restype = C.c_int
        self._menu = lib.x01_menu
        self._menu.argtypes = [*args, ptr(np.int32, (3,)), C.c_uint64, ptr(np.int32, (4,3)), ptr(np.float32, (4,3))]
        self._menu.restype = C.c_int

    def raw(self, row, mask, rng):
        """Return (raw int32[3], next uint64 RNG state) after exactly three draws."""
        state = C.c_uint64(_uint(rng))
        out = np.empty(3, np.int32)
        rc = self._raw(*_inputs(row, mask), C.byref(state), out)
        if rc:
            raise ValueError(f'x01_raw: {rc}')
        return out, state.value

    def build(self, row, mask, raw, key):
        """Ordered int32[4,3] menu, float32[4,3] policy log P(aim|buttons), log P(buttons), log P(hold)."""
        triple = tuple(map(operator.index, raw))
        if len(triple) != 3 or any(not 0 <= x < n for x,n in zip(triple, (256,16,5))):
            raise ValueError('expected one integral raw tuple in range')
        out, logp = np.empty((4,3), np.int32), np.empty((4,3), np.float32)
        rc = self._menu(*_inputs(row, mask), np.asarray(triple, np.int32), _uint(key), out, logp)
        if rc:
            raise ValueError(f'x01_menu: {rc}')
        return out, logp

"""Offline one-decision branch. Import learn_audit.sample before the first call."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Branch:
    rewards: np.ndarray
    done: bool
    ticks: int  # elapsed, not episode time
    rows: np.ndarray
    mask: np.ndarray
    telemetry: np.ndarray
    bonus: np.ndarray
    timeout: bool
    overflow: int  # increment for this decision


@lru_cache(maxsize=1)
def _binding():
    # Resolve only the library that opened the live handle. Never load a second
    # evaluator on an opaque pointer created by the ordinary research binary.
    import environment as e
    if not hasattr(e.LIB, 'delta_fork_step'):
        raise RuntimeError('Set BOPL_RESEARCH_LIBRARY to the private fork build before importing environment')
    step = e.LIB.delta_fork_step
    def array(dtype, width):
        return np.ctypeslib.ndpointer(dtype=dtype, shape=(2, width), flags='C_CONTIGUOUS')
    step.argtypes = [C.c_void_p, array(np.int32, e.NUM_ATNS), array(np.float32, e.OBS_STRIDE),
                     array(np.uint8, e.layout.LOGITS), array(np.float32, len(e.FIELDS)),
                     np.ctypeslib.ndpointer(dtype=np.float64, shape=(2,), flags='C_CONTIGUOUS'),
                     np.ctypeslib.ndpointer(dtype=np.int32, shape=(4,), flags='C_CONTIGUOUS')]
    step.restype = C.c_int
    cols = [e.FIELDS.index('reward_'+k) for k in ('outcome', 'kills', 'deaths')]
    return e, step, cols


def fork_step(env, actions):
    """Evaluate one legal joint packet on a private copy of a sample.collect env.

    Call before env.step. On done (including timeout) do not bootstrap or use
    the output mask. The caller owns the recurrent state and sampling stream.
    """
    e, step, cols = _binding()
    if not isinstance(env, e.Environment) or not env.handle:
        raise ValueError('Expected an open environment.Environment')
    packet = np.asarray(actions)
    if (packet.shape != (2, e.NUM_ATNS) or packet.dtype.kind not in 'iuf' or
            not np.all((packet >= 0) & (packet < e.ACTION_SIZES)) or
            (packet.dtype.kind == 'f' and not np.all(packet == np.floor(packet)))):
        raise ValueError('Expected two in-range integer (aim, buttons, hold) triples')
    packet = np.ascontiguousarray(packet, dtype=np.int32)
    rows = np.empty((2, e.OBS_STRIDE), np.float32)
    mask = np.empty((2, e.layout.LOGITS), np.uint8)
    telemetry = np.empty((2, len(e.FIELDS)), np.float32)
    bonus = np.empty(2, np.float64)
    meta = np.empty(4, np.int32)
    code = step(env.handle, packet, rows, mask, telemetry, bonus, meta)
    if code == -3:
        raise ValueError('Joint packet violates the source mask')
    if code:
        raise RuntimeError({-1: 'Need a dense, closed-decision D0 V4 1v1 with one measured style term',
                            -2: 'Invalid or terminal source', -4: 'Fork allocation failed',
                            -5: 'Native world cannot fork', -6: 'Invalid fork step or missing event support'}
                           .get(code, f'Unexpected fork error {code}'))
    rewards = telemetry[:, cols].sum(1) + bonus  # same rounding/order as learn_audit.sample
    if not (np.isfinite(rewards).all() and np.isfinite(rows).all() and np.isfinite(telemetry).all()):
        raise RuntimeError('Non-finite branch result')
    return Branch(rewards, bool(meta[0]), int(meta[1]), rows, mask, telemetry, bonus,
                  bool(meta[2]), int(meta[3]))

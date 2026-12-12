"""Caller loads native_policy with library=the private X01 build. No world imports."""
import ctypes as C

import numpy as np

THRESHOLD = -0.10971687138080596


class Proxy:
    def __init__(self, policy):
        shape = policy.v4_shape or {}
        if policy.hidden != 512 or not shape.get('belief_aux') or not shape.get('critic_privileged'):
            raise ValueError('expected a 512-wide belief + privileged value checkpoint')
        self.calls = 0
        self.policy = policy
        self.context = policy._context(1)
        self.state_shape = (policy.num_layers, 512)
        self._step = policy.lib.x01_step
        array = np.ctypeslib.ndpointer(np.float32, flags='C')
        self._step.argtypes = [C.c_void_p] + [array]*6
        self._step.restype = C.c_int

    def initial(self):
        return np.zeros(self.state_shape, np.float32)

    def outputs(self):
        return tuple(np.empty(s, np.float32) for s in (self.policy.width+1, self.state_shape, 512, 48))

    def step(self, obs, state):
        """One seat, one forward. Returns (row including proxy value, next_state, y, belief)."""
        obs = np.ascontiguousarray(obs, dtype=np.float32)
        state = np.ascontiguousarray(state, dtype=np.float32)
        if obs.shape != (self.policy.obs_size,) or state.shape != self.state_shape:
            raise ValueError('expected one complete observation and one seat state')
        out = self.outputs()
        if self._step(self.context.handle, obs, state, *out):
            raise ValueError('unsupported X01 policy')
        if not all(np.isfinite(v).all() for v in out):
            raise FloatingPointError('nonfinite X01 output')
        self.calls += 1
        return out

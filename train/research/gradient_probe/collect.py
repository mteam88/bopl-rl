"""Re-run the two mature streams unmodified; tap native FFN and rollout rows."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

if not __debug__ or any(k.startswith('BOPL') for k in os.environ):
    raise RuntimeError('Require assertions and no inherited BOPL overrides')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from train.research.learn_audit import sample as s
import layout
import numpy as np

A = s.ART
OUT = A/'gradient_probe'
PARENT = A/'v5_h512_142b/v5-142b-ema.bin'
SEEDS = (48801, 48802)
N = 49152


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    for d in [ROOT, A, OUT, A/'horizon01', A/'teacher_screen01', A/'defense01']:
        if (d/'PAUSE').exists():
            raise RuntimeError(f'PAUSE at {d}')


def trace(seed):
    check()
    src, = [r for r in json.loads((HERE.parent/'reward_geometry/result.json').read_bytes())['streams']
            if r['cache']['path'] == f'learn_audit/mature{seed}.npz']
    for k in ('cache', 'sidecar'):
        assert sha(A/src[k]['path']) == src[k]['sha256']
    assert sha(PARENT) == src['weights_sha256']
    p, meta = s.native_policy.load(PARENT, library=OUT/'tap.so')
    arr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    tap = p.lib.gp_read
    tap.argtypes = [C.c_void_p, arr, arr]
    tap.restype = C.c_int
    sizes = dict(h=512, y=512, priv=48, raw=166, mask=277, actions=3)
    buf = {k:np.empty((N, 2, w), np.float32) for k,w in sizes.items()}
    t = 0
    assert layout.V4_PRIVILEGED_OFFSET == 4764 and p.actflags == 0

    class Player(s.native_policy.Stepper):
        def step(self, observations):
            if t % 512 == 0:
                check()
            raw = super().step(observations)
            assert tap(self.handle, buf['h'][t], buf['y'][t]) == 0
            buf['priv'][t] = self.obs[:,4764:4812]
            buf['raw'][t] = raw
            return raw

    class World(s.Environment):
        def step(self, actions):
            nonlocal t
            buf['mask'][t] = self.mask
            buf['actions'][t] = actions
            super().step(actions)
            t += 1

    with patch.object(s.native_policy, 'load', return_value=(p,meta)), \
         patch.object(s.native_policy, 'Stepper', Player), patch.object(s, 'Environment', World):
        got = s.collect(PARENT, seed, N//64)
    assert t == N
    with np.load(A/src['cache']['path'], allow_pickle=False) as old:
        for k in old.files:
            np.testing.assert_array_equal(got[k], old[k][:N] if old[k].ndim else old[k], err_msg=k)
    np.testing.assert_array_equal(got['values'], buf['raw'][:,:,-1])
    assert all(np.isfinite(x).all() for x in buf.values())
    dest = OUT/f'{seed}.npz'
    with dest.open('xb') as f:
        np.savez(f, **buf, **got)
    print(seed, t, sha(dest), flush=True)


if __name__ == '__main__':
    check()
    s.configure(OUT/'logs', A/'libbopl_sim.so')
    for seed in SEEDS:
        trace(seed)

"""Annotate two existing trajectories; no alternative actions or score queries."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT/'native/artifacts/rl'
PARENT = A/'v5_h512_142b/v5-142b-ema.bin'
TAPS = {48801:'1ec87dd688fa6d6efd251415b7c7edd43332d700bcedbd10d01a715ab3541f4f',
        48802:'e9722d86c4b88ad5c8f0a3c30ffb3f4c0d20dfb88f0632ebba3abd8413c05ae0'}
N = 49152


def guard():
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('require -B without -O')
    assert os.sched_getaffinity(0) == {8} and os.nice(0) >= 19
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS','PYTHONNOUSERSITE'))
    for d in (ROOT, HERE, HERE.parent, A, *A.glob('*/')):
        assert not (d/'PAUSE').exists(), d
    with open('/proc/meminfo') as f:
        assert next(int(r.split()[1]) for r in f if r.startswith('MemAvailable:')) > 6*1024**2
    st = os.statvfs(ROOT)
    assert st.f_bavail*st.f_frsize > 28*1024**3


def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def pins():
    base = {PARENT:'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e',
            Path(str(PARENT)+'.json'):'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f',
            A/'libbopl_research.so':'99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00',
            A/'libbopl_sim.so':'26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a',
            A/'gradient_probe/tap.so':'8ee7ea569f3ed1267afcba35a831c8341cf7b4bcf51d3cc54b3dcb164a884388'}
    for path, expected in base.items():
        assert sha(path) == expected, path
    return {str(p.relative_to(ROOT)):v for p,v in base.items()}


def trace(s, seed, dest):
    import layout
    guard()
    path = A/f'gradient_probe/{seed}.npz'
    assert sha(path)==TAPS[seed]
    with np.load(path,allow_pickle=False) as z:
        tape = {k:z[k] for k in z.files}
    assert str(tape['checkpoint'])==sha(PARENT) and int(tape['seed'])==seed
    policy,meta = s.native_policy.load(PARENT,library=A/'gradient_probe/tap.so')
    assert policy.actflags == 0 and policy.v4_shape['ablate']==112
    assert tuple(s.FIELDS[:3])==('dash_activations','bow_activations','platform_activations')
    tap = policy.lib.gp_read
    arr = np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    tap.argtypes = [C.c_void_p,arr,arr]
    tap.restype = C.c_int
    h,y = (np.empty((2,512),np.float32) for _ in range(2))
    slots = np.empty((N,2,3,18),np.float32)
    casts = np.empty((N,2,3),np.float32)
    i = 0

    class Player(s.native_policy.Stepper):
        def step(self, obs):
            if not i%1024:
                guard()
            raw = super().step(obs)
            assert tap(self.handle,h,y)==0
            for k,data in (('h',h),('y',y),('raw',raw),('priv',self.obs[:,4764:4812])):
                assert np.array_equal(data,tape[k][i]), (seed,i,k)
            j = layout.V4_SLOT_OFFSET
            slots[i] = self.obs[:,j:j+54].reshape(2,3,18)
            return raw

    class World(s.Environment):
        def step(self, actions):
            nonlocal i
            assert np.array_equal(actions,tape['actions'][i]) and np.array_equal(self.mask,tape['mask'][i]), (seed,i)
            super().step(actions)
            casts[i] = self.telemetry[:,:3]
            i += 1

    with patch.object(s.native_policy,'load',return_value=(policy,meta)), patch.object(s.native_policy,'Stepper',Player), patch.object(s,'Environment',World):
        got = s.collect(PARENT,seed,N//64)
    assert i==N and set(got)==set(tape)-{'raw','h','y','priv','actions','mask'}
    for k in got:
        np.testing.assert_array_equal(got[k],tape[k],err_msg=k)
    assert np.isfinite(slots).all() and (casts>=0).all() and np.array_equal(casts,casts.astype(int))
    assert np.isin(slots[:,:,:,[0,1,6,7]],(0,1)).all()
    own = slots[:,:,:,1].astype(bool)
    assert np.array_equal(2*slots[:,:,:,3][own],np.broadcast_to(np.arange(3),own.shape)[own])
    ready = own & slots[:,:,:,7].astype(bool)
    out = dest/f'{seed}.npz'
    with out.open('xb') as f:
        np.savez(f,ready=ready,own=own,casts=casts.astype(np.int32),tap=TAPS[seed])
    return sha(out)


if __name__=='__main__':
    guard()
    assert not any(k.startswith('BOPL') for k in os.environ)
    dest = Path(sys.argv[1]).resolve()
    dest.mkdir()
    info = pins()
    sys.path.insert(0,str(ROOT))
    from train.research.learn_audit import sample
    sample.configure(dest/'logs',A/'libbopl_sim.so')
    files = [Path(__file__),HERE/'PROTOCOL.md',Path(sample.__file__),ROOT/'eval/environment.py',ROOT/'eval/native_policy.py',ROOT/'eval/layout.py']
    src = {str(p.relative_to(ROOT)):sha(p) for p in files}
    labels = {seed:trace(sample,seed,dest) for seed in TAPS}
    assert info==pins() and src=={str(p.relative_to(ROOT)):sha(p) for p in files}
    with (dest/'receipt.json').open('x') as f:
        json.dump(dict(labels=labels,sources=src,inputs=info,taps=TAPS),f,indent=2,sort_keys=True)
    print(sha(dest/'receipt.json'))

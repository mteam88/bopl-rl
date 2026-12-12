"""Optional local ABI preflight only. No Environment instance or world is created."""
import os
import time

import numpy as np
if __package__:
    from . import probe as p
else:
    import probe as p


def guard():
    assert os.sched_getaffinity(0) == {5} and os.nice(0) == 19
    assert len(os.listdir('/proc/self/task')) == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k+'_NUM_THREADS'] == '1' for k in ('OPENBLAS', 'MKL', 'OMP', 'RAYON', 'NUMEXPR'))


def main():
    assert callable(p.setup(p.HERE, guard))  # checks the pins; never call the returned function
    import native_policy as native
    for name, path in {0: p.BASE, **p.RESPONDERS}.items():
        guard()
        rng = np.random.default_rng(174021)
        slow = native.load(path, library=p.SHIM)[0]
        fast = native.load(path, library=p.SHIM)[0].use_fast_path(value=False)
        a, b = native.Stepper(slow), native.Stepper(fast)
        elapsed = [0., 0.]
        for i in range(24):
            x = rng.uniform(-1, 1, slow.obs_size).astype(np.float32)
            x[p.TRUTH] = 0
            for lo, hi, width in ((492, 684, 32), (684, 1116, 18), (1116, 3420, 48), (3420, 4764, 42)):
                rows = x[lo:hi].reshape(-1, width)
                rows[:, 0] = rng.integers(0, 2, len(rows))
                if width in (18, 48):
                    rows[:, -1] = rng.integers(1, 39, len(rows))
            mask = np.ones(277, np.uint8)
            if i % 3 == 1:
                mask[256:] = 0
                mask[256+i%16] = mask[272] = 1
            packets = []
            for j, net in enumerate((a, b)):
                start = time.process_time()
                packets.append(p.decision(net, x, mask, (73 + i*3*p.GAMMA) & p.WORD))
                elapsed[j] += time.process_time()-start
            assert packets[0] == packets[1]
            for left, right in ((a.state, b.state), (a.rows[0, :165], b.rows[0, :165]), (a.logits, b.logits)):
                assert left.tobytes() == right.tobytes()
        print(name or 'B', '24/24 synthetic rows bitwise; CPU ms/row default vs fast',
              *(round(t*1000/24, 3) for t in elapsed))
    guard()


if __name__ == '__main__':
    main()

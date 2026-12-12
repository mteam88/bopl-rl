"""Mx01 deterministic reset audit. No policy, active jobs or game results."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from mirror_train import deals

SEEDS = (14017, 14273)
N = 4096
MAPS = sorted(json.loads((ROOT/'native/data/map-sets.json').read_text())['training-111'])
assert len(set(MAPS)) == len(MAPS) == 111


def draw(binary, seed, arm):
    args = [seed, N, 500000 if arm == 'mirror' else 0, *MAPS]
    data = subprocess.check_output([binary], cwd=binary.parent, input=' '.join(map(str,args)).encode())
    rows = np.frombuffer(data, dtype=np.uint32).reshape(128,N,9).transpose(1,0,2)
    expected = deals.stream(seed, arm, MAPS, N)
    assert np.array_equal(rows[:,:,1:], expected[:,:,:8])
    word = rows[:,:,0].copy()
    assert np.array_equal(np.array(MAPS)[deals.shift(word) % 111], rows[:,:,1])
    deals.shift(word)
    force = (word % 1_000_000 < 500000) & (arm == 'mirror')
    assert np.array_equal(force, expected[:,:,8])
    return rows, force, word


def band(force, index):
    """Range of forced-copy shares and largest absolute binomial residual, descriptive."""
    k = index.ravel().astype(np.int64)
    n = np.bincount(k)
    copies = np.bincount(k[force.ravel()], minlength=len(n))
    mask = n > 0
    share = copies[mask] / n[mask]
    return dict(groups=int(mask.sum()), smallest=int(n[mask].min()), low=float(share.min()),
                high=float(share.max()), max_abs_z=float((abs(share-.5)*2*np.sqrt(n[mask])).max()))


def drift(a, b):
    # Total variation between univariate empirical distributions, by reset.
    assert a.size == b.size
    return float(abs(np.bincount(a.ravel(),minlength=124) -
                     np.bincount(b.ravel(),minlength=124)).sum() / (2*a.size))


def audit(binary, seed):
    a, _, _ = draw(binary, seed, 'ordinary')
    b, force, word = draw(binary, seed, 'mirror')
    assert np.array_equal(a[:,:,2],b[:,:,2])
    assert np.array_equal(a[0,:,:2], b[0,:,:2])
    common, ia, ib = np.intersect1d(a[:,:,0], b[:,:,0], return_indices=True)
    aa, bb = a.reshape(-1,9)[ia], b.reshape(-1,9)[ib]
    # The extra mixture draw shifts the first kit one slot down the shared stream.
    assert np.array_equal(aa[:,4:7], bb[:,3:6])
    assert np.array_equal(aa[:,1], bb[:,1]) and np.array_equal(ia%128, ib%128)
    odd = np.arange(1,128,2)
    worker = np.broadcast_to(np.arange(128),force.shape)
    bank = (worker[:,odd]//2)%4
    side = b[:,odd,2]
    # Rust Random::new warms once, fix_range(0,1) consumes two words per
    # platform, first for the width-1 integer and second for the fraction.
    # Equal-width bins of this raw word are NOT exact engine tick buckets.
    return side.copy(), dict(draws=int(force.size), native_sha256={arm:sha256(x.tobytes()).hexdigest()
                    for arm,x in [('ordinary',a), ('mirror',b)]},
                ordinary_ordered_matches=int((a[:,:,3:6]==a[:,:,6:]).all(2).sum()),
                mirror_ordered_matches=int((b[:,:,3:6]==b[:,:,6:]).all(2).sum()),
                common_worlds_any_index=int(common.size), same_index_worlds=int((a[:,:,0]==b[:,:,0]).sum()),
                same_index_maps=int((a[:,:,1]==b[:,:,1]).sum()),
                forced=int(force.sum()), self_forced=int(force[:,::2].sum()), bank_forced=int(force[:,1::2].sum()),
                bank_by_learner_seat={str(s):dict(forced=int(force[:,odd][side==s].sum()),
                                                 total=int((side==s).sum())) for s in (0,1)},
                arm_drift={"map":drift(a[:,:,1],b[:,:,1]),
                         **{f'p{i//3}_slot{i%3}':drift(a[:,:,3+i],b[:,:,3+i]) for i in range(6)}},
                mirrored_by=dict(map=band(force,b[:,:,1]), worker=band(force,worker),
                     bank_side=band(force[:,odd],2*bank+side), world_low8=band(force,b[:,:,0]&255),
                     first_intro_word_bin=band(force,(word.astype(np.uint64)*18)>>32),
                     **{f'p0_slot{i}':band(force,b[:,:,3+i]) for i in range(3)}))


def overlaps():
    # Xorshift is invertible. Two streams sharing any state in this prefix
    # implies one stream visited the other's initial state within the bound.
    index = np.arange(128, dtype=np.uint32)
    init = np.hstack([((index^s)*747796405+2891336453) for s in SEEDS])
    assert init.all() and len(np.unique(init)) == 256
    current = init.copy()
    batch = np.empty((1024,256), dtype=np.uint32)
    for _ in range(9*N//len(batch)):
        for row in batch:
            row[:] = deals.shift(current)
        assert not np.isin(batch, init, kind='sort').any()
    return 9*N


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    with TemporaryDirectory(dir="/tmp") as tmp:
        binary = Path(tmp)/'draw'
        subprocess.run(['cc','-O2','-Itrain','-Isim/abi',str(HERE/'draw.c'),'-o',str(binary),'-lm'],
                       check=True,cwd=ROOT)
        report = {}
        sides = []
        for seed in SEEDS:
            side, report[str(seed)] = audit(binary,seed)
            sides.append(side)
        # The side generator is GF(2)-linear; seed xor is common to all workers.
        flips = sides[0] ^ sides[1]
        assert (flips == flips[:,:1]).all()
        report['bank_side_all_flipped_reset_indices'] = int(flips[:,0].sum())
        report['bank_side_all_matched_reset_indices'] = N - int(flips[:,0].sum())
        report['disjoint_setup_calls_per_worker'] = overlaps()
        print(json.dumps(report, indent=2, sort_keys=True))

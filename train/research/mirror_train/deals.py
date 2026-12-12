"""Audit Mx01 deals from live reset counters, not a length-biased snapshot share."""
import numpy as np

WORKERS, HORIZON = 128, 128
IDS = [a for a in range(2,39) if a not in (12,15)]
# Each barrier: environment's absolute reset count, map, learner side (0 for
# current-v-current), six ordered concrete IDs, physical active bank (-1=self).
WIDTH = 10
DTYPE = '<i4'


def require(ok, message):
    if not ok:
        raise ValueError('Mx01 deals: '+message)


def start(seed):
    index = np.arange(WORKERS, dtype=np.uint32)
    return ((index ^ seed) * 747796405 + 2891336453,
            (index * 2654435761) ^ seed ^ 0x9e3779b9)


def shift(x):
    # bopl_random and bopl_side_random use unsigned 32-bit arithmetic.
    x ^= x << 13
    x ^= x >> 17
    x ^= x << 5
    return x


def stream(seed, arm, maps, n):
    """Rows = [map,side,6 slots,forced copy]. Row 0 is first setup, before routing."""
    require(arm in ('ordinary','mirror') and len(set(maps)) == len(maps) == 111, 'bad sampler')
    maps, abilities = np.array(sorted(maps)), np.array(IDS)
    rng, sides = start(seed)
    require(rng.all() and sides.all(), 'zero state')
    result = np.empty((n, WORKERS, 9), dtype=np.uint8)
    for row in result:
        shift(rng)  # world seed
        row[:,0] = maps[shift(rng) % len(maps)]
        row[:,1] = 0
        row[1::2,1] = shift(sides[1::2]) & 1
        # Unlike the treatment, the ordinary arm does not consume a mixture
        # draw. The two arms share start seeds, NOT subsequent deals/worlds.
        copy = shift(rng) % 1_000_000 < 500_000 if arm == 'mirror' else np.zeros(WORKERS, bool)
        row[:,8] = copy
        for slot in range(2,5):
            row[:,slot] = abilities[shift(rng) % len(abilities)]
        saved = rng[copy]
        for slot in range(5,8):
            row[:,slot] = abilities[shift(rng) % len(abilities)]
        row[copy,5:8] = row[copy,2:5]
        rng[copy] = saved  # no draws for the copied second seat
    return result


def summarize(rows):
    a, b, copy = rows[:,2:5], rows[:,5:8], rows[:,8].astype(bool)
    same = (a == b).all(1)
    require(same[copy].all(), 'ordered copy mismatch')
    counts = np.bincount(rows[:,2:8].ravel(), minlength=39)
    return dict(games=len(rows), forced=int(copy.sum()), ordered_equal=int(same.sum()),
                accidental=int((same & ~copy).sum()),
                multiset_equal=int((np.sort(a) == np.sort(b)).all(1).sum()),
                slots_by_id={str(k):int(counts[k]) for k in IDS})


def audit(path, seed, arm, updates, maps, completed_by_map, historical):
    require(path.stat().st_size == (updates+1)*WORKERS*WIDTH*4, 'barrier file size')
    trace = np.memmap(path, dtype=DTYPE, mode='r', shape=(updates+1,WORKERS,WIDTH))
    counts = trace[:,:,0]
    require((counts[0] > 0).all() and (counts[0] <= 128).all(), 'invalid setup count')
    delta = np.diff(counts,axis=0)
    require((delta >= 0).all() and (delta <= HORIZON).all(), 'nonmonotone or impossible resets')
    bank = np.where(np.arange(WORKERS)%2, (np.arange(WORKERS)//2)%4, -1)
    require((trace[:,:,9] == bank).all(), 'active bank mismatch')
    n = int(counts[-1].max())
    require(n <= 100_000, 'unreasonable resets; check before allocating replay')
    draws = stream(seed,arm,maps,n)
    observed = np.zeros((updates,WORKERS),bool)
    for lo in range(0,updates+1,512):
        hi = min(lo+512,updates+1)
        sample = draws[counts[lo:hi]-1,np.arange(WORKERS)]
        require(np.array_equal(trace[lo:hi,:,1:9],sample[:,:,:8]), f'map/seat/kit replay at barriers {lo}..{hi-1}')
        end = min(hi,updates)
        observed[lo:end] = sample[:end-lo,:,8]
    index = np.arange(n)[:,None]
    completed = (index >= counts[0]-1) & (index < counts[-1]-1)
    totals = np.bincount(draws[:,:,0][completed], minlength=124)
    require({str(i):int(c) for i,c in enumerate(totals) if c} == completed_by_map,
            'replayed maps disagree with cumulative native ledger')
    partition = {f'bank{i}':bank == i for i in range(4)}
    partition['self'] = bank == -1
    groups = {k:summarize(draws[completed & mask]) for k,mask in partition.items()}
    require([groups[f'bank{i}']['games'] for i in range(4)] == historical and min(historical)>0,
            'replayed bank counts disagree with PFSP ledger')
    total = summarize(draws[completed])
    require(total['games'] > 0 and min(total['slots_by_id'].values()) > 0, 'empty or narrow pool')
    require((arm == 'ordinary' and not total['forced']) or (arm == 'mirror' and 0 < total['forced'] < total['games']),
            'missing treatment')
    # A changed counter within a 128-decision chunk does not locate boundaries.
    # Include the first decision of every chunk, bound the remainder conservatively.
    weights = np.where(bank == -1, 2, 1)
    lower = int((observed * np.where(delta,1,HORIZON) * weights).sum())
    upper = lower + (int(((delta>0)*weights).sum())*(HORIZON-1) if arm == 'mirror' else 0)
    return dict(completed=total, by_role=groups, final_active=summarize(draws[counts[-1]-1,np.arange(WORKERS)]),
                audited_barriers=updates+1, observed_worker_rows=(updates+1)*WORKERS,
                forced_rollout_start_learner_rows=int((observed*weights).sum()),
                rollout_start_learner_rows=updates*int(weights.sum()), forced_learner_bounds=[lower,upper],
                learner_decisions=updates*int(weights.sum())*HORIZON,
                within_rollout_unobserved_setups=int(np.maximum(delta-1,0).sum()))

"""Fixed-logit categorical bias, synthetic rows only. No sampling of games or model files."""
from bisect import bisect_left
from math import cos, exp, fsum, log, pi, sin
from random import Random
from statistics import mean
from struct import Struct

F = Struct('=f')
U32, U53 = 1 << 32, 1 << 53
SINGLE = tuple(i in (0, 1, 2, 3, 4, 5, 8, 9) for i in range(16))


def f(x):
    return F.unpack(F.pack(x))[0]


def uniform32(i):
    # Model curand_uniform(uint32): float32 conversion then a half-cell shift.
    return f((f(i) + 0.5) / U32)


def law(thresholds, last, count, uniform):
    # Minimum qualifying index wins, even when lane seams go backwards.
    upper = 0
    p = []
    for boundary in thresholds:
        new = bisect_left(range(count), boundary, lo=upper, key=uniform)
        p.append((new - upper) / count)
        upper = new
    fallback = (count - upper) / count
    p[last] += fallback
    return p, fallback


def native(row, mask):
    # train/bopl_agent.c:bopl_sample_head. The subtraction is fp32, exp and
    # accumulation double. Include the rounding of u * total, not just u.
    best = max(x for x, m in zip(row, mask) if m)
    acc = 0.0
    boundaries = []
    for x, ok in zip(row, mask):
        if ok:
            acc += exp(f(x - best))
        boundaries.append(acc)
    return law(boundaries, max(i for i, ok in enumerate(mask) if ok), U53,
               lambda i: i/U53 * acc)[0]


def add32(xs):
    a = 0.0
    for x in xs:
        a = f(a + x)
    return a


def normalizer(row, lanes):
    best = max(row)
    v = [add32(f(exp(f(row[j] - best))) for j in lane) for lane in lanes]
    for d in (16, 8, 4, 2, 1):
        v = [f(x + v[i ^ d]) for i, x in enumerate(v)]
    return f(best + f(log(v[0])))


def warp(row, mask):
    # train/pufferlib-bopl.patch:sample_logits_warp. Emulate arithmetic order,
    # not libdevice transcendentals. PPO comparison changes lane grouping only.
    n = len(row)
    chunk = (n + 31) // 32
    lanes = [range(i*chunk, min(n, (i+1)*chunk)) for i in range(32)]
    logits = [x if ok else -1e4 for x, ok in zip(row, mask)]
    lse = normalizer(logits, lanes)
    ppo = normalizer(logits, [range(i, n, 32) for i in range(32)])
    masses = [f(exp(f(x - lse))) for x in logits]
    local = [add32(masses[j] for j in lane) for lane in lanes]
    prefix = local
    for d in (1, 2, 4, 8, 16):
        prefix = [x if i < d else f(x + prefix[i-d]) for i, x in enumerate(prefix)]
    boundaries = []
    for lane, total, mass in zip(lanes, prefix, local):
        acc = f(total - mass)
        for j in lane:
            acc = f(acc + masses[j])
            boundaries.append(acc)
    last = max(i for i, ok in enumerate(mask) if ok)
    p, fallback = law(boundaries, last, U32, uniform32)
    return p, fallback, boundaries, abs(ppo - lse)


def tv(p, q):
    return 0.5 * fsum(abs(a-b) for a, b in zip(p, q))


def compare(row, mask):
    row = list(map(f, row))
    best = max(x for x, ok in zip(row, mask) if ok)
    weights = [exp(x-best) if ok else 0.0 for x, ok in zip(row, mask)]
    total = fsum(weights)
    reference = [x / total for x in weights]
    live = native(row, mask)
    train, fallback, _, lse_diff = warp(row, mask)
    masked = sum(x for x, ok in zip(train, mask) if not ok)
    return (tv(train, live), tv(live, reference), masked, fallback, lse_diff)


def fixtures(rng, n):
    # Synthetic distributions, not estimates of deployed logit magnitudes.
    basis = [[t(2*pi*k*j/255)/2 for k in range(1, 5) for t in (cos, sin)] for j in range(255)]
    for sigma in (1, 6, 20):
        for _ in range(n):
            coeff = [rng.gauss(0, sigma) for _ in range(9)]
            a = [coeff[0]] + [sum(x*y for x,y in zip(coeff[1:], b)) for b in basis]
            b = [rng.gauss(0, sigma) for _ in range(16)]
            h = [rng.gauss(0, sigma) for _ in range(5)]
            yield f'aim K4/{sigma}', a, [True]*256
            yield f'button/{sigma}', b, [True]*16
            yield f'single/{sigma}', b, SINGLE
            yield f'hold/{sigma}', h, [True]*5
    for offset in (0, 100, 10000, 1000000):
        yield f'shift {offset}', [offset, offset, offset, offset-50, offset-50], [True]*5


def main():
    groups = {}
    for name, row, mask in fixtures(Random(73211), 128):
        groups.setdefault(name, []).append(compare(row, mask))
    print('Group              n    mean TV    max TV  max liveTV  mean mask  mean fall  max dLSE')
    for key, group in groups.items():
        tvs, live, illegal, fallback, gap = zip(*group)
        print(f'{key:16} {len(group):3} {mean(tvs):10.3g} {max(tvs):9.3g} {max(live):11.3g}'
              f' {mean(illegal):10.3g} {mean(fallback):10.3g} {max(gap):9.3g}')
    for x in ([0., -50., -50., -50., -50.], [0., 0., 0., -50., -50.]):
        print('hold', x, 'live', native(x, [True]*5), 'warp', warp(x, [True]*5)[0])


if __name__ == '__main__':
    main()

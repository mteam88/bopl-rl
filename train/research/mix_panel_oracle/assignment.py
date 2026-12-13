"""Reconstruct FM01 assignments and native task bytes, using only the standard library."""
from hashlib import sha256
import json
from random import Random
from struct import Struct

SCHEDULE = '1e20e3b572df4f0c171471bee75373dcb9f33bed95f0abc48115bbaa23de6d66'
SEEDS = Random('FM01:paired:units:1').sample(range(40000, 72000), 12)[:6]
FIRST_M = Random('FM01:order:1').sample(range(6), 3)
JOBS = [[a, s] for i, s in enumerate(SEEDS) for a in ('MF' if i in FIRST_M else 'FM')]
CANARIES = [['F', 57135], ['M', 57135]]
BR = [27579, 30518, 38969, 30381, 38067, 38683]
MATCHED = (0, 1, 6, 7)
RIVALS = ('k2', 'r2')
HISTORICAL = {'base': 'v5_h512_142b/v5-142b-ema.bin',
              'k2': 'benchmarks/k2-s912/policy-1333395456.bin',
              'r2': 'benchmarks/R2-s7211/policy-666697728.bin',
              **{f'g{s}': f'br01/broad_{s}/train/checkpoints/policy-491520000.bin' for s in BR}}
STEPS = {'F': 491520000, 'M': 327680000}
PATHS = {k: 'native/artifacts/rl/'+v for k, v in (HISTORICAL | {
    a.lower()+str(s): f'fm01/{a.lower()}_{s}/train/checkpoints/policy-{STEPS[a]}.bin'
    for a, s in JOBS}).items()}
WRITERS = dict.fromkeys(PATHS, 112) | {'k2': 16, 'r2': 48}
PROBES = [[a, b, 529000000 + i*1000] for i, (a, b) in enumerate(
    (p, r) for p in PATHS if p not in RIVALS for r in RIVALS)]
# File order of native/data/lineups-human-mix.txt; slots, not sets.
AUTHORED = [(2,4,14), (2,26,3), (28,2,14), (10,11,14), (2,11,3), (2,2,20), (14,2,10),
            (6,3,2), (3,2,4), (13,3,28), (28,18,6), (11,14,3), (26,14,7), (7,24,14),
            (5,13,14), (23,22,17), (8,3,24), (24,30,18), (2,24,30), (7,10,11), (3,6,30)]
IDS = [x for x in range(2, 39) if x not in (12, 15)]
TASK = Struct('<III7B9xii')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def sha(blob):
    return sha256(blob).hexdigest()


def words(seed):
    # Scalar SeedSequence and PCG64 XSL-RR. Constants/endianness from
    # defense_audit/audit.py. Split low word first, preserving the spare word.
    mask = (1 << 32)-1

    def fold(v):
        v &= mask
        return v ^ (v >> 16)

    def scramble(x, factor):
        nonlocal salt
        v = x ^ salt
        salt = (salt * factor) & mask
        return fold(v * salt)

    salt = 0x43b0d7e5
    pool = [scramble(x, 0x931e8875) for x in (seed, 0, 0, 0)]
    for i in range(4):
        for j in range(4):
            if i != j:
                pool[j] = fold(0xca01f9dd*pool[j] - 0x4973f715*scramble(pool[i], 0x931e8875))
    salt = 0x8b51f9dd
    w = [scramble(x, 0x58f38ded) for x in pool*2]
    start, stream = [sum(w[j+i] << shift for i, shift in enumerate((64, 96, 0, 32))) for j in (0, 4)]
    inc = 2*stream+1
    multiplier = 0x2360ed051fc65da44385df649fccf645
    state = ((start+inc)*multiplier + inc) % (1 << 128)
    while True:
        state = (state*multiplier + inc) % (1 << 128)
        mix = (state ^ (state >> 64)) % (1 << 64)
        rot = state >> 122
        out = (mix >> rot) | (mix << (64-rot))
        yield out & mask
        yield (out >> 32) & mask


def shuffle(seed, n=124):
    rng, maps = words(seed), list(range(n))
    for i in reversed(range(1, n)):
        mask = (1 << i.bit_length())-1
        while (j := next(rng) & mask) > i:
            pass
        maps[j], maps[i] = maps[i], maps[j]
    return maps


def kits(base, block):
    if block is None:  # probe only: bounded uint32 multiplication with rejection
        pool = [1]+IDS
        draws = (v*36 for v in words(base))
        values = (pool[p >> 32] for p in draws if p % (1 << 32) >= (1 << 32) % 36)
        for _ in range(124):
            yield [next(values) for _ in range(3)], [next(values) for _ in range(3)]
    else:
        rng = Random(f'FM01:paired:{base}')
        for _ in range(124):
            if block < 6:
                yield rng.choices(IDS, k=3), rng.choices(IDS, k=3)
            else:
                x, y = rng.sample(AUTHORED, 2)
                yield rng.sample(x, 3), rng.sample(y, 3)


def scene(base, block=None):
    probe = block is None
    kw = dict(seed_base=base, pairs=124, n_slots=248, n_threads=10, maps=list(range(124)),
              max_ticks=256 if probe else 10800, swap_kits=probe, delay_a=0, delay_b=0,
              use_bf16=False, temp_a=[1.0]*3, temp_b=[1.0]*3)
    draws = list(kits(base, block))
    if not probe:
        kw.update(a_kits=[x for x, _ in draws], b_kits=[y for _, y in draws])
    rows = []
    for j, (m, (x, y)) in enumerate(zip(shuffle(base ^ 0x5a5a5a5a), draws, strict=True)):
        for side in (0, 1):
            slots = y+x if side and not probe else x+y
            rows.append(dict(map=m, seed=base+j, pair=j, side=side, kits=slots,
                             a_kit=slots[side*3:side*3+3]))
    return kw, rows


def actors(s):
    return dict(B='base', F=f'f{s}', M=f'm{s}', G=f'g{BR[SEEDS.index(s)]}')


def batches():
    for unit, s in enumerate(SEEDS):
        for i in range(12):
            kw, rows = scene(528000000 + (unit*12+i)*1000, i)
            for b in RIVALS:
                for arm in ('BFMG' if i in MATCHED else 'BFM'):
                    a = actors(s)[arm]
                    label = dict(seed=s, block=i, pilot=a, rival=b)
                    yield f'{s}_{i}_{a}_{b}', arm, label, kw, rows


def provenance():
    old = [115,12201,12202,12631,12632,12881,13137,14017,14273,14529,14785,57371,48801,48802,
           *range(16403, 16403+6*256, 256), *range(41017, 41017+8*256, 256)]
    br = BR+[38315]
    fresh = SEEDS+[57135]

    def states(seeds):
        return [v for s in seeds for w in range(192) for v in (
            ((w ^ s)*747796405 + 2891336453) % 2**32, (w*2654435761 % 2**32) ^ s ^ 0x9e3779b9)]

    keys = states(fresh)
    check(len(set(keys)) == len(keys) and set(keys).isdisjoint([0]+states(old+br)), 'worker collision')
    workers = dict(initial_states=len(keys), sha256=sha(canonical(keys)), checked_against=old, br_seeds=br)
    streams = []
    for prefix, n in ((509,12), (510,7), (518,12), (519,6), (527,72), (526,72), (528,72), (529,38)):
        for i in range(n):
            base = prefix*10**6 + i*1000
            streams.extend([*range(base,base+124), base ^ 0x5a5a5a5a, 13*base+1, 17*base+2])
    check(len({0, *(x % 2**31 for x in streams)}) == len(streams)+1, 'stream collision')
    # Prior reservation digest only, from br_design/draws.json; not a new historical audit.
    return workers, dict(streams=len(streams), streams_sha256=sha(canonical(streams)),
        reserved_sha256='397a18a2a79e552758cc487783fdb2e300e3a6b30a08a96bb8363656159df3ba')


def fingerprint():
    workers, streams = provenance()
    meta = dict(protocol='FM01', actors=PATHS, writers=WRITERS, training=JOBS, excluded=CANARIES,
                seeds=SEEDS, matched=list(MATCHED), pilots=PROBES, games=119040, batches=480,
                worlds=8928, workers=workers, combined_streams=streams)
    h = sha256(canonical(meta))

    def bind(label, a, b, kw, rows):
        base = kw['seed_base']
        h.update(canonical([label, a, b, kw, 13*base+1, 17*base+2, rows]))
        for r in rows:
            w = [WRITERS[a], WRITERS[b]]
            if r['side']:
                w.reverse()
            h.update(TASK.pack(r['seed'], r['map'], kw['max_ticks'], r['side'], *r['kits'], *w))

    for a, b, base in PROBES:
        bind('pilot', a, b, *scene(base))
    for name, _, label, kw, rows in batches():
        bind([name,label], label['pilot'], label['rival'], kw, rows)
    check(h.hexdigest() == SCHEDULE, 'FM01 registration mismatch: '+h.hexdigest())
    return dict(meta, schedule_sha256=SCHEDULE)

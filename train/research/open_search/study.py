"""OS01. No launches without the previous stage's externally recorded pin."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
import math
import os
import random
import secrets
from statistics import mean, stdev
import sys

import arena as a
from arena import KIT, OUT, j, require

MAPS = j.ROOT/'native/data/rollout.json'
ORDERS = tuple(permutations(KIT))
JITTER = (0, 3, 7)
# 4 phrases, each: skill, movement before, press offset, duration, aim bias, jump, exit.
# Angles are offsets in 255ths of a turn from the authored spawn bearing,
# positive towards the upper screen. None is neutral. No chords between skills.
CHOICES = (KIT, (None, 0, 8, 32, 64, 128), (0, 2, 5, 8), (1, 3, 6, 10, 15),
           (-24, -12, -5, 0, 5, 12, 24), (None, 0, 3, 22), (None, 0, 12, 44, 128))
BASE = ((28, None, 0, 10, 0, None, 0), (16, 0, 0, 6, 0, None, 0),
        (14, 0, 2, 3, 32, 0, 128), (16, 128, 0, 6, 128, None, None))
ARMS = ('chosen', 'shift', 'fixed')
BUDGET = {'discover': 1800, 'confirm': 3600}


def dump(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()+b'\n'


def digest(b):
    return sha256(b).hexdigest()


@lru_cache(maxsize=1)
def atlas():
    data = json.loads(MAPS.read_bytes())
    require([data['abilities'][i]['name'] for i in KIT] == ['Roll', 'Beam', 'Platform'], 'ability ids')
    items = {}
    for level, m in enumerate(data['maps']):
        p, q = m['session']['team_spawns'][:2]
        x, y = q['x'] - p['x'], q['y'] - p['y']
        require(m['level'] == level and (x or y), 'map identity')
        items[level] = (m['session']['level_type'], x, y)
    return items


def panels():
    # Preserve the repository's held-out maps. Stratify 2:1:1 approximately;
    # exact 30/20/10 confirmation (grass/snow/space), 21/13/8 development.
    maps = set(json.loads(a.CAT.read_bytes())['training-111']) - {0}
    groups = [[], [], [], []]
    for biome, sizes in enumerate(((3, 6, 12, 30), (2, 4, 7, 20), (1, 2, 5, 10))):
        pool = sorted((m for m in maps if atlas()[m][0] == biome), key=lambda m: digest(dump(['OS01', m])))
        for g, n in zip(groups, sizes):
            require(len(pool) >= n, 'short map stratum')
            g.extend(pool[:n]); del pool[:n]
    return [sorted(g, key=lambda m: digest(dump(['deal', m]))) for g in groups]


def templates(group, final):
    for i, level in enumerate(group):
        for k in (range(6) if final else [i % 6]):
            yield dict(map=level, kit=list(ORDERS[k]), wait=JITTER[(i + k if final else i//6+k) % 3])


def public(start):
    return {k:start[k] for k in ('map', 'kit', 'wait')}


def programs(gene, setup, shift=False):
    require(set(setup) == {'map','kit','wait'}, 'unexpected disclosure')
    _, dx, dy = atlas()[setup['map']]
    out = []
    for side in (1, -1):
        bearing = round(math.atan2(dy*side, dx*side)*255/math.tau)
        def aim(offset):
            if offset is None:
                return 0
            return 1 + (bearing + (offset if dx*side >= 0 else -offset)) % 255
        cycle = []
        for skill, approach, start, duration, bias, jump, exit_dir in gene:
            for t in range(30):
                down = start <= t < start+duration
                angle = aim(approach if t < start else bias if down or t == start+duration else exit_dir)
                cycle.append((angle, int(t == jump), (2 << setup['kit'].index(skill)) if down else 0))
        wait = setup['wait']
        tape = bytearray(2*wait)
        for i in range(j.N-wait):
            angle, jump, _ = cycle[i % 120]
            tape.extend((angle, jump | cycle[(i-(15 if shift and i < 2640 else 0)) % 120][2]))
        out.append(bytes(tape))
    return tuple(out)


def breed(rng, parents=()):
    pool = list(parents)
    while len(pool) < (16 if parents else 24):
        if not parents:
            skills = list(KIT)+[rng.choice(KIT)]
            rng.shuffle(skills)
            gene = tuple((s, *(rng.choice(v) for v in CHOICES[1:])) for s in skills)
        else:
            phrases = [list(p) for p in parents[len(pool) % 4]]
            for _ in range(rng.randint(1, 4)):
                k = rng.randrange(1, len(CHOICES))
                phrases[rng.randrange(4)][k] = rng.choice(CHOICES[k])
            if rng.randrange(2):
                x, y = rng.sample(range(4), 2)
                phrases[x], phrases[y] = phrases[y], phrases[x]
            gene = tuple(map(tuple, phrases))
        if gene not in pool:
            pool.append(gene)
    return pool


def early(l):
    return l['ticks'] < 6960 and not l['sudden']


def win(l):
    return int(early(l) and l['score'] == 1)


def rank(legs):
    # First prioritize decisive early wins, then two-seat floor, then avoid losses.
    return (sum(map(win, legs)), min(sum(map(win, legs[i::2])) for i in (0, 1)),
            sum(l['score'] if early(l) else -1 for l in legs))


def discover(deal, match):
    rng = random.Random(2026121201)
    pool = breed(rng)
    history = []
    for stage, starts in enumerate(deal):
        ranked = []
        for gene in pool:
            legs = [l for start in starts for l in match(start, programs(gene, public(start)))]
            ranked.append((rank(legs), gene))
        ranked.sort(key=lambda p: p[0], reverse=True)  # stable ties: construction order
        history.append(ranked)
        elite = [g for _, g in ranked[:4]]
        pool = breed(rng, elite) if stage == 0 else elite
    return dict(history=history, chosen=elite[0], advance=history[-1][0][0][0] >= 20)


def tapes(chosen, setup):
    return [programs(chosen, setup), programs(chosen, setup, True), programs(BASE, setup)]


def score(rows):
    # Unit is an independently drawn reset+policy pair, not a leg or a tick.
    n = len(rows)
    rates = [[mean(map(win, legs)) for legs in block] for _, block in rows]
    radius = math.sqrt(math.log(20)/(2*n))
    def stat(values, width):
        grouped = {}
        for (s, _), v in zip(rows, values):
            grouped.setdefault(s['map'], []).append(v)
        means = [mean(group) for group in grouped.values()]
        around = width*math.sqrt(math.log(40)/(2*n))
        return dict(mean=mean(values), lower95=mean(values)-width*radius,
                    interval95=[mean(values)-around, mean(values)+around],
                    descriptive_map_se=stdev(means)/math.sqrt(len(means)))
    absolute = stat([r[0] for r in rates], 1)
    gains = {arm: stat([r[0]-r[k] for r in rates], 2) for k, arm in enumerate(ARMS) if k}
    def point(l):
        return 0 if l['score'] is None else (1+l['score'])/2
    full = [[mean(map(point, legs)) for legs in block] for _, block in rows]
    full_lift = {arm: stat([r[0]-r[k] for r in full], 2) for k, arm in enumerate(ARMS) if k}
    arms = {}
    for k, arm in enumerate(ARMS):
        legs = [(s, l) for s, block in rows for l in block[k]]
        counts = Counter(l['outcome'] for _, l in legs)
        def split(key):
            by = {}
            for s, l in legs:
                by.setdefault(str(key(s, l)), []).append(win(l))
            return {label: mean(v) for label, v in by.items()}
        arms[arm] = dict(games=len(legs), full_points=mean(r[k] for r in full), counts=dict(counts), early_wins=sum(win(l) for _, l in legs),
                         late=sum(not early(l) for _, l in legs),
                         overflow_games=sum(bool(l['observation_overflow']) for _, l in legs),
                         by_seat=split(lambda s,l:l['program_seat']), by_order=split(lambda s,l:s['kit']),
                         by_wait=split(lambda s,l:s['wait']), by_biome=split(lambda s,l:atlas()[s['map']][0]))
    robust = all(min(arms['chosen'][key].values()) > .5 for key in ('by_seat', 'by_order', 'by_wait'))
    beats = absolute['lower95'] > .5 and robust
    return dict(starts=n, arms=arms, early_win=absolute, paired_lift=gains, full_lift=full_lift, robust_splits=robust,
                beats=beats, search_specific=beats and all(v['lower95'] > 0 for v in gains.values()))


def design():
    rng = random.Random(2026121202)
    *dev, held = panels()
    deal = [[dict(s, reset=rng.randrange(1<<31, 3<<30), policy=rng.randrange(1<<31, 3<<30))
             for s in templates(group, False)] for group in dev]
    for key in ('reset', 'policy'):
        require(len({s[key] for group in deal for s in group}) == 42, 'duplicate development seed')
    return dict(protocol='OS01', python=sys.version, files={**a.files(), 'native/data/rollout.json': digest(MAPS.read_bytes())},
                dev=deal, held=list(templates(held, True)))


def tape_pin(pair):
    return [digest(t) for t in pair]


def check_leg(l, side, start, tape):
    t = l['ticks']
    n = (t+3)//4
    w = l['winners']
    value = None if t == j.CAP else int(w[side])-int(w[1-side])
    require(type(t) is int and 0 < t <= j.CAP and type(l['sudden']) is bool
            and len(w) == 2 and all(type(x) is bool for x in w)
            and l['program_seat'] == side+1 and l['policy_stream'] == (start['policy'] << 32 | side << 6 | 33)
            and l['seed'] == a.world_seed(start['reset']) and l['flags'] & 15 == (7 if t == j.CAP else 5)
            and l['score'] == value and l['outcome'] == {None:'censored',1:'win',0:'draw',-1:'loss'}[value]
            and l['counters'] == dict(decisions=n, forward_rows=2*n, searched=0, rollouts=0, steps=0),
            'bad game receipt')
    for field in ('decisions_sha256','packets_sha256'):
        require(len(l[field]) == 2, 'missing player hash')
    for h in [l['replay'], *l['decisions_sha256'], *l['packets_sha256']]:
        require(len(h) == 64 and bytes.fromhex(h).hex() == h, 'bad digest')
    d = sha256(); p = sha256()
    for i in range(n):
        action = tape[2*i:2*i+2]
        d.update(action + b'\0'); p.update(action * min(4, t-4*i))
    require(d.hexdigest() == l['decisions_sha256'][side] and p.hexdigest() == l['packets_sha256'][side],
            'different actions from tape')


def trial(spec, sealed=None, play=None, log=None):
    def match(start, pair):
        require(len(pair) == 2 and all(len(t) == 2*j.N for t in pair), 'tape length')
        if play:
            legs = play(start, pair)
        else:
            raw = log.readline()
            legs = json.loads(raw)['legs']
        require(len(legs) == 2, 'missing seat')
        for side, l in enumerate(legs):
            check_leg(l, side, start, pair[side])
        expected = dump(dict(start=start, tapes=tape_pin(pair), legs=legs))
        if play:
            log.write(expected); log.flush()
        else:
            require(raw == expected, 'schedule or tape drift')
        return legs
    if sealed is None:
        report = discover(spec['dev'], match)
    else:
        bank = [tapes(sealed['chosen'], setup) for setup in spec['held']]
        require(bank_pin(bank) == sealed['tapes'], 'confirmation bank mismatch')
        rows = [(start, [match(start, p) for p in pairs])
                for start, pairs in zip(sealed['starts'], bank, strict=True)]
        report = score(rows)
    if not play:
        require(not log.read(1), 'unexpected records')
    return report


def bank_pin(bank):
    return digest(dump([[tape_pin(pair) for pair in arms] for arms in bank]))


def submit(spec, dev, dev_pin, starts=None):
    require(dev['advance'], 'development screen failed; do not seal')
    # Commit every possible tape before requesting any private randomness.
    hashes = bank_pin(tapes(dev['chosen'], s) for s in spec['held'])
    if starts is None:
        starts = [dict(s, reset=(3<<30) | secrets.randbits(30), policy=(3<<30) | secrets.randbits(30))
                  for s in spec['held']]
    require(len(starts) == len(spec['held']) == 360, 'short confirmation')
    for row, setup in zip(starts, spec['held']):
        require(dump(row) == dump(dict(setup, reset=row['reset'], policy=row['policy'])) and
                all(type(row[k]) is int and 3<<30 <= row[k] < 1<<32 for k in ('reset', 'policy')), 'bad start')
    require(len({(s['reset'], s['policy']) for s in starts}) == len(starts), 'duplicate start')
    return dict(design=digest(dump(spec)), development=dev_pin, chosen=dev['chosen'], tapes=hashes, starts=starts)


def write(path, value):
    data = dump(value)
    with path.open('xb') as out:
        out.write(data); out.flush(); os.fsync(out.fileno())
    return digest(data)


def read(path, pin):
    data = path.read_bytes()
    require(digest(data) == pin and dump(json.loads(data)) == data, 'receipt pin mismatch')
    return json.loads(data)


def receipt(spec, phase, previous, report):
    return dict(design=digest(dump(spec)), previous=previous, report=report,
                trace=digest((OUT/phase/'pairs.jsonl').read_bytes()))


def verify(spec, phase, pin, sealed=None):
    r = read(OUT/phase/'receipt.json', pin)
    with (OUT/phase/'pairs.jsonl').open('rb') as log:
        report = trial(spec, sealed, log=log)
    previous = digest(dump(spec if sealed is None else sealed))
    require((OUT/phase/'input.json').read_bytes() == dump(dict(phase=phase, design=spec, previous=previous)),
            'launch input mismatch')
    require(dump(receipt(spec, phase, previous, report)) == dump(r), 'receipt mismatch')
    return report


def unseal(spec, pin):
    s = read(OUT/'seal.json', pin)
    dev = verify(spec, 'discover', s['development'])
    require(dump(s) == dump(submit(spec, dev, s['development'], s['starts'])), 'seal drift')
    return s


def run(spec, phase, pin, sealed=None):
    require(pin == digest(dump(spec if sealed is None else sealed)), 'incorrect launch pin')
    path = OUT/phase
    path.mkdir()  # no resumption, including on invalidity
    write(path/'input.json', dict(phase=phase, design=spec, previous=pin))
    with (path/'pairs.jsonl').open('xb') as log, a.engine() as play:
        report = trial(spec, sealed, play, log)
        os.fsync(log.fileno())
    require(design() == spec, 'inputs changed')
    result = write(path/'receipt.json', receipt(spec, phase, pin, report))
    require(verify(spec, phase, result, sealed) == report, 'readback mismatch')
    return result


def main(args):
    os.umask(0o077)
    a.guard()
    phase = args[0] if args else ''
    a.limit(BUDGET.get(phase, 120))
    spec = design()
    if args == ['check']:
        return digest(dump(spec))
    if len(args) != 2:
        raise SystemExit('check | {discover,verify-dev,seal,confirm,verify} PIN')
    pin = args[1]
    if phase == 'discover':
        require(pin == digest(dump(spec)), 'incorrect design pin')
        OUT.mkdir(mode=0o700)
        return run(spec, phase, pin)
    require(OUT.is_dir() and not OUT.is_symlink() and OUT.stat().st_mode & 0o777 == 0o700, 'private root')
    if phase == 'verify-dev':
        dev = verify(spec, 'discover', pin)
        return dict(advance=dev['advance'], finalist_early_wins=dev['history'][-1][0][0][0], games=48)
    if phase == 'seal':
        dev = verify(spec, 'discover', pin)
        require(dev['advance'], 'development screen failed')
        (OUT/'seal-started').mkdir()
        return write(OUT/'seal.json', submit(spec, dev, pin))
    if phase == 'confirm':
        return run(spec, phase, pin, unseal(spec, pin))
    if phase == 'verify':
        r = read(OUT/'confirm/receipt.json', pin)
        return verify(spec, 'confirm', pin, unseal(spec, r['previous']))
    raise SystemExit('unknown stage')


if __name__ == '__main__':
    answer = main(sys.argv[1:])
    print(answer if isinstance(answer, str) else json.dumps(answer, sort_keys=True, allow_nan=False))

"""Algebraic FM01 readout from complete ordered batches, not official compact rows."""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt
from statistics import stdev

from assignment import MATCHED, PATHS, RIVALS, SEEDS, actors, canonical, check, sha

SIGN = {'a': 1, 'b': -1, 'draw': 0}
TAGS = ('primary', 'random', 'authored', 'seat0', 'seat1', 'k2', 'r2', 'matched')
CONTRASTS = ('M-F', 'M-B', 'F-B')


def outcome(row):
    t, result, reason = row['ticks'], row['outcome'], row['draw_kind']
    check(type(t) is int and 1 <= t <= 10800 and result in SIGN, 'tick or outcome')
    check((reason in ('both-dead','neither-won','timeout') if result == 'draw' else reason is None)
          and (t == 10800) == (reason == 'timeout'), 'draw or timeout')
    n = (t+3)//4
    clock = row['behavior']
    check(type(clock) is dict and all(type(clock[k]) is int and 0 <= clock[k] <= n for k in
          ('decisions','free_a','latched_a','free_b','latched_b')) and clock['decisions'] == n and
          all(clock['free_'+side]+clock['latched_'+side] == n for side in 'ab'), 'repeat-four clock')
    return SIGN[result], t


def decode(root, raw, label, kw, tasks, stream, parse):
    identity = dict(a=str(root/PATHS[label['pilot']]), b=str(root/PATHS[label['rival']]),
                    seed_base=kw['seed_base'])
    seats = [[], []]
    check(len(tasks) == 248 and raw.endswith(b'\n'), 'short or unfinished batch')
    for line, task in zip(raw.splitlines(), tasks, strict=True):
        row = parse(line)
        expected = task | identity
        check(canonical({k:row[k] for k in expected}) == canonical(expected), 'task or participant')
        value, t = outcome(row)
        seat = task['side']
        seats[seat].append((value, t))
        j = task['pair']
        world = sha(canonical([task['map'], task['seed'], kw['a_kits'][j], kw['b_kits'][j]]))
        stream.update(canonical(dict(label, map=task['map'], seat=seat, fixture=world, ticks=t,
                                     score=(value+1)/2, timeout=t == 10800, sudden_death=t >= 6960)))
    count = Counter(v for games in seats for v, _ in games)
    proof = dict(wins=count[1], losses=count[-1], draws=count[0], games=248, pairs=124,
                 delay_a=0, delay_b=0, sha256=sha(raw))
    return seats, proof


def report(games, expected):
    n = len(games)
    check(n == expected, 'wrong denominator')
    count = Counter(v for v, _ in games)
    late = sum(t >= 6960 for _, t in games)
    timeout = sum(t == 10800 for _, t in games)
    net = count[1]-count[-1]
    early_net = sum(v for v,t in games if t < 6960)
    rates = dict(score=Q(n+net, 2*n), late_as_draw=Q(n+early_net, 2*n),
                 late_rate=Q(late,n), timeout_rate=Q(timeout,n))
    counts = dict(wins=count[1], draws=count[0], losses=count[-1], games=n, late=late, timeouts=timeout,
                  mean_ticks=sum(t for _,t in games)/n, **floats(rates))
    return counts, rates


def floats(d):
    return {k:float(v) for k,v in d.items()}


def gate(values, recoded, rivals):
    check(len(values) == 6 and set(rivals) == set(RIVALS), 'test dimensions')
    avg, sd = float(sum(values)/6), stdev(values)
    radius = 2.0150483733330233 * sd / sqrt(6)
    signs = sum(v > 0 for v in values)
    checks = dict(lower=avg > radius, signs=signs >= 5, late_as_draw=recoded > 0)
    for b, v in rivals.items():
        checks[b+'_positive'] = v['score'] > 0
        checks[b+'_late'] = 20*v['late_rate'] <= 1
        checks[b+'_timeout'] = 100*v['timeout_rate'] <= 1
    return dict(mean=avg, sd=sd, lower95=avg-radius, upper95=avg+radius, positive=signs,
                late_as_draw=float(recoded), checks=checks, passes_checks=all(checks.values()))


def decide(increment, absolute):
    enabled = increment['passes_checks']
    veto = absolute['upper95'] < .02
    return {'M-F':increment, 'M-B':dict(absolute, descriptive_only=not enabled),
            'absolute_upper_below_margin':veto,
            'review_mix':enabled and absolute['passes_checks'] and not veto}


def summarize(cells, stream):
    # Partition every arm by the block/rival/seat axes, then take slices. G
    # exists only on four blocks. No on-the-fly outcome-dependent filtering.
    sizes = {'primary':5952, 'matched':1984}
    by_seed, pooled, primary = {}, {tag:{} for tag in TAGS}, {c:[] for c in CONTRASTS}
    check(len(cells) == 960 and all(len(x) == 124 for x in cells.values()), 'incomplete panel')
    tags = {tag:[] for tag in TAGS}
    for i in range(12):
        for b in RIVALS:
            for seat in (0,1):
                for tag in ('primary', 'random' if i < 6 else 'authored', b, f'seat{seat}'):
                    tags[tag].append((i,b,seat))
                if i in MATCHED:
                    tags['matched'].append((i,b,seat))
    for s in SEEDS:
        counts, early, differences = {}, {}, {}
        for tag, indices in tags.items():
            rates, counts[tag], differences[tag] = {}, {}, {}
            for arm in ('BFMG' if tag == 'matched' else 'BFM'):
                games = [game for i,b,j in indices for game in cells[s,arm,i,b,j]]
                counts[tag][arm], rates[arm] = report(games, sizes.get(tag,2976))
                if tag == 'primary':
                    x = Counter(v for v,t in games if t <= 600)
                    early[arm] = dict(starts=len(games), wins=x[1], losses=x[-1], draws=x[0])
            for c in CONTRASTS + (('G-B','M-G','F-G') if tag == 'matched' else ()):
                left, right = rates[c[0]], rates[c[2]]
                d = {k:left[k]-right[k] for k in left}
                differences[tag][c] = floats(d)
                target = pooled[tag].setdefault(c, dict.fromkeys(d, Q(0)))
                for k in d:
                    target[k] += d[k]/6
                if tag == 'primary':
                    primary[c].append(d['score'])
        by_seed[str(s)] = dict(actors=actors(s), counts=counts, differences=differences, primary_through_600=early)

    def test(c):
        return gate(primary[c], pooled['primary'][c]['late_as_draw'], {b:pooled[b][c] for b in RIVALS})

    return dict(protocol='FM01', games=119040, worlds=8928, scored_sha256=stream.hexdigest(),
                by_seed=by_seed, decision=decide(test('M-F'), test('M-B')),
                differences={tag:{c:floats(d) for c,d in entries.items()} for tag,entries in pooled.items()})

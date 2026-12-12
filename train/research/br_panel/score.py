"""BR01: one test on six whole-unit differences, never on pooled game counts."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from math import sqrt
from statistics import mean, stdev

from br_panel import fixture as f
from defense.score import Tally
from response.run import canonical, require

T5 = 2.0150483733330233
FIELDS = set('seed block pilot rival map seat fixture score ticks timeout sudden_death'.split())


def decision(units, rivals):
    require(len(units) == 6 and set(rivals) == set(f.RIVALS), 'wrong test size')
    ds = [u['score'] for u in units]
    avg, sd = mean(ds), stdev(ds)
    half = T5*sd/sqrt(6)
    low, high = float(avg)-half, float(avg)+half
    positive = sum(d > 0 for d in ds)
    late = mean(u['late_as_draw'] for u in units)
    checks = dict(lower=low > 0, signs=positive >= 5, late_as_draw=late > 0)
    for b in f.FOREIGN:
        checks[b+'_positive'] = rivals[b]['score'] > 0
    for b in f.RIVALS:
        checks[b+'_late'] = rivals[b]['late_rate'] <= Fraction(5,100)
        checks[b+'_timeout'] = rivals[b]['timeout_rate'] <= Fraction(1,100)
    replicated, small = all(checks.values()), high < .02
    return dict(mean=float(avg), sd=sd, lower95=low, upper95=high, positive=positive,
                all_six=positive == 6, late_as_draw=float(late), checks=checks,
                replicated=replicated, below_margin=small, review_mix=replicated and not small)


def score(records):
    """Require an exhausted, receipt-validated raw stream; also check balance independently."""
    totals = defaultdict(Tally)
    opening = defaultdict(Tally)
    ids, worlds, seen = {}, {}, set()
    h = sha256()
    for r in records:
        require(type(r) is dict and r.keys() == FIELDS, 'schema')
        s, i, m, seat = (r[k] for k in ('seed','block','map','seat'))
        a, b, fid = r['pilot'], r['rival'], r['fixture']
        require(all(type(x) is int for x in (s,i,m,seat)) and s in f.SEEDS and i in range(12)
                and m in range(124) and seat in (0,1) and a in ('base',f'g{s}')
                and (b in f.FOREIGN or (i in f.design.LINEAGE and b in f.KIN))
                and type(fid) is str and len(fid) == 64 and all(c in '0123456789abcdef' for c in fid), 'assignment')
        t, v = r['ticks'], r['score']
        require(type(t) is int and 1 <= t <= 10800 and type(v) in (int,float) and v in (0,.5,1)
                and r['sudden_death'] is (t >= 6960) and r['timeout'] is (t == 10800)
                and (t != 10800 or v == .5), 'result')
        key = (s,i,m)
        require(worlds.setdefault(key,fid) == fid and ids.setdefault(fid,key) == key, 'world pairing')
        cell = (key,a,b,seat)
        require(cell not in seen, 'duplicate game')
        seen.add(cell)
        h.update(canonical(r))
        tags = [b]
        if b in f.FOREIGN:
            tags += ['primary', 'random' if i < 6 else 'authored', f'seat{seat}']
            if t <= 600:
                opening[s, a].add(r)
            if i in f.design.LINEAGE:
                tags.append('matched')
        else:
            tags.append('lineage')
        for tag in tags:
            totals[s, tag, a != 'base'].add(r)
    require(len(worlds) == len(ids) == 8928 and len(seen) == f.GAMES == 95232, 'incomplete panel')
    tags = ('primary','matched','lineage','random','authored','seat0','seat1',*f.RIVALS)
    def delta(s, tag):
        left, right = (totals[s,tag,g].rates() for g in (True,False))
        return {k:left[k]-right[k] for k in right}
    def floats(d):
        return {k:float(v) for k,v in d.items()}
    by_seed = {}
    pooled = {}
    for tag in tags:
        ds = [delta(s,tag) for s in f.SEEDS]
        pooled[tag] = {k:mean(d[k] for d in ds) for k in ds[0]}
    for s in f.SEEDS:
        require(totals[s,'primary',True].games == 5952 and totals[s,'lineage',False].games == 1984,
                'unit counts')
        early = {}
        for a in ('base', f'g{s}'):
            x = opening[s, a]
            early[a] = dict(starts=5952, wins=x.wins, losses=x.games-x.wins-x.draws, draws=x.draws)
        by_seed[str(s)] = dict(primary_through_600=early, deltas={tag:floats(delta(s,tag)) for tag in tags},
            counts={tag:{a:totals[s,tag,g].summary() for g,a in enumerate(('base',f'g{s}'))}
                    for tag in tags})
    gap = [delta(s,'lineage')['score']-delta(s,'matched')['score'] for s in f.SEEDS]
    test = decision([delta(s,'primary') for s in f.SEEDS], {b:pooled[b] for b in f.RIVALS})
    return dict(protocol='BR01-replication', games=len(seen), worlds=len(worlds), scored_sha256=h.hexdigest(),
                decision=test, by_seed=by_seed, differences={tag:floats(v) for tag,v in pooled.items()},
                lineage_minus_matched=dict(mean=float(mean(gap)), units=list(map(float,gap))))

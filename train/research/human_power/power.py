"""Player-level planning for a single frozen Bopl policy. Standard library only.

This is a synthetic sensitivity analysis, not an estimate of human play.
Scores are integer half-points throughout. See README.md before use.
"""
import argparse
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
from math import comb, fsum

TRACKS = ('mirror', 'free')
ALPHA = .05
POINTS = {'W': 2, 'D': 1, 'L': 0, 'T': 0, 'M': 0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tail(n, k, p=.5):
    """Probability of at least k successes out of n iid Bernoulli(p) trials."""
    return fsum(comb(n, i)*p**i*(1-p)**(n-i) for i in range(k, n+1))


def lower_bound(n, wins):
    """Lower confidence limit for mean strict-series success, independent players.

    Invert the upper-tail test only where Hoeffding's binomial bound applies.
    """
    lo, hi = 0., max(0., (wins-1)/n)
    for _ in range(55):
        mid = (lo+hi)/2
        if tail(n, wins, mid) <= ALPHA:
            lo = mid
        else:
            hi = mid
    return lo


def cutoff(n):
    for k in range(n//2+1, n+1):
        if tail(n, k) <= ALPHA:
            return k
    raise ValueError('Too few distinct players for a one-sided 5% test')


@dataclass(frozen=True)
class Plan:
    players: int = 18
    finalists: int = 3
    rounds: int = 12  # per player per track
    max_withdrawals: int = 0  # nonfinalists only, after exposure

    def __post_init__(self):
        require(all(type(x) is int for x in asdict(self).values()), 'integer design counts required')
        require(1 <= self.finalists < self.players, 'need both strata')
        require(self.rounds > 0 and self.rounds % 2 == 0, 'need complete seat pairs')
        require(0 <= self.max_withdrawals <= self.players-self.finalists, 'bad withdrawal limit')
        cutoff(self.players)

    @property
    def games(self):
        return self.players * len(TRACKS) * self.rounds


@dataclass(frozen=True)
class Stress:
    mirror: float = .70  # nonfinalist match points / round before failures
    free: float = .65
    finalist_penalty: float = .05
    spread: float = .10  # easier/harder opponent shared by both tracks
    draw: float = .05
    pair_corr: float = .25  # residual correlation before technical losses
    tech: float = .01
    dropout: float = .05  # per person over the entire visit

    def __post_init__(self):
        require(all(0 <= x <= 1 for x in asdict(self).values()), 'parameters must be in [0,1]')
        require(min(self.mirror,self.free) - self.spread - self.finalist_penalty >= self.draw/2 and
                max(self.mirror,self.free) + self.spread <= 1-self.draw/2, 'impossible W/D/L probabilities')


def decision(plan, roster, results):
    """Score audited outcomes against a pre-sealed {pseudonym: is_finalist} roster.

    One missing round zeros that person's entire visit (both tracks) in this
    conservative rule. No post-exposure replacements. This cannot check eligibility,
    seat balance, chronology, consent, integrity or whether the roster was frozen.
    """
    require(len(roster) == plan.players and set(results) == set(roster), 'wrong panel')
    require(all(type(v) is bool for v in roster.values()) and
            sum(roster.values()) == plan.finalists, 'wrong finalist stratum')
    missing, scores = [], {}
    for person, row in results.items():
        require(set(row) == set(TRACKS), 'missing or extra track')
        require(all(isinstance(s, str) and len(s) == plan.rounds and set(s) <= POINTS.keys()
                    for s in row.values()), 'expected fixed-length WDLTM strings')
        if any('M' in s for s in row.values()):
            missing.append(person)
        scores[person] = {t: 0 if person in missing else sum(POINTS[c] for c in row[t]) for t in TRACKS}
    coverage = len(missing) <= plan.max_withdrawals and not any(roster[p] for p in missing)
    k, tracks = cutoff(plan.players), {}
    for t in TRACKS:
        wins = [p for p in roster if scores[p][t] > plan.rounds]
        finalists = sum(roster[p] for p in wins)
        total = sum(s[t] for s in scores.values())
        tracks[t] = dict(series_wins=len(wins), finalist_wins=finalists,
                         score=total / (2*plan.players*plan.rounds),
                         passed=len(wins) >= k and finalists > plan.finalists//2 and
                                total > plan.players * plan.rounds)
    weaker = min(v['series_wins'] for v in tracks.values())
    return dict(coverage=coverage, missing=missing, required=k, tracks=tracks, half_points=scores,
                min_series_lcb95=lower_bound(plan.players, weaker) if coverage else None,
                passed=coverage and all(v['passed'] for v in tracks.values()))


def convolve(a, b):
    out = [0.] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return out


@lru_cache(maxsize=256)
def series(rounds, mean, draw, corr, tech):
    """Distribution over 0..2*rounds half-points, conditional on opponent."""
    natural = [1-mean-draw/2, draw, mean-draw/2]
    pair = [0.] * 5
    for i, x in enumerate(natural):
        for j, y in enumerate(natural):
            # In the correlated component the second leg copies the first;
            # the two technical-failure events are independent in both cases.
            prob = x * ((1-corr)*y + corr*(i == j))
            pair[i+j] += prob*(1-tech)**2
            pair[i] += prob*tech*(1-tech)
            pair[j] += prob*tech*(1-tech)
            pair[0] += prob*tech**2
    dist = [1.]
    for _ in range(rounds//2):
        dist = convolve(dist, pair)
    return tuple(dist)


def person(plan, stress, finalist):
    """Joint strict win indicators + marginal point distributions for a finisher."""
    joint = {(i,j): 0. for i in range(2) for j in range(2)}
    marg = [[0.] * (2*plan.rounds+1) for _ in TRACKS]
    for offset in (-stress.spread, stress.spread):
        chances = []
        for track, sums in zip(TRACKS, marg):
            mean = getattr(stress,track) + offset - finalist * stress.finalist_penalty
            dist = series(plan.rounds, mean, stress.draw, stress.pair_corr, stress.tech)
            for i, x in enumerate(dist):
                sums[i] += .5*x
            w = fsum(dist[plan.rounds+1:])
            chances.append((1-w, w))
        for i, j in joint:
            joint[i,j] += .5 * chances[0][i] * chances[1][j]
    return joint, marg


def group(count, joint, marg):
    """Independent players, NOT independent tracks or rounds."""
    wins, scores = {(0,0): 1.}, [[1.], [1.]]
    for _ in range(count):
        nxt = {}
        for (a,b), mass in wins.items():
            for (i,j), weight in joint.items():
                key = (a+i,b+j)
                nxt[key] = nxt.get(key, 0.) + mass * weight
        wins = nxt
        scores = [convolve(s,m) for s,m in zip(scores,marg)]
    return wins, scores


def power(plan, stress):
    """Bounds include both aggregate score floors; series probabilities are exact."""
    n, f, k = plan.players, plan.finalists, cutoff(plan.players)
    top, top_scores = group(f, *person(plan, stress, True))
    regular = person(plan, stress, False)
    coverage = series_only = with_finalists = lower = upper = 0.
    # Condition on dropout counts. Any missing finalist fails coverage. Missing
    # others contribute zero to both tracks and stay in all denominators.
    for lost in range(plan.max_withdrawals+1):
        mass = comb(n-f,lost) * stress.dropout**lost * (1-stress.dropout)**(n-lost)
        coverage += mass
        rest, rest_scores = group(n-f-lost, *regular)
        joint = 0.
        for (a,b), weight in top.items():
            p = weight * fsum(x for (i,j), x in rest.items() if a+i >= k and b+j >= k)
            series_only += mass*p
            if min(a,b) > f//2:
                joint += p
        with_finalists += mass*joint
        fails = [fsum(convolve(t,r)[:n*plan.rounds+1]) for t,r in zip(top_scores,rest_scores)]
        lower += mass*max(0., joint-sum(fails))
        upper += mass*min(joint, 1.-max(fails))
    return dict(required=k, null_tail=tail(n,k), coverage=coverage,
                both_series=series_only, both_with_finalists=with_finalists,
                power_lower=lower, power_upper=upper)


def recruitment(plan, top_invites, other_invites, top_accept, other_accept):
    """Independent pre-exposure arrival assumptions. Not included in power()."""
    require(min(top_invites,other_invites) >= 0 and 0 <= top_accept <= 1 and
            0 <= other_accept <= 1, 'invalid recruitment assumptions')
    return tail(top_invites, plan.finalists, top_accept) * tail(
        other_invites, plan.players-plan.finalists, other_accept)


def grid():
    p, s = Plan(), Stress()
    for n in (8,12,13,16,18,20,24,30):
        for rounds in (6,12,18,24):
            yield 'size', replace(p, players=n, rounds=rounds), s
    for n in (12,13,18):
        for rounds in (12,18):
            for mirror, free, dropout in ((.70,.65,0.), (.75,.70,0.), (.80,.75,.01)):
                yield 'attendance', replace(p, players=n, rounds=rounds), replace(
                    s, mirror=mirror, free=free, dropout=dropout)
    for label, changes in [
        ('smaller_edge', dict(mirror=.60,free=.55)), ('modest_edge', dict(mirror=.65,free=.60)),
        ('large_edge', dict(mirror=.75,free=.70)), ('weak_free', dict(free=.50)),
        ('no_spread', dict(spread=0)), ('large_spread', dict(spread=.20)),
        ('no_pair_effect', dict(pair_corr=0)), ('same_leg', dict(pair_corr=1)),
        ('no_draw', dict(draw=0)), ('technical', dict(tech=.05)),
        ('more_dropout', dict(dropout=.10)),
        ('harder_finalists', dict(finalist_penalty=.15)),
    ]:
        yield label, p, replace(s, **changes)
    for n in (12,18,24,30):
        for lost in (1,2):
            yield 'missing_rule', replace(p, players=n, max_withdrawals=lost), s


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--grid', action='store_true', help='write fixed sensitivity grid as CSV')
    for d in (Plan(), Stress()):
        for name, default in asdict(d).items():
            cli.add_argument('--'+name.replace('_','-'), type=type(default), default=None)
    args = vars(cli.parse_args())
    if args.pop('grid'):
        import csv, sys
        if any(x is not None for x in args.values()):
            cli.error('--grid uses the fixed grid, not custom settings')
        writer = None
        for label, plan, stress in grid():
            row = dict(case=label, **asdict(plan), games=plan.games, **asdict(stress), **power(plan,stress))
            if not writer:
                writer = csv.DictWriter(sys.stdout, row.keys(), lineterminator='\n')
                writer.writeheader()
            writer.writerow({k: round(v,8) if type(v) is float else v for k,v in row.items()})
    else:
        plan, stress = (replace(d, **{k: args[k] for k in asdict(d) if args[k] is not None})
                        for d in (Plan(), Stress()))
        print(json.dumps(dict(plan=asdict(plan), games=plan.games, assumptions=asdict(stress),
                              result=power(plan,stress)), indent=2))


if __name__ == '__main__':
    main()

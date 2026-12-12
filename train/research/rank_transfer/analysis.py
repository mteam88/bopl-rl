"""X01 fixed screen. No I/O: caller validates and unmasks complete triples first.

Scores and rates are fractions, not percentage points. As in R01, resampling
reflects map variation, not new training seeds, people, or opponent pools.
"""
import numpy as np

ARMS = 'RPS'
CONTRASTS = ('S-R', 'P-R', 'S-P')
MAPS, REPS, SEED = 124, 30_000, 81384999
TAIL = .05 / (2 * len(CONTRASTS))
CUTOFF = 6960


def _stats(rows):
    scores = [r['score'] for r in rows]
    ticks = [r['ticks'] for r in rows]
    totals = {k: np.sum([r[k] for r in rows], axis=0).tolist() for k in
              ('decisions', 'eligible', 'triggers', 'overrides', 'requested', 'activated',
               'kills', 'deaths', 'overflow')}
    n = len(rows)
    eligible = totals['eligible']
    timeout = sum(bool(r['flags'] & 2) for r in rows)
    return dict(games=n, score=float(np.mean(scores)), wld=[scores.count(x) for x in (1, 0, .5)],
                timeout=timeout, timeout_rate=timeout/n, cutoff=sum(t >= CUTOFF for t in ticks),
                mean_ticks=float(np.mean(ticks)), median_ticks=float(np.median(ticks)),
                games_with_eligibility=sum(r['eligible'] > 0 for r in rows),
                games_with_override=sum(r['overrides'] > 0 for r in rows),
                eligible_rate=eligible/totals['decisions'],
                override_per_eligible=totals['overrides']/eligible if eligible else None,
                override_per_decision=totals['overrides']/totals['decisions'], **totals)


def _screen(out):
    criteria = {}
    for arm in 'PS':
        pair = arm + '-R'
        effect = out['all']['effects'][pair]
        criteria[arm] = dict(
            positive_lower=effect['score']['ci98_33'][0] > 0,
            at_least_4_5pp=effect['score']['delta'] >= .045,
            positive_generalist=out['generalist']['effects'][pair]['score']['delta'] > 0,
            positive_stress=out['stress']['effects'][pair]['score']['delta'] > 0,
            positive_cutoff_draw=effect['cutoff_draw']['delta'] > 0,
            timeout_increase_at_most_1pp=effect['timeout']['delta'] <= .01)
    advance = {arm: all(checks.values()) for arm, checks in criteria.items()}
    margin = out['all']['effects']['S-P']['score']['ci98_33'][1] < .03
    return dict(advance=advance, criteria=criteria, s_minus_p_upper_below_3pp=margin,
                prior_competitive=advance['P'] and margin,
                interpretation='independent confirmation only' if any(advance.values()) else
                               'neither advances; do not scale labels by default')


def analyze(ordered):
    """496 [R,P,S] triples: shuffled map, (generalist, stress), then side (0,1)."""
    if len(ordered) != MAPS*4 or any(len(t) != 3 for t in ordered):
        raise ValueError('X01 requires all 496 paired R/P/S triples')
    levels = [ordered[i][0]['level'] for i in range(0, MAPS*4, 4)]
    if len(set(levels)) != MAPS or any(r['level'] != levels[i//4] or r['side'] != i%2
                                       for i,t in enumerate(ordered) for r in t):
        raise ValueError('expected distinct four-fixture map clusters with alternating seats')

    def tensor(field):
        return np.asarray([[r[field] for r in t] for t in ordered]).reshape(MAPS, 2, 2, 3)

    score = tensor('score')
    late = tensor('ticks') >= CUTOFF
    outcomes = dict(score=score, cutoff_draw=np.where(late, .5, score),
                    late=late.astype(float), timeout=(tensor('flags') & 2)/2)
    # Exactly the same maps, including both seats and both tracks, in every
    # contrast of a draw. Multiplicities avoid expanding 36 copies of the data.
    draws = np.random.default_rng(SEED).integers(MAPS, size=(REPS, MAPS))
    draws += MAPS * np.arange(REPS)[:,None]
    counts = np.bincount(draws.ravel(), minlength=REPS*MAPS).reshape(REPS, MAPS)
    del draws
    out = dict(bootstrap=dict(unit='map', maps=MAPS, seed=SEED, resamples=REPS,
                              family='pooled score: S-R, P-R, S-P', method='paired percentile',
                              family_alpha=.05, interval_level=1-2*TAIL,
                              descriptive='all ci95 intervals; not simultaneous'))
    for name, track in [('all', None), ('generalist', 0), ('stress', 1)]:
        groups = [t for i,t in enumerate(ordered) if track is None or i//2%2 == track]
        arms = {a: _stats([t[j] for t in groups]) for j,a in enumerate(ARMS)}
        effects = {}
        idx = slice(None) if track is None else slice(track, track+1)
        for pair in CONTRASTS:
            i, j = (ARMS.index(a) for a in pair.split('-'))
            effects[pair] = {}
            for metric, x in outcomes.items():
                by_map = (x[:,idx,:,i] - x[:,idx,:,j]).mean(axis=(1, 2))
                samples = np.einsum('ij,j->i', counts, by_map) / MAPS
                confirm = track is None and metric == 'score'
                tail = TAIL if confirm else .025
                interval = np.quantile(samples, [tail, 1-tail]).tolist()
                effects[pair][metric] = {'delta': float(by_map.mean()),
                                         'ci98_33' if confirm else 'ci95': interval}
        out[name] = dict(arms=arms, effects=effects)
    out['screen'] = _screen(out)
    return out

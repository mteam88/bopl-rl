"""Summarize a rank.py artifact. One unit of replication = one raw game."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def score(status):
    return status if status in (-1, 1) else 0


def observations(r):
    counts = Counter(roots=1, streams=2, post=int(r['tick'] >= 6960), no_baseline=int(r['no_baseline']),
                     raw_cast=int(bool(r['raw_activation'])))
    menu, tested = r['menu'], r['tested']
    assert menu[0] == menu[4] and tested[0] == tested[4]
    native, diverse = r['chosen']
    counts['distinct_selected'] = int(menu[native] != menu[diverse])
    counts['distinct_menu'] = int(set(map(tuple, menu[:4])) != set(map(tuple, menu[4:])))
    counts['ranking_terminal'] = int(any(x[0] for x in r['ranked']))
    for name, i in [('raw', 0), ('native', native), ('diverse', diverse)]:
        counts[name+'.changed'] = int(menu[i] != menu[0])
        counts[name+'.changed_slot_bits'] = int(menu[i][1] >> 1 != menu[0][1] >> 1)
        counts[name+'.requests_slot'] = int(bool(menu[i][1] >> 1))
        for status, kills, _, deaths in tested[i]:
            kind = {-1: 'loss', 0: 'ongoing', 1: 'win', 2: 'draw', 3: 'timeout'}[status]
            counts[name+'.'+kind] += 1
            counts[name+'.kills'] += kills
            counts[name+'.deaths'] += deaths
            counts[name+'.net'] += score(status)
    for name, start, i in [('native', 0, native), ('diverse', 4, diverse)]:
        options = range(start, start+4)
        assert len(set(map(tuple, menu[start:start+4]))) == 4 and i in options
        assert i == max(options, key=r['scores'].__getitem__)
        outcomes = [[score(s[0]) for s in tested[j]] for j in options]
        total = list(map(sum, outcomes))
        counts[name+'.uniform_net'] = sum(total)/4
        counts[name+'.best_hindsight_net'] = max(total)
        counts[name+'.can_beat_raw'] = int(max(total) > total[0])
        counts[name+'.beats_raw'] = int(total[i-start] > total[0])
        counts[name+'.worse_than_raw'] = int(total[i-start] < total[0])
        counts[name+'.crossfit_net'] = sum(max(outcomes, key=lambda x:x[u])[1-u] for u in (0, 1))
    chosen = {"raw": 0, "native": native, "diverse": diverse}
    for a, b in [('diverse', 'native'), ('native', 'raw'), ('diverse', 'raw')]:
        for u in (0, 1):
            delta = score(tested[chosen[a]][u][0]) - score(tested[chosen[b]][u][0])
            counts[f'{a}-{b}.better'] += int(delta > 0)
            counts[f'{a}-{b}.worse'] += int(delta < 0)
    return counts


def summarize(games):
    rng = np.random.default_rng([81269000, 107])
    weights = np.zeros((5000, len(games)), dtype=np.int32)
    for track in ('mirror', 'any3'):
        idx = [i for i,g in enumerate(games) if g['track'] == track]
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), len(weights))
    groups = {name: [Counter() for _ in games] for name in ('loser','winner','uniform','cast',
                                                            'loser_nonterminal','loser_pre','loser_post')}
    for i, game in enumerate(games):
        for root in game['roots']:
            counts = observations(root)
            labels = list(root['labels'])
            if 'loser' in labels:
                if not counts['ranking_terminal']:
                    labels.append('loser_nonterminal')
                labels.append('loser_post' if counts['post'] else 'loser_pre')
            for name in labels:
                groups[name][i].update(counts)
    result = {}
    for name, rows in groups.items():
        def col(k):
            return np.array([x[k] for x in rows])
        total = Counter()
        for row in rows:
            total.update(row)  # Counter addition would drop negative scores
        den = col('streams')
        boot = weights @ den
        use = boot > 0
        if not use.any():
            continue

        def pair(a, b):
            diff = col(a) - col(b)
            vals = (weights @ diff)[use]/boot[use]
            return dict(delta=float(diff.sum()/den.sum()), ci95=np.quantile(vals, [.025,.975]).tolist(),
                        nonzero_games=int(np.count_nonzero(diff)), resamples=int(use.sum()))
        contrasts = {'diverse-native':pair('diverse.net', 'native.net'),
                     'kills.diverse-native':pair('diverse.kills','native.kills')}
        for method in ('native','diverse'):
            contrasts[method+'-raw'] = pair(method+'.net','raw.net')
            contrasts['kills.'+method+'-raw'] = pair(method+'.kills','raw.kills')
            contrasts[method+'-uniform'] = pair(method+'.net',method+'.uniform_net')
            contrasts[method+'.crossfit-raw'] = pair(method+'.crossfit_net','raw.net')
        result[name] = dict(games=int(np.count_nonzero(den)), counts=total, contrasts=contrasts)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pilot', type=Path)
    args = ap.parse_args()
    artifact = args.pilot.read_bytes()
    games = json.loads(artifact)['games']
    print(json.dumps(dict(pilot_sha256=hashlib.sha256(artifact).hexdigest(), games=len(games),
                          decided=sum(g['winner'] is not None for g in games),
                          roots=sum(len(g['roots']) for g in games), decisions=sum(g['decisions'] for g in games),
                          overflow=sum(g['overflow'] for g in games), results=summarize(games)), indent=2, allow_nan=False))

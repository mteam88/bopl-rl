"""Descriptive only. Aggregate applied button runs, not inferred skill use or intent."""
from collections import Counter
import json
from statistics import median

from audit import ART, ARMS, CELLS, PAIRS, SEEDS, audit, closed, require, stem, sha256


def describe(rows):
    counts = Counter()
    engage = []
    idle = []
    outcomes = {'early': Counter(), 'late': Counter()}
    for row in rows:
        b = row['behavior']
        require(b['free_a'] + b['latched_a'] == b['decisions'] > 0 and
                0 <= b['hold_gt0_a'] <= b['free_a'] and 0 <= b['chords_a'] <= b['decisions'] and
                0 <= b['four_plus_a'] <= b['starts_a'] <= b['decisions'] * 3, 'button counts')
        counts.update({k: b[k] for k in ('decisions','free_a','latched_a','chords_a','hold_gt0_a',
                                         'starts_a','four_plus_a')})
        idle.append(b['idle_max_s_a'])
        if b['engage_s'] is not None:
            engage.append(b['engage_s'])
        phase = outcomes['late' if row['ticks'] >= 6960 else 'early']
        phase[{'a':'wins','b':'losses','draw':'draws'}[row['outcome']]] += 1
        if row['outcome'] == 'b':
            death = row['deaths'][0]
            phase['self_env_losses'] += int(bool(death['self'] or death['environment']))
            phase['opponent_death_losses'] += int(bool(death['opponent']))
        counts['pre_cutoff_credit_a'] += row['pre_sd_credited'][0]
        counts['pre_cutoff_credit_b'] += row['pre_sd_credited'][1]
    n = counts['decisions']
    require(len(idle) > 0, 'empty group')
    for phase in outcomes.values():
        phase['net_wins'] = phase['wins'] - phase['losses']
    return dict(games=len(idle), counts=counts, phases=outcomes, latched=counts['latched_a']/n,
                multibutton=counts['chords_a']/n, starts_per_100=100*counts['starts_a']/n,
                commit_given_free=counts['hold_gt0_a']/counts['free_a'] if counts['free_a'] else None,
                sustained_given_start=counts['four_plus_a']/counts['starts_a'] if counts['starts_a'] else None,
                never_close=len(idle)-len(engage), close_median_s=median(engage) if engage else None,
                longest_idle_median_s=median(idle), idle_30s_games=sum(x >= 30 for x in idle))


def report(root):
    stamp = audit(root)['summary_sha256']
    groups, hashes = {}, {}
    for arm in ARMS:
        rows = {seed: [] for seed in SEEDS}
        for cell in CELLS:
            path = root/'panel'/(stem(arm, cell)+'.jsonl')
            raw = path.read_bytes()
            hashes[path.name] = sha256(raw).hexdigest()
            require(hashes[path.name] == json.loads(path.with_suffix('.json').read_bytes())['sha256'], 'raw digest')
            entries = [json.loads(x) for x in raw.splitlines()]
            require(len(entries) == 2 * PAIRS, 'block length')
            rows[cell[0]].extend(entries)
        groups[arm] = {seed: describe(data) for seed, data in rows.items()}
        groups[arm]['all'] = describe(r for data in rows.values() for r in data)
    require(stamp == closed(root), 'closure changed')
    return dict(summary_sha256=stamp, raw_sha256=hashes, descriptive_only=groups)


if __name__ == '__main__':
    print(json.dumps(report((ART/'horizon01').resolve()), indent=2, allow_nan=False))

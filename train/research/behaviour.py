"""Absolute behaviour of run endpoints on the panel (E11-2026-11.md Section 3): per run dir, from its
evals/<endpoint>-{anneal20-26666m,final5-18666m}.games.jsonl. Bot = seat A. A death is a death: no cause split.

    behaviour.py RUN_DIR... [--endpoint anneal]
"""
import argparse, json, statistics
from pathlib import Path

PANEL = ('anneal20-26666m', 'final5-18666m')
SD_TICK = 6960

def measure(run, endpoint):
    rows = []
    for opp in PANEL:
        f = Path(run) / 'evals' / f'{endpoint}-{opp}.games.jsonl'
        if f.exists():
            rows += [json.loads(l) for l in f.open()]
    if not rows:
        return None
    n = len(rows)
    pre = [r for r in rows if r['ticks'] < SD_TICK]
    return dict(
        run=str(run), games=n,
        score=sum((r['outcome'] == 'a') + .5 * (r['outcome'] == 'draw') for r in rows) / n,
        median_s=statistics.median(r['ticks'] for r in rows) / 60,
        reach_sd=1 - len(pre) / n,
        bot_dies_before_sd=sum(r['outcome'] == 'b' for r in pre) / n,
        bot_kills_before_sd=sum(r['outcome'] == 'a' and (r['deaths'][1]['opponent'] > 0 or r['credited'][0] > 0) for r in pre) / n,
        bot_killed_before_sd=sum(r['outcome'] == 'b' and (r['deaths'][0]['opponent'] > 0 or r['credited'][1] > 0) for r in pre) / n,
    )

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+')
    p.add_argument('--endpoint', default='anneal')
    a = p.parse_args()
    cols = ('games', 'score', 'median_s', 'reach_sd', 'bot_dies_before_sd', 'bot_kills_before_sd', 'bot_killed_before_sd')
    print('| run | ' + ' | '.join(cols) + ' |\n|---|' + '---:|' * len(cols))
    for run in a.runs:
        m = measure(run, a.endpoint)
        if m:
            print(f"| {Path(run).name} | " + ' | '.join(f'{m[c]:.3f}' if isinstance(m[c], float) else str(m[c]) for c in cols) + ' |')

if __name__ == '__main__':
    main()

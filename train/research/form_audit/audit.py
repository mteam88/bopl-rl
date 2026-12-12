"""Read-only F01 audit. Standard library only; never imports or runs the simulator/scorer."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'native/artifacts/rl/form01'
SOURCE = ROOT / 'train/research/form_screen'
LEDGER = '8edf1599eebde61a23a8f209a6bce9bc296d0dbaff13acf5974fbe1ea8103717'
SCHEDULE = '5761eb95f7ce55baeff12ad1820ed6919f6fa502d9af46a2143b32dd07d0af1b'
INVOCATION = '50131ef1f9f04e2b8935b046d09efbce'


def digest(file):
    with file.open('rb') as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fixtures():
    # Independent reconstruction: verify that the *first* hash cleared rejection
    # sampling for every draw in this frozen schedule, including order and seeds.
    def index(key, n):
        x = int(sha256(f'F01-20261212-v1/{key}/0'.encode()).hexdigest(), 16)
        assert x // n < (1 << 256) // n
        return x % n

    for track, count in [('negative', 6), ('generalist', 124), ('stress', 60)]:
        ids = sorted(set(range(2, 39)) - {12, 15} - ({26} if track != 'generalist' else set()))
        order = sorted((index(f'{track}/{m}/order', 1 << 256), m) for m in range(124))
        for i, (_, m) in enumerate(order[:count]):
            base = f'{track}/{m}/'
            picks = [ids[index(base + f'slot/{s}', len(ids))] for s in range(6)]
            if track == 'stress':
                picks[i % 6] = 26
            yield dict(track=track, level=m, kits=[picks[:3], picks[3:]],
                       world=index(base + 'world', 1 << 32), sampler=index(base + 'sampler', 1 << 32))


def check_leg(row, seat, leg):
    a, b, first = leg['off'], leg['on'], leg['first']
    for arm in (a, b):
        score, kind, sd = arm['score'], arm['draw_kind'], arm['sd_tick']
        assert score in (0, .5, 1) and (score == .5) == (kind is not None)
        assert kind in (None, 'timeout', 'both-dead', 'neither-won')
        assert arm['timeout'] == (kind == 'timeout')
        assert 0 < arm['ticks'] <= 10800 and (not arm['timeout'] or arm['ticks'] == 10800)
        assert sd is None or 0 <= sd <= arm['ticks']
    assert leg['collapsed'] == (row['track'] == 'generalist' and not first)
    if not first:
        assert a == b
        return
    # Observed properties of this receipt, not assumed requirements for future trials.
    assert row['track'] != 'negative'
    assert first['owners'] == [1 + (seat ^ k) for k, kit in enumerate(row['kits']) if 26 in kit]
    assert len(first['owners']) == 1
    assert 0 <= first['stamp'] <= first['actor'] == first['logits'] <= first['decision'] == first['packet']
    assert first['actor'] == 4 * math.ceil(first['stamp'] / 4)
    assert first['packet'] % 4 == 0 and first['packet'] < min(a['ticks'], b['ticks'])
    if any(x['sd_tick'] is not None and x['sd_tick'] <= first['packet'] for x in (a, b)):
        assert a['sd_tick'] == b['sd_tick']


def summarize(group):
    n = len(group)
    pairs = [row['legs'] for row in group]
    games = [leg for pair in pairs for leg in pair]
    assert len(games) == n * 2 and len({row['level'] for row in group}) == n
    diffs = [[leg['on']['score'] - leg['off']['score'] for leg in pair] for pair in pairs]
    changed = [sum(x != 0 for x in pair) / 2 for pair in diffs]
    net = [sum(pair) / 2 for pair in diffs]

    def ci(xs, low):
        mu = sum(xs) / n
        half = (1 - low) * math.sqrt(math.log(160) / (2 * n))
        return dict(mean=mu, lower=max(low, mu - half), upper=min(1, mu + half))

    def side(key):
        outcomes = [g[key] for g in games]
        return dict(score=sum(o['score'] for o in outcomes) / (2*n),
                    ticks=sum(o['ticks'] for o in outcomes) / (2*n),
                    timeouts=sum(o['timeout'] for o in outcomes),
                    draw_kinds=Counter(o['draw_kind'] for o in outcomes if o['score'] == .5),
                    sd=sum(o['sd_tick'] is not None for o in outcomes))

    stats = dict(maps=n, legs=2*n, collapsed=sum(g['collapsed'] for g in games),
                 affected_legs=Counter(k for g in games for k in g['first'] if k != 'owners'),
                 transitions_off_on=Counter('%g->%g' % (g['off']['score'], g['on']['score']) for g in games),
                 off=side('off'), on=side('on'), delta=ci(net, -1), changed=ci(changed, 0),
                 zero_change_upper=None if any(changed) else 1 - .05 ** (1/n))
    def sd(g, arm):
        return g[arm]['sd_tick'] is not None
    details = dict(maps_by_changed_seats=Counter(int(x*2) for x in changed),
                   drills=sum(26 in sum(row['kits'], []) for row in group),
                   immediate=sum(g['first']['packet'] == g['first']['actor'] for g in games if g['first']),
                   sd_off_on=Counter(f"{int(sd(g,'off'))}->{int(sd(g,'on'))}" for g in games),
                   sd_change_same_score=sum(sd(g,'off') != sd(g,'on') and g['on']['score'] == g['off']['score'] for g in games),
                   ticks_change_same_score=sum(g['on']['ticks'] != g['off']['ticks'] and g['on']['score'] == g['off']['score'] for g in games),
                   timeout_changes=sum(g['off']['timeout'] != g['on']['timeout'] for g in games))
    return stats, details


def journal(rows):
    def messages(field):
        return subprocess.check_output(['journalctl', '--user', f'{field}={INVOCATION}', '-o', 'cat', '--no-pager'])
    launcher = messages('USER_INVOCATION_ID').decode()
    assert '/bin/bash -euc' in launcher and '--full' in launcher and 'mv -n' in launcher and 'F01.json' in launcher
    log = messages('_SYSTEMD_INVOCATION_ID')
    assert sha256(log).hexdigest() == '745414045f767a092cc1292deab30a773d4927781c8aeee7c93ad79782a2dd91'
    end, warnings = 0, Counter()
    for line in log.decode().splitlines():
        if match := re.match(r'F01 (\d+) / 190 CPU seconds', line):
            end += 10
            assert int(match[1]) == end
        elif 'overflow' in line:
            assert all(g['collapsed'] and 26 not in sum(r['kits'], []) for r in rows[end:end+10] for g in r['legs'])
            warnings[f'{end+1}-{end+10}'] += 1
    assert end == 190
    print('Native overflow warning lines by block (1-based):', warnings)


def main():
    if not __debug__ or sys.argv[1:] not in ([], ['--journal']):
        raise SystemExit('Run python3 -B audit.py [--journal] without -O')
    assert digest(RUN / 'freeze.sha256') == '71c230f1946f8dda0866fe50d9ebabf0e8b6d91af4570bd02254ab586b7ea41d'
    for line in (RUN / 'freeze.sha256').read_text().splitlines():
        expected, path = line.split()
        assert digest(ROOT / path) == expected, path
    data = (RUN / 'F01.json').read_bytes()
    assert sha256(data).hexdigest() == LEDGER
    j = json.loads(data)
    assert j['protocol'] == 'F01' and 0 < j['cpu_seconds'] < 3300
    assert json.loads((SOURCE / 'pins.json').read_text()) == j['sha256']
    for path, expected in j['sha256'].items():
        assert digest(ROOT / path) == expected, path
        if path.endswith('.bin.json'):
            meta = json.loads((ROOT / path).read_text())
            cfg = meta['config']
            assert meta['weights_sha256'] == j['sha256'][path[:-5]] and cfg['weights'] == 'ema'
            assert meta['architecture'] == 'bopl-v4-mingru' and meta['precision'] == 'float32'
            assert meta['obs_size'] == 4836 and meta['action_sizes'] == [256, 16, 5]
            assert meta['v4_shape']['ablate'] == cfg['v4_shape']['ablate'] == 112
            assert cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == 9
            assert not any(cfg.get(k) for k in ('single_slot_only', 'no_idle_hold', 'renewable_hold'))
    rows, design = j['rows'], list(fixtures())
    assert sha256(json.dumps(design, sort_keys=True).encode()).hexdigest() == j['schedule_sha256'] == SCHEDULE
    for r, fixture in zip(rows, design, strict=True):
        assert {k: v for k, v in r.items() if k != 'legs'} == fixture and len(r['legs']) == 2
        for seat, g in enumerate(r['legs']):
            check_leg(r, seat, g)
    assert all(len({r[k] for r in rows}) == 190 for k in ('world', 'sampler'))
    groups = {t: [r for r in rows if r['track'] == t] for t in ('generalist', 'stress')}
    for i, role in enumerate(('candidate', 'opponent')):
        subset = [r for r in groups['stress'] if 26 in r['kits'][i]]
        assert Counter(r['kits'][i].index(26) for r in subset) == {0:10, 1:10, 2:10}
        assert any('actor' in g['first'] for r in subset for g in r['legs'])
        groups[f'stress_{role}_descriptive'] = subset
    assert groups.keys() == j['summaries'].keys()
    for name, group in groups.items():
        stats, details = summarize(group)
        assert stats == j['summaries'][name], name
        print(name, json.dumps(dict(**stats, **details), sort_keys=True))
    if '--journal' in sys.argv:
        journal(rows)
    print('PASS:', len(j['sha256']), 'input pins,', len(rows), 'map scenarios,', j['cpu_seconds'], 'CPU s')


if __name__ == '__main__':
    main()

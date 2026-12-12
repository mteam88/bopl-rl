"""Exploratory accounting for two CLOSED four-kit response panels. No simulator."""
from collections import Counter, defaultdict
import json
from math import sqrt, isclose
from pathlib import Path
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer_audit import audit as tx

d = tx.d
require = d.require
RECEIPTS = {
    'D01': '8804cb6ab63d173eee24130ca22526e7ae5b99c1435a9f3c5abfde332aefc400',
    'TX01': 'cb3e159ca63cdf1d0599eb13b0ced45809b0b8237b02a072d0fe28915783fe65',
}
TX_PIN = '9af65666e82d7fbf56b71f9c26cd7aba107da8b773ed13a48cf912563c6f26f4'
TYPES = (*sorted(d.CAUSES), 'none', 'multiple')


def load():
    for name, folder, check in (
        ('D01', d.RL/'defense01/gate', d.audit(d.RL)),
        ('TX01', d.RL/'response_transfer01', tx.audit('TX01', TX_PIN)),
    ):
        receipt = d.record(folder/'receipt.json')
        require(d.digest(d.canonical(receipt)) == check['receipt_sha256'] == RECEIPTS[name], 'seal')
        for stem, block in sorted(receipt['blocks'].items()):
            data = (folder/(stem+'.jsonl')).read_bytes()
            require(d.digest(data) == block['sha256'], 'block changed')
            if name == 'D01':
                *_, index, arm = stem.split('_')
                k, rotation, rival = int(index) % 4, 0, '142b'
            else:
                kit, tag, rival, arm = stem.split('_')
                k, rotation = int(kit[1:]), int(tag[1:])
            original = d.KITS[k]
            for line in data.splitlines():
                row = json.loads(line, object_pairs_hook=d.unique)
                require(row['a_kit'] == original[rotation:]+original[:rotation], 'rotation')
                yield name, k, rotation, rival, arm, row


def defeated(record):
    counts = record['deaths'][int(record['outcome'] == 'a')]
    n = sum(counts[k] for k in d.CAUSES)
    if n != 1:
        return 'none' if n == 0 else 'multiple'
    return next(k for k in d.CAUSES if counts[k])


def singles(buttons, chords, decisions):
    """Sharp bounds on # decisions with exactly one ability bit, ignoring jump."""
    require(len(buttons) == 3 and all(type(x) is int and 0 <= x <= decisions
                                    for x in [*buttons, chords]), 'counts')
    # Every chord consumes at least two bits and at most one of each slot.
    # Excess over C for any slot must be singles. At most N-C singles fit.
    lo = sum(max(0, b-chords) for b in buttons)
    hi = min(sum(buttons)-2*chords, decisions-chords)
    require(lo <= hi, 'impossible button totals')
    return lo, hi


SECONDS = (5, 10, 20, 40, 80)


def timing(w, l, t):
    x = {}
    for sec in SECONDS:
        early = t <= 60*sec
        x[f'win{sec}'] = w*early
        x[f'loss{sec}'] = l*early
        x[f'net{sec}'] = (w-l)*early/2
        x[f'tail{sec}'] = (w-l)*(not early)/2
    return x


def metrics(row):
    b = row['behavior']
    n, c = b['decisions'], b['chords_a']
    jump, *ab = b['buttons_a']
    require(n > 0 and n == b['free_a']+b['latched_a'] and 0 <= b['hold_gt0_a'] <= b['free_a'], 'clock')
    lo, hi = singles(ab, c, n)
    slot = row['a_kit'].index(2)
    w, l = int(row['outcome'] == 'a'), int(row['outcome'] == 'b')
    t = row['ticks']
    x = dict(games=1, score=(1+w-l)/2, win=w, loss=l, draw=1-w-l, ticks=t,
             engaged10=int(b['engage_s'] is not None and b['engage_s'] <= 10),
             credited_win=w*int(row['credited'][0] > 0),
             jump=jump/n, dash=ab[slot]/n, chord=c/n,
             single_min=lo/n, single_max=hi/n,
             starts=b['starts_a']/n, reach_four=b['four_plus_a']/n,
             hold_game=int(b['hold_gt0_a']>0), latch=b['latched_a']/n,
             ability_bits=sum(ab)/n)
    for i, count in enumerate(ab):
        x['slot'+str(i+1)] = count/n
    x.update(timing(w,l,t))
    # Score minus .5 is exactly the sum of these signed terms. No conditioning on wins.
    category = defeated(row) if w+l else None
    for key in TYPES:
        x['win_'+key] = w*int(category == key)
        x['loss_'+key] = l*int(category == key)
        x['contrib_'+key] = (x['win_'+key]-x['loss_'+key])/2
    return x


def compare(maps, n):
    require(set(maps) == set(range(d.MAPS)), 'maps')
    for g in maps.values():
        require(set(g) == set(d.ARMS) and all(g[a]['games'] == n for a in d.ARMS), 'denominators')
    table = {}
    for key in sorted(maps[0]['base'].keys()-{'games'}):
        by_arm = {a: [maps[m][a][key]/n for m in range(d.MAPS)] for a in d.ARMS}
        r1, r2, base = (by_arm[a] for a in ('r12881','r13137','base'))
        values = [(a+b)/2-z for a,b,z in zip(r1,r2,base,strict=True)]
        table[key] = {**{a:mean(seq) for a,seq in by_arm.items()}, 'delta':mean(values),
                      'half95':1.96*stdev(values)/sqrt(d.MAPS)}
    for key, offset in [('delta',0), *[(a,.5) for a in d.ARMS]]:
        require(isclose(sum(table['contrib_'+k][key] for k in TYPES)+offset,
                        table['score'][key], abs_tol=1e-12), 'score decomposition')
        for sec in SECONDS:
            require(isclose(table[f'net{sec}'][key]+table[f'tail{sec}'][key]+offset,
                            table['score'][key], abs_tol=1e-12), 'time decomposition')
    return dict(games_each=n*d.MAPS, metrics=table)


def report():
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    totals = defaultdict(Counter)
    for name,k,rot,rival,arm,row in load():
        panel = 'D' if name == 'D01' else 'original' if rot == 0 else 'rotated'
        x = metrics(row)
        b = row['behavior']
        totals[panel+'/'+arm].update({key:b[key] for key in
              ('decisions','chords_a','hold_gt0_a','latched_a','starts_a','four_plus_a')})
        for label in (panel, f'{panel}/kit{k}', f'{panel}/{rival}/t{rot}'):
            groups[label][row['map']][arm].update(x)
    sizes = {'D':32,'original':16,'rotated':32}
    require(len(groups)==22, 'strata')
    panels = {}
    for key, maps in sorted(groups.items()):
        n = sizes[key.split('/')[0]]
        if '/kit' in key or (key.startswith('rotated/') and '/t' in key):
            n //= 4
        elif key.startswith('original/'):
            n //= 2
        panels[key] = compare(maps, n)
    require(sum(panels[k]['games_each'] for k in sizes)*3 == 29760, 'games')
    return dict(receipts=RECEIPTS, counts=totals, panels=panels)


if __name__ == '__main__':
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))

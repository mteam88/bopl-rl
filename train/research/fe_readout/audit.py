"""Read-only FE01 development reconstruction. No trainer, game or original scorer imports."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, zip_longest
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RL = ROOT / 'native/artifacts/rl'
FE_PIN = 'ddfea6a54c5df070954c728be984dc0225e7c6fcfcbd7a3f1681c94633ae0312'
T01 = {'inputs.json': 'efbb88f2a558e5ccb8c02bde374ee943cae9b643fd463f5388b57485adef870d',
       'games.jsonl': '6dbcb11657af7d4dc2095c4f796312dd08194fc778b405d2641df4fec10f7a8d',
       'receipt.json': 'fb99d45232a0741b113bf76dcbeb26ba21bb2765b459f6ade830b9bf3c289c87'}
MAPS = np.random.Generator(np.random.PCG64(82481031)).permutation(124)[:80].tolist()
ORDERS = list(permutations([1, 2, 3]))
ARMS = ('R', 'T1', 'T', 'U1', 'U')
CONTRASTS = {
    'T-R': (-1, 0, 1, 0, 0), 'T1-R': (-1, 1, 0, 0, 0), 'T-T1': (0, -1, 1, 0, 0),
    'U-R': (-1, 0, 0, 0, 1), 'U1-R': (-1, 0, 0, 1, 0), 'U-U1': (0, 0, 0, -1, 1),
    'T-U': (0, 0, 1, 0, -1), 'T1-U1': (0, 1, 0, -1, 0),
    'repeat_ranking': (0, -1, 1, 1, -1), 'first_minus_repeat_lift': (-1, 2, -1, 0, 0),
    'first_minus_repeat_ranking': (0, 2, -1, -2, 1),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    values = dict(items)
    check(len(values) == len(items), 'duplicate key')
    return values


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def fingerprint(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def sealed(path, seal):
    check(fingerprint(seal) and not path.is_symlink(), 'unsafe digest or link')
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == seal, f'changed {path.name}')
    return raw


def closed(fe, seal):
    # The external journal seal must be supplied and match before reading the inputs or ledger.
    check(fingerprint(seal) and not fe.is_symlink(), 'external FE01 seal required')
    receipt = decode(sealed(fe/'receipt.json', seal))
    check(set(receipt) == {'cpu', 'pin', 'games'} and receipt['pin'] == FE_PIN and
          0 < receipt['cpu'] < 3600 and fingerprint(receipt['games']), 'invalid FE01 closure')
    plan = decode(sealed(fe/'inputs.json', FE_PIN))
    files = {p.name:sha256(p.read_bytes()).hexdigest() for p in (HERE.parent/'first_effect').iterdir()
             if p.suffix in {'.md', '.sh', '.py'}}
    check(plan == dict(archive=T01, maps=MAPS, code=files, cpu=3600, bootstrap=[82641139, 20000]),
          'FE01 plan or code drift')
    return receipt, sealed(fe/'games.jsonl', receipt['games'])


def development(plan, raw):
    fixtures = plan['fixtures']
    lines = raw.splitlines()
    check(len(lines) == 2*len(fixtures) == 1984, 'archive length')
    # Filter using immutable schedule position, never a field of an untrusted outcome row.
    for j, f in enumerate(fixtures):
        if f['level'] in MAPS:
            for i in (2*j, 2*j+1):
                yield i, f, decode(lines[i])


def tape(policy, side):
    return np.random.Generator(np.random.PCG64([82461000, policy, side, 917])).integers(0, 6, 2700)


def switches(r, f, side, arm, draws, once=False):
    kits = [f['mine'], f['theirs']]
    if side:
        kits.reverse()
    check([r['level'], r['seed'], r['side'], r['kits']] == [f['level'], f['seed'], side, kits], 'fixture')
    ticks, n, sd = r['ticks'], r['decisions'], r['sd']
    check(0 < ticks <= 10800 and n == (ticks+3)//4 and 0 <= sd <= ticks and (sd == ticks or sd % 4 == 0)
          and r['flags'] == (7 if ticks == 10800 else 5) and len(r['players']) == 2
          and r['overflow'] >= 0 and fingerprint(r['history']), 'terminal')
    logs = r['losses']
    branches = n + 3*len(logs) if arm != 'R' else 0
    check((arm != 'R' or not logs) and branches == r['branches'] and
          branches <= r['fork_ticks'] <= 24*branches, 'forecast accounting')
    used, last = [], -1
    for entry in logs:
        i, s, chosen = entry
        check(type(i) is int and last < i < n and len(s) == 4 and s[0] == -1 and
              all(type(v) is int and -1 <= v <= 1 for v in s), 'invalid root')
        last = i
        want = 0
        if max(s) >= 0 and not (once and used):
            order = ORDERS[draws[i]]
            want = order[0] if arm == 'U' else next(j for j in order if s[j] == max(s))
            used.append(entry)
        check(type(chosen) is int and chosen == want, 'choice mismatch')
    return used


def paths(changed):
    # Partition by first selection. All arms in a partition must have the same next eligibility.
    by_pick = defaultdict(list)
    for arm in 'TU':
        if changed[arm]:
            by_pick[changed[arm][0][2]].append(arm)
    todo = {}
    for members in by_pick.values():
        seconds = [changed[a][1][:2] if len(changed[a]) > 1 else None for a in members]
        check(all(v == seconds[0] for v in seconds), 'second eligibility')
        if seconds[0] is not None:
            todo[''.join(members)] = seconds[0]
    return todo


def expand(group, f, side, item, controls):
    check(set(group) == set('RTU'), 'archive arms')
    draws = tape(f['policy'], side)
    changed = {a:switches(r, f, side, a, draws) for a,r in group.items()}
    for t,u in zip_longest(group['T']['losses'], group['U']['losses']):
        check(t and u and t[:2] == u[:2], 'forecast prefix')
        if t[2] != u[2]:
            break
    else:
        check(group['T'] == group['U'], 'identical choices but different trajectories')
    if not changed['T']:
        check(all(group['R'][k] == group['T'][k] for k in ('history','ticks','players','sd','flags','overflow')),
              'unmodified raw history')
    control = ''
    for a in 'TU':
        key = (f['track'], side, a, len(changed[a]))
        if key[-1] < 2 and key not in controls:
            control += a
            controls.add(key)
    todo = paths(changed)
    joined = dict(group, T1=group['T'], U1=group['U'])
    if not (control or todo):
        check(item is None, 'unexpected continuation')
        return joined, todo
    check(isinstance(item, dict) and set(item) == {'root','control','missing'} and
          item['control'] == control and set(item['missing']) == set(todo), 'missing path or control')
    check(fingerprint(item['root']) if changed['T'] else item['root'] is None, 'root commitment')
    for label, (second, scores) in todo.items():
        entry = item['missing'][label]
        check(set(entry) == {'row','second'} and fingerprint(entry['second']), 'second commitment')
        r = entry['row']
        for a in label:
            used = switches(r, f, side, a, draws, once=True)
            prefix = [x for x in group[a]['losses'] if x[0] < second] + [[second, scores, 0]]
            check(used == changed[a][:1] and r['losses'][:len(prefix)] == prefix, 'second divergence')
            joined[a+'1'] = r
    return joined, todo


def pairs(plan, original, new):
    controls, counts, strata, groups = set(), Counter(), Counter(), []
    for (i,f,g), line in zip(development(plan, original), new.splitlines(), strict=True):
        j, item = decode(line)
        check(type(j) is int and j == i, 'ledger order')
        side = i % 2
        joined, todo = expand(g, f, side, item, controls)
        counts.update(todo.keys())
        strata[f['level'], f['track'], side] += 1
        groups.append((f['level'], f['track'], side, joined))
    check(strata == Counter({(m,t,s):4 for m in MAPS for t in ('generalist','stress') for s in range(2)}),
          'development strata')
    check(len(groups) == 1280 and len(controls) == 16 and counts['T']+counts['TU'] == 298 and
          sum(counts.values()) == 381, 'path counts')
    return groups, dict(paths=counts, controls=len(controls))


def half(r):
    mine, other = (int(bool(r['players'][p] & 2)) for p in (r['side'], 1-r['side']))
    return 1 if r['flags'] & 2 else 1 + mine - other


def summarize(groups, maps=MAPS, draws=20000):
    # Bootstrap whole map totals for all arms together; contrast only AFTER resampling.
    totals = np.zeros((len(maps), len(ARMS), 4), dtype=np.int64)
    split = defaultdict(Counter)
    windows = {a:dict(roots=0,raw=0,losses=0,averted=0,induced=0) for a in ARMS[1:]}
    stats = {a:dict(wld=[0,0,0], ticks=0, late=0, sd=0, timeout=0, overflow_games=0, switches=0)
             for a in ARMS}
    transition = {k:np.zeros((3,3),dtype=np.int64) for k in CONTRASTS if '-' in k}
    for m, track, side, game in groups:
        pts = {a:half(game[a]) for a in ARMS}
        for k, grid in transition.items():
            after, before = k.split('-')
            grid[pts[before],pts[after]] += 1
        for j,a in enumerate(ARMS):
            r, v, s = game[a], pts[a], stats[a]
            ticks = r['ticks']
            sd, late, to = r['sd'] > 0, ticks >= 6960, ticks == 10800
            s['wld'][{2:0,0:1,1:2}[v]] += 1
            s['ticks'] += ticks
            s['sd'] += sd
            s['late'] += late
            s['timeout'] += to
            s['overflow_games'] += r['overflow'] > 0
            s['switches'] += sum(j != 0 for _,_,j in r['losses'])
            totals[maps.index(m),j] += [v, 1 if late else v, 1 if sd else v, 2*to]
            for label in (track,str(side)):
                split[label][a] += v
        first = next((4*i for i,_,j in game['T']['losses'] if j), None)
        if first is not None:
            check(all(game[a]['ticks'] > first for a in ARMS), 'root after terminal')
            lost = {a:pts[a] == 0 and game[a]['ticks']-first <= 24 for a in ARMS}
            for a,d in windows.items():
                d['roots'] += 1
                d['raw'] += lost['R']
                d['losses'] += lost[a]
                d['averted'] += lost['R'] and not lost[a]
                d['induced'] += lost[a] and not lost['R']
    n = len(groups)
    for s in stats.values():
        w,l,d = s['wld']
        check(w+l+d == n, 'WLD')
        s['score'] = (w+.5*d)/n
        s['ticks'] /= n
    rng = np.random.Generator(np.random.PCG64(82641139))
    weights = rng.multinomial(len(maps), np.full(len(maps), 1/len(maps)), size=draws)
    resampled = (weights @ totals.reshape(len(maps),-1)).reshape(draws,len(ARMS),4)
    effects = {}
    for k, coeffs in CONTRASTS.items():
        sim = np.einsum('ijk,j->ik',resampled,coeffs)/(2*n)
        ci = np.percentile(sim,[2.5,97.5],axis=0,method='linear')
        delta = coeffs @ totals.sum(axis=0)/(2*n)
        result = {label:dict(delta=float(delta[j]), ci95=ci[:,j].tolist())
                  for j,label in enumerate(('score','late_draw','sd_draw','timeout'))}
        for label, x in split.items():
            result[label] = sum(c*x[a] for a,c in zip(ARMS,coeffs,strict=True))/n
        effects[k] = result
    for k, grid in transition.items():
        check(grid.sum() == n and sum((j-i)*int(grid[i,j]) for i,j in np.ndindex(3,3))/(2*n)
              == effects[k]['score']['delta'], 'score transition')
    summary = dict(n=n,arms=stats,effects=effects,windows=windows)
    return summary, {k:v.tolist() for k,v in transition.items()}


def agree(actual, target, path='summary'):
    check(type(actual) is type(target), f'{path} type')
    if isinstance(actual,dict):
        check(actual.keys() == target.keys(), f'{path} keys')
        for key in actual:
            agree(actual[key], target[key], f'{path}.{key}')
    elif isinstance(actual,list):
        for i,(x,y) in enumerate(zip(actual,target,strict=True)):
            agree(x,y,f'{path}[{i}]')
    elif isinstance(actual,float):
        check(math.isfinite(actual) and abs(actual-target) < 1e-13, f'{path} float')
    else:
        check(actual == target, f'{path} value')


def audit(seal, reference=None):
    fe = RL/'first_effect01'
    receipt, new = closed(fe,seal)
    old = {name:sealed(RL/'tactical01'/name, digest) for name,digest in T01.items()}
    baseline = decode(old['receipt.json'])
    check(baseline['inputs'] == baseline['pin'] == T01['inputs.json'] and
          baseline['games'] == T01['games.jsonl'], 'archive receipt chain')
    groups, counts = pairs(decode(old['inputs.json']),old['games.jsonl'],new)
    summary, transitions = summarize(groups)
    if reference is not None:
        agree(summary, reference)
    check(closed(fe,seal) == (receipt,new), 'FE closure changed')
    return dict(pin=FE_PIN,seal=seal,ledger=receipt['games'],archive=T01,**counts,report=summary,
                compared=reference is not None,transitions_before_after_LDW=transitions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--seal',required=True)
    parser.add_argument('--compare-stdin',action='store_true',help='read original verify JSON from stdin')
    args = parser.parse_args()
    check(sys.dont_write_bytecode and os.sched_getaffinity(0) == {7} and os.nice(0) == 19 and
          os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.listdir('/proc/self/task')) == 1 and
          all(os.environ.get(k+'_NUM_THREADS') == '1' for k in ('OPENBLAS','MKL','OMP','RAYON','NUMEXPR')),
          'use CPU 7 nice 19, -B, single-threaded, CUDA hidden')
    result = audit(args.seal, decode(sys.stdin.buffer.read()) if args.compare_stdin else None)
    print(json.dumps(result,sort_keys=True,indent=2,allow_nan=False))

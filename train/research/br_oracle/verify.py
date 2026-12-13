"""Reconstruct the closed BR01 six-unit simulator panel. Never invoke on a live job."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import sqrt
import os
from pathlib import Path
import re
from statistics import stdev
import sys

import numpy as np

from assignment import (COMMON, PANEL_PIN, PATHS, PROBES, RIVALS, SCHEDULE, SEEDS, TRAIN_PIN,
                        batches, canonical, check, digest, fingerprint)

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT/'native/artifacts/rl/br01/panel'
HEX = re.compile('[0-9a-f]{64}')
PROTOCOL = 'BR01-replication'
GATE = 'strided-fp32-exact-v1'
VALUES = {'a':1, 'draw':0, 'b':-1}  # signed half-points relative to a draw


def parse(raw):
    def unique(pairs):
        d = dict(pairs)
        check(len(d) == len(pairs), 'duplicate JSON key')
        return d

    def invalid(_):
        raise ValueError('nonfinite JSON number')

    def number(x):
        y = float(x)
        return y if abs(y) < float('inf') else invalid(x)

    return json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                      parse_constant=invalid, parse_float=number)


def hashed(path, wanted):
    check(type(wanted) is str and HEX.fullmatch(wanted), 'bad SHA-256 for '+path.name)
    check(not path.is_symlink() and path.is_file(), 'missing or linked '+path.name)
    raw = path.read_bytes()
    check(digest(raw) == wanted, 'digest mismatch: '+path.name)
    return raw


def document(path, wanted):
    raw = hashed(path, wanted)
    obj = parse(raw)
    check(type(obj) is dict and canonical(obj) == raw, 'noncanonical '+path.name)
    return obj


def roster(plan, endpoint_pin):
    spec = plan['spec']
    check(plan.keys() == {'pin','models','parity','spec'} and plan['pin'] == PANEL_PIN
          and digest(canonical(spec)) == PANEL_PIN, 'panel pin')
    check(spec['trainer'] == TRAIN_PIN and spec['protocol'] == PROTOCOL and spec['gate'] == GATE,
          'wrong protocol, trainer or gate')
    actual = fingerprint()
    check(actual['schedule_sha256'] == SCHEDULE, 'task bytes differ from registration')
    check(canonical(actual) == canonical({k:spec['panel'][k] for k in actual}), 'assignment metadata')
    models = plan['models']
    check(models.keys() == PATHS.keys() and all(type(p) is list and len(p) == 2 and
          all(type(v) is str and HEX.fullmatch(v) for v in p) for p in models.values())
          and len({p[0] for p in models.values()}) == 11, 'actor identities')
    check(spec['historical'] == {k:models[k] for k in ('base', *RIVALS)}, 'historical actor')
    endpoint_hash = digest(canonical({s:models[f'g{s}'] for s in SEEDS}))
    if endpoint_pin is not None:
        check(endpoint_pin == endpoint_hash, 'training endpoint digest')
    expected = {}
    for a, b, seed in PROBES:
        key = a+'/'+b
        steps = plan['parity'][key]['steps_per_seat']
        check(type(steps) is int and 2 <= steps <= 64, 'parity length')
        expected[key] = dict(a=models[a], b=models[b], seed=seed, gate=GATE, device='cuda',
                             steps_per_seat=steps, rows=496*steps, max_abs=0.0)
    check(canonical(expected) == canonical(plan['parity']), 'parity receipts')
    return endpoint_hash


def outcome(row):
    t, winner, kind = row['ticks'], row['outcome'], row['draw_kind']
    check(type(t) is int and 1 <= t <= 10800 and winner in VALUES and
          (kind in ('both-dead','timeout','neither-won') if winner == 'draw' else kind is None)
          and (kind == 'timeout') == (t == 10800), 'ending or timeout')
    b = row['behavior']
    n = (t + 3)//4
    check(all(type(b[k]) is int and 0 <= b[k] <= n for k in
              ('decisions','free_a','free_b','latched_a','latched_b'))
          and b['free_a']+b['latched_a'] == n == b['decisions'] == b['free_b']+b['latched_b'],
          'repeat-four accounting')
    return VALUES[winner], t


def decode(raw, label, opts, tasks, stream):
    a, b = label['pilot'], label['rival']
    paths = dict(a=str(ROOT/PATHS[a]), b=str(ROOT/PATHS[b]), seed_base=opts['seed_base'])
    arrays = np.zeros((124, 2, 2), dtype=np.int32)  # map, pilot seat, (signed result, ticks)
    for task, line in zip(tasks, raw.splitlines(), strict=True):
        row = parse(line)
        expected = task | paths
        check(canonical({k:row[k] for k in expected}) == canonical(expected), 'task or actor path')
        v, t = outcome(row)
        m, side = task['map'], task['side']
        check(not arrays[m,side,1], 'duplicate map-seat')
        arrays[m,side] = v, t
        slots = task['kits']
        other = slots[:3] if side else slots[3:]
        fid = digest(canonical([m, task['seed'], task['a_kit'], other]))
        stream.update(canonical(dict(label, map=m, seat=side, fixture=fid, score=(v+1)/2,
                                     ticks=t, timeout=t == 10800, sudden_death=t >= 6960)))
    check(np.all(arrays[:,:,1] > 0), 'missing map-seat')
    losses, draws, wins = map(int, np.bincount(arrays[:,:,0].ravel()+1, minlength=3))
    block = dict(wins=wins, draws=draws, losses=losses, games=248, pairs=124,
                 delay_a=0, delay_b=0, sha256=digest(raw))
    return arrays, block


def read_games(folder, blocks):
    # Deterministic mapping onto a rectangular tensor. Unplayed kin blocks remain zero.
    games = np.zeros((6,12,4,2,124,2,2), dtype=np.int32)
    todo = list(batches())
    names = {name for name, *_ in todo}
    check(len(todo) == len(names) == 384 and blocks.keys() == names and
          {x.name for x in folder.glob('*.jsonl')} == {n+'.jsonl' for n in names}, 'batch inventory')
    stream = sha256()
    for name, label, opts, tasks in todo:
        raw = hashed(folder/(name+'.jsonl'), blocks[name]['sha256'])
        try:
            rows, proof = decode(raw, label, opts, tasks, stream)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'{name}: {exc}') from exc
        check(canonical(proof) == canonical(blocks[name]), 'block receipt: '+name)
        u = SEEDS.index(label['seed'])
        games[u,label['block'],RIVALS.index(label['rival']),int(label['pilot'] != 'base')] = rows
    check(np.count_nonzero(games[...,1]) == 95232, 'game count')
    return games, stream.hexdigest()


def counts(values):
    losses, draws, wins = map(int, np.bincount(values.ravel()+1, minlength=3))
    return dict(losses=losses, draws=draws, wins=wins)


def summarize(cell):
    values, ticks = cell[...,0], cell[...,1]
    n = ticks.size
    late = int((ticks >= 6960).sum())
    timeouts = int((ticks == 10800).sum())
    rates = dict(score=F(n+int(values.sum()), 2*n),
                 late_as_draw=F(n+int(values[ticks < 6960].sum()), 2*n),
                 late_rate=F(late,n), timeout_rate=F(timeouts,n))
    return (dict(counts(values), games=n, late=late, timeouts=timeouts,
                 mean_ticks=int(ticks.sum())/n, **floats(rates)), rates)


def floats(rates):
    return {k:float(v) for k,v in rates.items()}


def decision(deltas, pooled):
    check(len(deltas) == 6, 'not six units')
    center = float(sum(deltas)/6)
    sd = stdev(deltas)
    radius = 2.0150483733330233 * sd / sqrt(6)
    lo, hi = center-radius, center+radius
    signs = sum(v > 0 for v in deltas)
    recoded = pooled['primary']['late_as_draw']
    checks = dict(lower=lo > 0, signs=signs >= 5, late_as_draw=recoded > 0)
    for rival in RIVALS:
        r = pooled[rival]
        if rival in ('k2','r2'):
            checks[rival+'_positive'] = r['score'] > 0
        checks[rival+'_late'] = r['late_rate'] <= F(1,20)
        checks[rival+'_timeout'] = r['timeout_rate'] <= F(1,100)
    passed = all(checks.values())
    return dict(mean=center, sd=sd, lower95=lo, upper95=hi, positive=signs, all_six=signs == 6,
                late_as_draw=float(recoded), checks=checks, replicated=passed,
                below_margin=hi < .02, review_mix=passed and hi >= .02)


def rebuild(games, scored, receipt_sha):
    units, per_seed = {}, []
    for s, unit in zip(SEEDS, games, strict=True):
        # block, rival, pilot, map, physical seat, metric -> pilot first
        x = np.moveaxis(unit, 2, 0)
        primary, common = x[:,:,:2], x[:,COMMON]
        subsets = dict(primary=primary, matched=common[:,:,:2], lineage=common[:,:,2:],
                       random=primary[:,:6], authored=primary[:,6:],
                       seat0=primary[...,0,:], seat1=primary[...,1,:],
                       k2=x[:,:,0], r2=x[:,:,1], **{'70b':common[:,:,2], 's2':common[:,:,3]})
        totals, deltas, early = {}, {}, {}
        for tag, pair in subsets.items():
            check(np.all(pair[...,1] > 0), 'empty game in '+tag)
            (b, rb), (g, rg) = map(summarize, pair)
            totals[tag] = {'base':b, f'g{s}':g}
            deltas[tag] = {k:rg[k]-rb[k] for k in rb}
        for actor, cells in zip(('base',f'g{s}'), primary, strict=True):
            check(cells[...,1].size == 5952, 'primary unit size')
            early[actor] = dict(starts=5952, **counts(cells[...,0][cells[...,1] <= 600]))
        per_seed.append(deltas)
        units[str(s)] = dict(counts=totals, deltas={k:floats(v) for k,v in deltas.items()},
                             primary_through_600=early)
    pooled = {tag:{k:sum(d[tag][k] for d in per_seed)/6 for k in rates}
              for tag,rates in per_seed[0].items()}
    gaps = [d['lineage']['score']-d['matched']['score'] for d in per_seed]
    return dict(protocol=PROTOCOL, games=95232, worlds=8928, scored_sha256=scored, by_seed=units,
                decision=decision([d['primary']['score'] for d in per_seed], pooled),
                differences={k:floats(v) for k,v in pooled.items()}, pin=PANEL_PIN,
                receipt_sha256=receipt_sha,
                lineage_minus_matched=dict(mean=float(sum(gaps)/6), units=list(map(float,gaps))))


def verify(folder, summary_pin, endpoint_pin=None):
    # First file read: authenticate the external closure, then walk only its digest chain.
    summary = document(folder/'summary.json', summary_pin)
    check(summary['pin'] == PANEL_PIN and summary['protocol'] == PROTOCOL, 'not BR01 replication')
    receipt = document(folder/'receipt.json', summary['receipt_sha256'])
    check(receipt.keys() == {'allocation','blocks'}, 'receipt schema')
    plan = document(folder/'plan.json', receipt['allocation'])
    endpoint_hash = roster(plan, endpoint_pin)
    games, scored = read_games(folder, receipt['blocks'])
    report = rebuild(games, scored, summary['receipt_sha256'])
    if canonical(report) != canonical(summary):
        changed = sorted(k for k in report.keys() | summary.keys() if k not in report or k not in summary
                         or canonical(report[k]) != canonical(summary[k]))
        raise ValueError('summary not reproduced: '+', '.join(changed))
    # Catch drift during reconstruction without retaining a copy of every raw file.
    for name, block in receipt['blocks'].items():
        hashed(folder/(name+'.jsonl'), block['sha256'])
    check({x.name for x in folder.glob('*.jsonl')} == {n+'.jsonl' for n in receipt['blocks']},
          'batch inventory changed')
    for name, wanted in (('summary', summary_pin), ('receipt', summary['receipt_sha256']),
                         ('plan', receipt['allocation'])):
        hashed(folder/(name+'.json'), wanted)
    return dict(summary_sha256=summary_pin, receipt_sha256=summary['receipt_sha256'],
                allocation=receipt['allocation'], scored_sha256=scored, schedule_sha256=SCHEDULE,
                endpoints_sha256=endpoint_hash, endpoints_externally_bound=endpoint_pin is not None,
                games=report['games'], worlds=report['worlds'], decision=report['decision'],
                differences=report['differences'], lineage_minus_matched=report['lineage_minus_matched'],
                primary_by_seed={k:v['deltas']['primary'] for k,v in report['by_seed'].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--summary-sha256', required=True)
    parser.add_argument('--endpoints-sha256')
    args = parser.parse_args()
    if not HEX.fullmatch(args.summary_sha256) or (args.endpoints_sha256 is not None and
                                               not HEX.fullmatch(args.endpoints_sha256)):
        parser.error('expected external lowercase SHA-256')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('hide CUDA first')
    try:
        result = verify(DEST, args.summary_sha256, args.endpoints_sha256)
    except (OSError, TypeError, KeyError, ValueError, RecursionError, AttributeError) as exc:
        sys.exit('not verified: '+str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()

"""TX01: matched D01 responders on changed rivals and rotated kits. See README.md."""
import argparse
from collections import defaultdict
import fcntl
from hashlib import sha256
from itertools import combinations_with_replacement
import os
from pathlib import Path
import random
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from defense import panel as p, score as s, trial as d
from response import run as rsp
from response.run import canonical, digest, read, require
from transfer_panel.fixture import gpu

D01 = '5841b13c3ddf76c5d28864d6a7fe29c775ecb60d773c2c4b7e63223a1fc620cc'
OUT = p.A/'response_transfer01'
ENV = dict(d.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
RIVALS = {'k2': p.A/'benchmarks/k2-s912/policy-1333395456.bin', 's2': p.GENERAL}
PILOTS = (*s.RESPONDERS, 'base')
SHAPE = {k: (256, 0, 16) if k == 'k2' else (512, 1, 112) for k in (*PILOTS, *RIVALS)}


def defenders():
    """Global exclusions over both training tables and all D01 gate/target fixtures."""
    used = {tuple(sorted(r[3:])) for seed in rsp.SEEDS for r in rsp.lineups(p.FAMILY, seed)}
    for panel, _, _, _, kw in p.scenarios():
        if panel != 'broad':
            used.update(tuple(sorted(x)) for x in kw['b_kits' if panel == 'gate' else 'a_kits'])
    pool = {n: [] for n in (1, 2, 3)}
    for kit in combinations_with_replacement(rsp.IDS, 3):
        if kit not in used:
            pool[len(set(kit))].append(kit)
    require([len(g) for g in pool.values()] == [23, 465, 971], 'exclusion drift')
    rng = random.Random('TX01:defenders')
    for group in pool.values():
        rng.shuffle(group)
    # Rejecting all reserved draws directly would inflate duplicate-ability kits.
    for _ in range(4*p.N):
        distinct = len(set(rng.choices(rsp.IDS, k=3)))
        yield rng.sample(pool[distinct].pop(), 3)


def blocks():
    draw = defenders()
    for kit, original in enumerate(p.teacher.KITS[p.FAMILY]):
        enemy = [next(draw) for _ in range(p.N)]
        for turn in range(3):
            kw = dict(pairs=p.N, maps=list(s.MAPS), seed_base=483000000+1000*kit,
                      a_kits=[original[turn:]+original[:turn]], b_kits=enemy, swap_kits=False,
                      n_slots=2*p.N, n_threads=10, max_ticks=10800, use_bf16=False,
                      temp_a=[1.]*3, temp_b=[1.]*3, delay_a=0, delay_b=0)
            for rival in RIVALS:
                for pilot in PILOTS:
                    yield f'k{kit}_t{turn}_{rival}_{pilot}', kit, turn, rival, pilot, kw


def schedule(kw, rival):
    # The shared h512 fixture's metadata rows also fit K2, but NOT its native writer bits.
    def player(key):
        return dict(kind='model', ablate=SHAPE[key][2], actflags=0)
    opts = {k: v for k, v in kw.items() if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')}
    return gpu.build_schedule(pa=player('base'), pb=player(rival), **opts)


def freeze():
    spec, plan = d.freeze()
    require(d.checksum(spec) == D01, 'upstream inputs changed')
    path = RIVALS['k2']
    meta = path.with_suffix('.bin.json')
    require([digest(path), digest(meta)] == read(HERE.parent/'horizon/frozen.json')['opponents']['k2']
            and read(meta)['weights_sha256'] == digest(path), 'K2 drift')
    h = sha256()
    for name, _, _, rival, pilot, kw in blocks():
        rows, tasks = schedule(kw, rival)
        h.update(canonical([name, str(p.endpoint(pilot, 0)), str(RIVALS[rival]), kw, rows]))
        h.update(bytes(tasks))
    pins = dict(protocol='TX01', upstream=D01, schedule_sha256=h.hexdigest(), environment=ENV,
                rivals={'k2':[digest(path), digest(meta)], 's2':p.teacher.identify(RIVALS['s2'], 9)[0]},
                inputs={f.name:digest(f) for f in (HERE/'transfer.py', HERE/'README.md')})
    return pins, spec, plan


def upstream(spec, plan):
    allocation = dict(spec=spec, pin=D01, upstream=d.dependencies())
    require((p.D/'plan.json').read_bytes() == canonical(allocation), 'wrong D01 plan')
    models = d.identities(plan)
    result = p.results('gate', d.OUT, D01, models)
    summary = d.OUT/'summary.json'
    require(summary.read_bytes() == canonical(result) and result['advance'] is True, 'no verified D01 pass')
    return dict(pilots=models, gate_sha256=digest(summary))


def report(folder, pin, provenance):
    records, totals, cells, splits = {}, defaultdict(s.Tally), defaultdict(s.Tally), defaultdict(s.Tally)
    for name, kit, turn, rival, pilot, kw in blocks():
        data = (folder/f'{name}.jsonl').read_bytes()
        rows = p.validated(data, p.endpoint(pilot, 0), RIVALS[rival], kw)
        records[name] = p.teacher.receipt(data, rows)
        track = 'novel' if turn else 'original'
        for row in rows:
            item = p.compact({}, row)
            totals[track, pilot].add(item)
            cells[track, pilot, row['map']].add(item)
            for label in (rival, f'rotation_{turn}', f'kit_{kit}'):
                splits[track, label, pilot].add(item)
    require(len(records) == 72 and {f.stem for f in folder.glob('*.jsonl')} == set(records), 'block drift')
    receipt = dict(pin=pin, upstream=provenance, blocks=records)
    require((folder/'receipt.json').read_bytes() == canonical(receipt), 'receipt drift')
    panels = {}
    for track in ('original', 'novel'):
        labels = sorted({key for t, key, _ in splits if t == track})
        panels[track] = dict(pilots={a:totals[track,a].summary() for a in PILOTS},
                             splits={k:{a:splits[track,k,a].summary() for a in PILOTS} for k in labels},
                             pooled=s._contrast(s.MAPS, cells, track, s.RESPONDERS, 'base'))
    c = panels['novel']['pooled']
    checks = dict(lift_3pp=c['score']['delta'] >= .03, lower_positive=c['score']['lower95'] > 0,
                  late_as_draw_positive=c['late_as_draw']['delta'] > 0,
                  late_guard=c['late_rate']['upper95'] < .05,
                  timeout_guard=c['timeout_rate']['upper95'] < .01)
    for a in s.RESPONDERS:
        checks[a] = totals['novel',a].rates()['score'] > totals['novel','base'].rates()['score']
    for k in (*RIVALS, 'rotation_1', 'rotation_2'):
        def points(a):
            return splits['novel',k,a].rates()['score']
        checks[k] = sum(map(points, s.RESPONDERS)) > 2*points('base')
    return dict(protocol='TX01', pin=pin, upstream=provenance, receipt_sha256=d.checksum(receipt),
                games=sum(t.games for t in totals.values()), unit='map', unit_order=list(s.MAPS),
                panels=panels, checks=checks, transfer=all(checks.values()))


def run(pin, provenance):
    with (p.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rsp.preflight()
        OUT.mkdir()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(ENV)
        signal.alarm(600)
        deadline = time.monotonic()+3600
        require(gpu.torch.cuda.device_count() == 1, 'expected one visible GPU')
        gpu.torch.set_float32_matmul_precision('highest')
        require(not gpu.torch.backends.cuda.matmul.allow_tf32, 'TF32 enabled')
        actors = {}
        paths = {**RIVALS, **{k:p.endpoint(k, 0) for k in PILOTS}}
        for k, path in paths.items():
            a = gpu.parse_participant(str(path), device='cuda', use_bf16=False)
            require(a['path'] == str(path.resolve()) and not a['actor'].use_bf16 and a['actflags'] == 0
                    and (a['actor'].hidden,a['actor'].aim_ar,a['ablate']) == SHAPE[k], f'wrong actor {k}')
            actors[k] = a
        records = {}
        for name, _, _, rival, pilot, kw in blocks():
            rsp.preflight(allow_self=True)
            left = int(deadline-time.monotonic())
            require(left > 0 and not (OUT/'PAUSE').exists(), 'timeout or pause')
            signal.alarm(min(600, left))
            path = OUT/f'{name}.jsonl'
            a, b = paths[pilot], paths[rival]
            require(not path.exists(), 'duplicate batch')
            result = gpu.evaluate_matchup(str(a), str(b), pa_loaded=actors[pilot], pb_loaded=actors[rival],
                                          games_out=path, **kw)
            require(all(os.environ[k] == v for k,v in ENV.items()), 'environment drift')
            records[name] = d.check_batch(name, a, b, kw, result, path)
            print(len(records), '/ 72 blocks complete', flush=True)
        rsp.guard()
        inputs, spec, plan = freeze()
        require(d.checksum(inputs) == pin and upstream(spec, plan) == provenance
                and not (OUT/'PAUSE').exists(), 'input drift or pause')
        d.save(OUT/'receipt.json', dict(pin=pin, upstream=provenance, blocks=records))
        d.save(OUT/'summary.json', report(OUT, pin, provenance))
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check','verify','run'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    inputs, spec, plan = freeze()
    pin = d.checksum(inputs)
    if args.mode == 'check':
        print(pin)
        return
    require(args.pin == pin, 'wrong TX01 pin')
    provenance = upstream(spec, plan)
    if args.mode == 'run':
        run(pin, provenance)
        print(OUT/'summary.json')
    else:
        data = canonical(report(OUT, pin, provenance))
        require((OUT/'summary.json').read_bytes() == data, 'wrong summary')
        print(data.decode(), end='')


if __name__ == '__main__':
    main()

"""KX01: conditional attacker-kit transfer screen. No games on import, check, or verify."""
import argparse
from collections import Counter, defaultdict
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
from response.run import canonical, digest, require
from response_transfer import transfer as tx

D01 = '9eb47b28ea869d55d18961ae81c08de4ef3515f27954ad220827469222b1289c'
OUT = p.A/'kit_transfer01'
ENV = dict(d.ENV, BOPL_RL_LOG_DIR=str(OUT/'logs'))
ORIGINAL = [[9, 20, 2], [20, 6, 2], [9, 37, 2], [20, 11, 2]]
NEW = sorted(set(rsp.IDS) - set().union(*ORIGINAL))
RIVALS = dict(zip(('70b', 's2'), p.BROAD, strict=True))
PILOTS = (*s.RESPONDERS, 'base')
STRATA = ('original', 'replace', 'random')


def unordered(kit):
    return tuple(sorted(kit))


def training_defenders():
    return {unordered(row[3:]) for seed in rsp.SEEDS for row in rsp.lineups(p.FAMILY, seed)}


def defenders():
    # D01 gate and target reverse roles. Exclude BOTH plus all TX01 draws globally.
    used = training_defenders()
    for panel, _, _, _, kw in p.scenarios():
        if panel != 'broad':
            used.update(map(unordered, kw['b_kits' if panel == 'gate' else 'a_kits']))
    used.update(map(unordered, tx.defenders()))
    pool = {n: [] for n in (1, 2, 3)}
    for kit in combinations_with_replacement(rsp.IDS, 3):
        if kit not in used:
            pool[len(set(kit))].append(kit)
    require([len(g) for g in pool.values()] == [23, 432, 508], 'defender exclusions changed')
    rng = random.Random('KX01:defenders:order')
    for group in pool.values():
        rng.shuffle(group)
    counts = random.Random('KX01:defenders:counts')
    for _ in range(len(ORIGINAL)*p.N):
        n = len(set(counts.choices(rsp.IDS, k=3)))
        yield rng.sample(pool[n].pop(), 3)


def replacements():
    # Continue the balanced ID cycle across slots and kits, then randomize assignments to maps.
    rng = random.Random('KX01:attacks:replace')
    cycle = rng.sample(NEW, len(NEW))
    cursor = 0
    for k, original in enumerate(ORIGINAL):
        draws = []
        for slot in range(3):
            for _ in range(p.N//3 + int(slot == k % 3)):
                a = original.copy()
                a[slot] = cycle[cursor % len(cycle)]
                cursor += 1
                draws.append(a)
        rng.shuffle(draws)
        yield draws


def fixtures():
    rng = random.Random('KX01:attacks:random')
    enemy = defenders()
    for k, changed in enumerate(replacements()):
        b = [next(enemy) for _ in range(p.N)]
        random_kits = [rng.choices(rsp.IDS, k=3) for _ in range(p.N)]
        for track, a in zip(STRATA, ([ORIGINAL[k]]*p.N, changed, random_kits), strict=True):
            yield k, track, dict(pairs=p.N, maps=list(s.MAPS), seed_base=487000000+1000*k,
                                 a_kits=a, b_kits=b, swap_kits=False, n_slots=2*p.N, n_threads=10,
                                 max_ticks=10800, use_bf16=False, temp_a=[1.]*3, temp_b=[1.]*3,
                                 delay_a=0, delay_b=0)


def blocks():
    for k, track, kw in fixtures():
        for rival in RIVALS:
            for pilot in PILOTS:
                yield f'k{k}_{track}_{rival}_{pilot}', k, track, rival, pilot, kw


def overlap(a):
    return max(sum((Counter(a) & Counter(old)).values()) for old in ORIGINAL)


def audit():
    training = training_defenders()
    random_draws, enemy = [], []
    for _, track, kw in fixtures():
        if track == 'random':
            random_draws.extend(kw['a_kits'])
            enemy.extend(kw['b_kits'])
    return dict(worlds=len(random_draws), unique_ordered=len(set(map(tuple, random_draws))),
                unique_unordered=len(set(map(unordered, random_draws))),
                original_ordered=sum(a in ORIGINAL for a in random_draws),
                max_shared_ids=dict(Counter(map(overlap, random_draws))),
                unordered_training_defender=sum(unordered(a) in training for a in random_draws),
                defender_distinct_ids=dict(Counter(len(set(b)) for b in enemy)))


def freeze():
    spec, plan = d.freeze()
    require(d.checksum(spec) == D01 == tx.D01 and p.FAMILY == plan['family'] == 'close-brawl'
            and p.teacher.KITS[p.FAMILY] == rsp.pins()['kits'][p.FAMILY] == ORIGINAL
            and PILOTS == ('r12881', 'r13137', 'base') and rsp.STEPS == 245_760_000
            and len(NEW) == 29 and p.N == len(s.MAPS) == 124, 'wrong D01 design')
    h = sha256()
    games = 0
    for name, _, _, rival, pilot, kw in blocks():
        rows, tasks = p.schedule(kw)
        h.update(canonical([name, str(p.endpoint(pilot, 0)), str(RIVALS[rival]), kw, rows]))
        h.update(bytes(tasks))
        games += len(rows)
    require(games == 17856, 'wrong game count')
    files = (HERE/'kit_transfer.py', HERE/'README.md', Path(tx.__file__))
    return dict(protocol='KX01', upstream=D01, schedule_sha256=h.hexdigest(), games=games,
                environment=ENV, audit=audit(), inputs={str(f.relative_to(p.ROOT)):digest(f) for f in files},
                rivals={k:p.teacher.identify(a, 9)[0] for k,a in RIVALS.items()}), spec, plan


def upstream(spec, plan):
    require((d.OUT/'summary.json').is_file(), 'no completed D01 gate')
    require(d.checksum(spec) == D01 == tx.D01, 'wrong D01 pin')
    return tx.upstream(spec, plan)  # exact D01 plan, response receipts and full gate recomputation


def revalidate(pin, provenance):
    inputs, spec, plan = freeze()
    require(d.checksum(inputs) == pin, 'KX01 input drift')
    require(upstream(spec, plan) == provenance, 'D01 provenance drift')


def guard(*, gpu=False, allow_self=False):
    if gpu:
        rsp.preflight(allow_self=allow_self)  # includes rsp.guard()
    else:
        rsp.guard()  # disk, artifact root and upstream trial roots
    for folder in (p.A/'horizon01/panel', d.OUT, OUT):
        require(not (folder/'PAUSE').exists(), f'paused: {folder}')


def descriptive(panels, splits):
    # Difference of matched map lifts, not a difference of marginal bounds.
    def deltas(track):
        return panels[track]['pooled']['score']['paired_deltas']
    paired = [r-o for r,o in zip(deltas('random'), deltas('original'), strict=True)]
    # The number of disjoint draws varies by map. Give all such worlds equal weight.
    disjoint = {a:splits['random','shared_0',a] for a in PILOTS}
    games = disjoint['base'].games
    require(games > 0 and games % 4 == 0 and all(t.games == games for t in disjoint.values()),
            'unpaired disjoint subset')
    lift = sum(disjoint[a].rates()['score'] for a in s.RESPONDERS)/2 - disjoint['base'].rates()['score']
    return dict(random_minus_original_score_lift=s._interval(paired),
                disjoint_random=dict(worlds=games//4, games_per_pilot=games, score_lift=float(lift)))


def report(folder, pin, provenance):
    records = {}
    totals, cells, splits = defaultdict(s.Tally), defaultdict(s.Tally), defaultdict(s.Tally)
    for name, k, track, rival, pilot, kw in blocks():
        data = (folder/f'{name}.jsonl').read_bytes()
        batch = p.validated(data, p.endpoint(pilot, 0), RIVALS[rival], kw)
        records[name] = p.teacher.receipt(data, batch)
        for row in batch:
            item = p.compact({}, row)
            totals[track, pilot].add(item)
            cells[track, pilot, row['map']].add(item)
            labels = [rival, f'block_{k}']
            if track == 'replace':
                slot, = [i for i in range(3) if row['a_kit'][i] != ORIGINAL[k][i]]
                labels.append(f'slot_{slot}')
            elif track == 'random':
                labels.append(f'shared_{overlap(row["a_kit"])}')
            for label in labels:
                splits[track, label, pilot].add(item)
    require(len(records) == 72 and {x.stem for x in folder.glob('*.jsonl')} == set(records), 'block drift')
    receipt = dict(pin=pin, upstream=provenance, blocks=records)
    require((folder/'receipt.json').read_bytes() == canonical(receipt), 'receipt drift')
    panels = {}
    for track in STRATA:
        labels = sorted({key for t, key, _ in splits if t == track})
        panels[track] = dict(pilots={a:totals[track,a].summary() for a in PILOTS},
                             splits={k:{a:splits[track,k,a].summary() for a in PILOTS} for k in labels},
                             pooled=s._contrast(s.MAPS, cells, track, s.RESPONDERS, 'base'))
    c = panels['random']['pooled']
    checks = dict(lift_2pp=c['score']['delta'] >= .02, lower_positive=c['score']['lower95'] > 0,
                  late_as_draw_positive=c['late_as_draw']['delta'] > 0,
                  late_guard=c['late_rate']['upper95'] < .05,
                  timeout_guard=c['timeout_rate']['upper95'] < .01)
    for a in s.RESPONDERS:
        checks[a] = totals['random',a].rates()['score'] > totals['random','base'].rates()['score']
    for rival in RIVALS:
        def points(a):
            return splits['random',rival,a].rates()['score']
        checks[rival] = sum(map(points, s.RESPONDERS)) > 2*points('base')
    return dict(protocol='KX01', pin=pin, upstream=provenance, receipt_sha256=d.checksum(receipt),
                games=sum(t.games for t in totals.values()), unit='map', unit_order=list(s.MAPS),
                audit=audit(), panels=panels, descriptive=descriptive(panels, splits),
                checks=checks, transfer=all(checks.values()))


def run(pin, provenance):
    # Explicit run only; no queue, auto-retry, resumption, or partial scores.
    with (p.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard()
        revalidate(pin, provenance)  # Never trust the caller's pre-lock snapshot.
        guard(gpu=True)
        OUT.mkdir()
        for k in list(os.environ):
            if k.startswith('BOPL'):
                del os.environ[k]
        os.environ.update(ENV)
        deadline = time.monotonic()+3600
        signal.alarm(600)
        torch = p.gpu.torch
        require(torch.cuda.device_count() == 1, 'expected one visible GPU')
        torch.set_float32_matmul_precision('highest')
        require(not torch.backends.cuda.matmul.allow_tf32, 'TF32 enabled')
        paths = {**RIVALS, **{k:p.endpoint(k, 0) for k in PILOTS}}
        actors = {}
        for k, path in paths.items():
            a = p.gpu.parse_participant(str(path), device='cuda', use_bf16=False)
            require(a['path'] == str(path.resolve()) and not a['actor'].use_bf16 and a['actflags'] == 0
                    and (a['actor'].hidden,a['actor'].aim_ar,a['ablate']) == (512,1,112), f'wrong actor {k}')
            actors[k] = a
        records = {}
        for name, _, _, rival, pilot, kw in blocks():
            guard(gpu=True, allow_self=True)
            left = int(deadline-time.monotonic())
            require(left > 0, 'timeout')
            signal.alarm(min(600, left))
            path = OUT/f'{name}.jsonl'
            a, b = paths[pilot], paths[rival]
            require(not path.exists(), 'duplicate block')
            result = p.gpu.evaluate_matchup(str(a), str(b), pa_loaded=actors[pilot], pb_loaded=actors[rival],
                                            games_out=path, **kw)
            require(all(os.environ[k] == v for k,v in ENV.items()), 'environment drift')
            records[name] = d.check_batch(name, a, b, kw, result, path)
            print(len(records), '/ 72 blocks complete', flush=True)
        guard()
        revalidate(pin, provenance)
        guard()
        d.save(OUT/'receipt.json', dict(pin=pin, upstream=provenance, blocks=records))
        summary = report(OUT, pin, provenance)
        guard()
        d.save(OUT/'summary.json', summary)
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('mode', choices=('check', 'verify', 'run'))
    ap.add_argument('--pin')
    args = ap.parse_args()
    inputs, spec, plan = freeze()
    pin = d.checksum(inputs)
    if args.mode == 'check':
        print(canonical(dict(pin=pin, schedule_sha256=inputs['schedule_sha256'], audit=inputs['audit'])).decode(), end='')
        return
    require(args.pin == pin, 'wrong KX01 pin')
    if args.mode == 'verify':
        require((OUT/'summary.json').is_file(), 'no completed KX01')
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

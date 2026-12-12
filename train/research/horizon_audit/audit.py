"""Reconcile a CLOSED H01 panel from game records. CPU only, read only, no evaluator imports."""
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ART = REPO / 'native/artifacts/rl'
PINS = {
    'frozen.json': 'c18cc304b384697f37384a58d1c1117ed01ae405054fd81677aca3fe4eb0fa50',
    'panel.py': '6d8d84fcea420115e2e7fe72fa7b0a103c8bbef0eceb14669d030c677f62f871',
    'PROTOCOL.md': '8cf70dd4da9cb5bf9262c2c678bfd30980993fbf2978dfff2033dd3af5a2a787',
}
FINGERPRINT = [PINS['frozen.json'], PINS['panel.py']]
ANCHORS = {
    'k2': ART / 'benchmarks/k2-s912/policy-1333395456.bin',
    'r2': ART / 'benchmarks/R2-s7211/policy-666697728.bin',
    'p1': ART / 'v5_h512_p1/run/checkpoints/policy-1333395456-ema.bin',
}
SEEDS, TRACKS = (12631, 12632), ('random', 'mirror')
ARMS = ('legacy', 'direct', 'long', 'directlong')
CELLS = tuple(product(SEEDS, ANCHORS, TRACKS))
MAPS, PAIRS = 124, 496
STEPS = 983_040_000
Z = NormalDist().inv_cdf(1 - .05 / 6)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check(actual, expected, key):
    """Report only the field on failure; do not publish partial results."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), key)
        for k, v in expected.items():
            check(actual[k], v, f'{key}.{k}')
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), key)
        for i, v in enumerate(expected):
            check(actual[i], v, f'{key}[{i}]')
    elif isinstance(expected, float):
        require(type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), key)
    else:
        require(actual == expected and type(actual) is type(expected), key)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity(path):
    sidecar = path.with_suffix('.bin.json')
    meta = json.loads(sidecar.read_bytes())
    weights = digest(path)
    require(meta['weights_sha256'] == weights, f'weights: {path}')
    return [weights, digest(sidecar)], meta


def stem(arm, cell):
    return '_'.join(map(str, (arm, *cell)))


def closed(root):
    out = root / 'panel'
    require(not (root / 'PAUSE').exists() and (out / 'summary.json').is_file(), 'H01 not closed')
    files = {'preflight.json', 'summary.json'} | {
        stem(arm, cell) + ext for arm, cell, ext in product(ARMS, CELLS, ('.json', '.jsonl'))}
    require({p.name for p in out.iterdir()} == files, 'incomplete/unexpected panel files')
    require(all((out / f).is_file() and not (out / f).is_symlink() for f in files), 'non-regular panel file')
    return digest(out / 'summary.json')


def participants(root, frozen):
    models, resumes = {}, {}
    for name, path in ANCHORS.items():
        ids, _ = identity(path)
        check(ids, frozen['opponents'][name], name)
        models[name] = (str(path.resolve()), ids)
    for seed, arm in product(SEEDS, ARMS):
        run = root / f'{arm}_{seed}'
        status = json.loads((run / 'status.json').read_bytes())
        path = run / 'checkpoints/policy-1310720000-ema.bin'
        require(status['status'] == 'complete' and status['learner_steps'] == STEPS and
                Path(status['checkpoint']) == path.with_name('policy-1310720000.bin'), run.name)
        ids, meta = identity(path)
        cfg = meta['config']
        env, train = cfg['native']['env'], cfg['native']['train']
        require(meta['step'] == 1_310_720_000 and meta['learner_steps'] == cfg['learner_steps'] == STEPS and
                cfg['weights'] == 'ema' and cfg['ema_decay'] == train['ema_decay'] == .9999 and
                cfg['seed'] == env['seed'] == train['seed'] == seed and
                cfg['learner_delay_ticks'] == env['learner_delay'] == 0 and
                train['gamma'] == (.9995 if arm in ('long', 'directlong') else .995), run.name)
        direct = arm in ('direct', 'directlong')
        for c in (cfg, env):
            require(bool(c.get('single_slot_only')) == bool(c.get('renewable_hold')) == direct
                    and not c.get('no_idle_hold'), f'controls: {run.name}')
        if cfg.get('resumed'):
            resumes[run.name] = cfg['resumed']
        models[seed, arm] = (str(path.resolve()), ids)
    checks = json.loads((root / 'panel/preflight.json').read_bytes())
    require(len(checks) == 3, 'preflight count')
    for i, (opp, item) in enumerate(zip(ANCHORS, checks, strict=True)):
        arm = 'direct' if i else 'legacy'
        require(item['a'] == models[SEEDS[0], arm][1] and item['b'] == models[opp][1] and
                item['seed'] == 78200000 + 1000*i and item['device'] == 'cuda' and
                item['rows'] >= 8*PAIRS and math.isfinite(item['max_abs']) and item['max_abs'] >= 0,
                f'preflight: {opp}')
    return models, resumes


def check_tasks(rows, base, track, expected_hash):
    require(len(rows) == PAIRS*2, 'block size')
    schedule = [{k: row[k] for k in ('pair', 'side', 'seed', 'kits', 'a_kit', 'map')} for row in rows]
    require(sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest() == expected_hash, 'schedule digest')
    maps = []
    for i, (l, r) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        require(l['pair'] == r['pair'] == i and l['side'] == 0 and r['side'] == 1 and
                l['seed'] == r['seed'] == base+i and l['map'] == r['map'] and
                l['a_kit'] + r['a_kit'] == l['kits'] == r['kits'], 'seat pair')
        require(track != 'mirror' or l['a_kit'] == r['a_kit'], 'mirror')
        maps.append(l['map'])
    require(np.bincount(maps).tolist() == [4]*MAPS, 'map balance')
    return maps


def measure(row, direct):
    outcome, kind, ticks = row['outcome'], row['draw_kind'], row['ticks']
    require(type(ticks) is int and 0 < ticks <= 10800, 'ticks')
    require((kind in ('timeout', 'both-dead', 'neither-won')) if outcome == 'draw' else
            (kind is None and outcome in ('a', 'b')), 'outcome/draw kind')
    if direct:
        require(all(row['behavior'][k] == 0 for k in ('chords_a', 'latched_a', 'hold_gt0_a')), 'control leak')
    death = row['deaths'][0]  # telemetry is ordered by participant, not physical seat
    points = {'a': 1, 'draw': .5, 'b': 0}[outcome]
    return (points, ticks >= 6960, .5 if ticks >= 6960 else points, ticks, kind == 'timeout',
            outcome == 'b' and bool(death['self'] or death['environment']))


def describe(data):
    score, sd, adjusted, ticks, timed, env = data.reshape(-1, 6).T
    return dict(games=len(score), wins=int(sum(score == 1)), draws=int(sum(score == .5)),
                losses=int(sum(score == 0)), timeouts=int(timed.sum()), score=float(score.mean()),
                sd=float(sd.mean()), sd_draw=float(adjusted.mean()), median_ticks=float(np.median(ticks)),
                self_or_environment_losses=int(env.sum()))


def block(out, name, opponents, base, track, task_hash, direct):
    receipt = json.loads((out / (name+'.json')).read_bytes())
    raw = (out / (name+'.jsonl')).read_bytes()
    require(sha256(raw).hexdigest() == receipt['sha256'], f'block digest: {name}')
    rows = [json.loads(line) for line in raw.splitlines()]
    maps = check_tasks(rows, base, track, task_hash)
    settings = dict(pairs=PAIRS, seed_base=base, n_slots=992, n_threads=10, max_ticks=10800,
                    maps=list(range(MAPS)), swap_kits=True, use_bf16=False, delay_a=0, delay_b=0,
                    temp_a=[1.]*3, temp_b=[1.]*3)
    if track == 'mirror':
        kits = [r['a_kit'] for r in rows[::2]]
        settings.update(a_kits=kits, b_kits=kits)
    specs, ids = zip(*opponents)
    check(receipt['key'], dict(specs=list(specs), ids=list(ids), settings=settings, panel=FINGERPRINT), name)
    require(all((r['a'], r['b']) == specs and r['seed_base'] == base for r in rows), f'participants: {name}')
    games = np.array([measure(r, direct) for r in rows], dtype=float).reshape(PAIRS, 2, 6)
    stats = describe(games)
    result = receipt['result']
    expected = dict(delay_a=0, delay_b=0, pairs=PAIRS, score=round(stats['score'], 4),
                    sd_rate=round(stats['sd'], 4), score_sd_draw=round(stats['sd_draw'], 4),
                    **{k: stats[k] for k in ('games', 'wins', 'losses', 'draws')})
    check({k: result[k] for k in expected}, expected, f'{name}.receipt')
    return games, maps, stats


def gates(e):
    return dict(effect=e['delta'] >= .02, interval=e['simultaneous_ci'][0] > 0,
                seeds=all(v > 0 for v in e['seed_delta']), tracks=all(v >= -.03 for v in e['track_delta']),
                sd=e['sd_delta'] <= .05, adjusted=e['sd_draw_delta'] >= 0,
                no_reversal=all(v >= 0 for v in e['simple']))


def reverses(values):
    return min(values) < 0 < max(values)


def contrast(d, maps, excluded, simple=None):
    # [12 fixed cells, 496 paired scenarios, 3 measures]; never pool single seats as IID.
    scores = d[:, :, 0]
    mu, sd, adjusted = d.mean(axis=(0, 1)).tolist()
    se = math.sqrt(sum(float(np.var(x, ddof=1))/len(x) for x in scores)) / len(scores)
    def grouped(column, values):
        return [float(scores[[cell[column] == v for cell in CELLS]].mean()) for v in values]
    e = dict(delta=mu, se=se, simultaneous_ci=[mu-Z*se, mu+Z*se], seed_delta=grouped(0, SEEDS),
             opponent_delta=grouped(1, ANCHORS), track_delta=grouped(2, TRACKS), sd_delta=sd, sd_draw_delta=adjusted)
    # Different schedule shuffles per cell: group by physical map, *not* pair index.
    ids = maps.ravel()
    counts = np.bincount(ids)
    require(counts.tolist() == [4*len(CELLS)]*MAPS, 'map replication')
    per_map = np.bincount(ids, weights=scores.ravel()) / counts
    map_se = float(per_map.std(ddof=1)) / math.sqrt(MAPS)
    check(float(per_map.mean()), mu, 'map-weighted mean')
    diag = dict(map_se=map_se, map_ci95=[mu-1.96*map_se, mu+1.96*map_se],
                negative_maps=int((per_map < 0).sum()), zero_maps=int((per_map == 0).sum()),
                map_p10=float(np.quantile(per_map, .1)), lowest_13_mean=float(np.sort(per_map)[:13].mean()),
                excluded_delta=float(per_map[excluded].mean()), training_map_delta=float(per_map[~excluded].mean()),
                seed_reversal=reverses(e['seed_delta']), map_deltas=per_map.tolist())
    if simple is not None:
        e['simple'] = [float(x[:, :, 0].mean()) for x in simple]
        e['gates'] = gates(e)
        e['replicate'] = all(e['gates'].values())
        by_seed = [[float(x[[c[0] == seed for c in CELLS], :, 0].mean()) for x in simple] for seed in SEEDS]
        diag.update(simple_by_seed=by_seed, pooled_reversal=reverses(e['simple']),
                    reversal_within_seed=[reverses(x) for x in by_seed],
                    seed_reversal_by_stratum=[reverses(x) for x in zip(*by_seed)])
    return e, diag


def analyze(paired, maps, excluded):
    a, b, c, d = (paired[name] for name in ARMS)
    direct, long = (b-a, d-c), (c-a, d-b)
    effects, sensitivity = {}, {}
    for name, delta, simple in [('direct', sum(direct)/2, direct), ('long', sum(long)/2, long),
                                ('interaction', direct[1]-direct[0], None)]:
        effects[name], sensitivity[name] = contrast(delta, maps, excluded, simple)
    return effects, sensitivity


def audit(root):
    stamp = closed(root)
    out, source = root / 'panel', HERE.parent / 'horizon'
    for name, pin in PINS.items():
        require(digest(source / name) == pin, name)
    frozen = json.loads((source / 'frozen.json').read_bytes())
    models, resumes = participants(root, frozen)
    arms, blocks, paired = {}, {}, {}
    maps = np.zeros((len(CELLS), PAIRS), dtype=int)
    excluded = np.isin(np.arange(MAPS), frozen['excluded_maps'])
    for arm in ARMS:
        games = np.empty((len(CELLS), PAIRS, 2, 6))
        for i, cell in enumerate(CELLS):
            seed, opp, track = cell
            base = 68_100_000 + 1000*i
            name = stem(arm, cell)
            task_hash = frozen['schedules'][f'{seed}_{opp}_{track}_{base}']
            games[i], ids, blocks[name] = block(out, name, (models[seed, arm], models[opp]), base,
                                                track, task_hash, arm in ('direct', 'directlong'))
            require(arm == 'legacy' or np.array_equal(ids, maps[i]), f'map mismatch: {name}')
            maps[i] = ids
        arms[arm] = dict(overall=describe(games), excluded_maps=describe(games[excluded[maps]]))
        paired[arm] = games[:, :, :, :3].mean(axis=2)
    effects, sensitivity = analyze(paired, maps, excluded)
    summary = json.loads((out / 'summary.json').read_bytes())
    expected = dict(panel=FINGERPRINT, seeds=list(SEEDS), opponents=list(ANCHORS), tracks=list(TRACKS),
                    pairs_per_block=PAIRS, resumes=resumes, arms=arms, blocks=blocks, contrasts=effects)
    check({k: summary[k] for k in expected}, expected, 'summary')
    require(stamp == closed(root), 'panel changed')
    return dict(summary_sha256=stamp, blocks_checked=len(blocks), games_checked=sum(x['games'] for x in blocks.values()),
                seeds=list(SEEDS), opponents=list(ANCHORS), tracks=list(TRACKS), arms=arms,
                contrasts=effects, descriptive_only=sensitivity,
                scope='H01 development; conditional on eight policies. No training or human inference.')


if __name__ == '__main__':
    print(json.dumps(audit((ART / 'horizon01').resolve()), indent=2, allow_nan=False))

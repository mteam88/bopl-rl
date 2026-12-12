"""W4 teacher development screen: CPU fixture and independent, full-panel scorer."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from transfer_panel.fixture import A, ROOT, digest, gpu, identify, load, require, schedule

PINS = HERE / 'pins.json'
OUT = A / 'teacher_screen01'
KITS = {'close-brawl': [[9, 20, 2], [20, 6, 2], [9, 37, 2], [20, 11, 2]],
        'magnet-pull': [[30, 9, 2], [30, 17, 3], [30, 11, 2], [30, 28, 14]]}
CONTROLS = ('s3', '142b')
MODELS = {'s3': A / 'v5_h512_s3/anneal_3b/checkpoints/policy-4000055296-ema.bin',
          '142b': A / 'v5_h512_142b/v5-142b-ema.bin',
          **{k: A / f'train_pool_v5_h512/v5-exp-{k}-w4-d9.bin' for k in KITS}}
ENV = dict(BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0',
           BOPL_RL_NO_RECORD='1', BOPL_QUIET_OVERFLOW='1', BOPL_RL_GAME=str(A/'libbopl_sim.so'),
           BOPL_GPU_EVAL_LIB=str(A/'libbopl_gpu_eval.so'), BOPL_RL_LOG_DIR=str(OUT/'logs'),
           BOPL_RL_BOOTSTRAP=str(ROOT/'native/fixtures/movement.rep'))
N = 124
POOL = [i for i in range(2, 39) if i not in (12, 15)]  # concrete only, not ID 1 (Random)
POINTS = {'a': 1., 'b': 0., 'draw': .5}
Z = NormalDist().inv_cdf(1 - .05 / (2 * len(KITS) * len(CONTROLS)))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def blocks():
    for i, (family, kits) in enumerate(KITS.items()):
        for j, kit in enumerate(kits):
            base = 393210000 + 1000 * (4*i + j)
            rng = gpu.np.random.default_rng(base ^ 0x573401)
            kw = dict(seed_base=base, pairs=N, maps=list(range(N)), swap_kits=False,
                      a_kits=[kit], b_kits=rng.choice(POOL, (N, 3)).tolist(),
                      n_slots=2*N, n_threads=10, max_ticks=10800, use_bf16=False,
                      temp_a=[1.]*3, temp_b=[1.]*3, delay_a=0, delay_b=0)
            for pilot in (family, *CONTROLS):
                yield f'{family}_{j}_{pilot}', family, pilot, kw


def manifest():
    models = {}
    for key, path in MODELS.items():
        model, cfg = identify(path, 9)
        if key in KITS:
            lc = cfg['loadouts']
            require(cfg['init_weights'] == {k: models['s3'][k] for k in ('sha256', 'metadata_sha256')}
                    and model['learner_steps'] == 1500020736 and lc['learner_first']
                    and cfg['native']['env']['loadout_learner_first'] == 1
                    and Counter(tuple(r[:3]) for r in lc['lineups']) == {tuple(k): 60 for k in KITS[key]},
                    f'lineage or kits: {key}')
        models[key] = model
    h = sha256()
    for name, family, pilot, kw in blocks():
        rows, tasks = schedule(kw)
        h.update(canonical([name, family, pilot, '142b', kw, rows]))
        h.update(bytes(tasks))
    files = [HERE.parent/'gpu_guard.py', HERE/'README.md', HERE/'run.py', HERE/'screen.py', HERE.parent/'transfer_panel/fixture.py',
             A/'libbopl_gpu_eval.so', A/'libbopl_sim.so', ROOT/'native/fixtures/movement.rep',
             ROOT/'native/data/map-sets.json', ROOT/'native/data/ability-coverage.json']
    files += [ROOT/'eval'/p for p in ('gpu_eval.py', 'layout.py', 'policy_v4.py', 'map_set.py',
                                      'map_catalogue.py', 'evaluation_protocol.py')]
    return dict(protocol='W4 structured simulator development only', games=5952, kits=KITS, models=models,
                environment=ENV, schedule_sha256=h.hexdigest(), numpy=gpu.np.__version__,
                torch=str(gpu.torch.__version__), inputs={str(p.relative_to(ROOT)): digest(p) for p in files})


def check_pins():
    require(canonical(manifest()) == canonical(load(PINS)), 'frozen inputs changed')
    return digest(PINS)


def validate(data, pilot, kw):
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows) == 2*N, 'partial or oversized block')
    for r, task in zip(rows, schedule(kw)[0], strict=True):
        expected = dict(task, a=str(MODELS[pilot].resolve()), b=str(MODELS['142b'].resolve()),
                        seed_base=kw['seed_base'])
        require(canonical({k: r[k] for k in expected}) == canonical(expected), 'scenario or policy drift')
        ticks, result, kind = r['ticks'], r['outcome'], r['draw_kind']
        require(type(ticks) is int and 0 < ticks <= kw['max_ticks'] and result in POINTS
                and (kind in ('timeout', 'both-dead', 'neither-won') if result == 'draw' else kind is None)
                and (kind == 'timeout') == (ticks == kw['max_ticks']), 'invalid outcome')
    return rows


def receipt(data, rows):
    counts = Counter(r['outcome'] for r in rows)
    return dict(sha256=sha256(data).hexdigest(), games=2*N, pairs=N, delay_a=0, delay_b=0,
                wins=counts['a'], losses=counts['b'], draws=counts['draw'])


def late(r):
    return r['ticks'] >= 6960


def summarize(rows):
    counts = Counter(r['outcome'] for r in rows)
    return dict(games=len(rows), wins=counts['a'], losses=counts['b'], draws=counts['draw'],
                timeouts=sum(r['draw_kind'] == 'timeout' for r in rows), late=sum(map(late, rows)),
                score=mean(POINTS[r['outcome']] for r in rows),
                late_as_draw=mean(.5 if late(r) else POINTS[r['outcome']] for r in rows))


def contrast(a, b):
    def by_map(rows):
        scores = defaultdict(list)
        for r in rows:
            scores[r['map']].append(POINTS[r['outcome']])
        require(set(scores) == set(range(N)) and all(len(s) == 8 for s in scores.values()), 'map coverage')
        return [mean(scores[m]) for m in range(N)]
    deltas = [x-y for x, y in zip(by_map(a), by_map(b), strict=True)]
    d, half = mean(deltas), Z * stdev(deltas) / sqrt(N)
    return dict(maps=N, delta=d, simultaneous_ci=[d-half, d+half],
                late_as_draw_delta=summarize(a)['late_as_draw'] - summarize(b)['late_as_draw'])


def score(out):
    pin = check_pins()
    records, groups, cells = {}, defaultdict(list), {}
    for name, family, pilot, kw in blocks():
        data = (out / f'{name}.jsonl').read_bytes()
        rows = validate(data, pilot, kw)
        records[name] = receipt(data, rows)
        groups[family, pilot].extend(rows)
        cells[name] = summarize(rows)
    require({p.stem for p in out.glob('*.jsonl')} == set(records), 'unexpected blocks')
    require(canonical(load(out/'receipt.json')) == canonical(dict(pins=pin, blocks=records)), 'bad receipt')
    families = {}
    for f in KITS:
        stats = {k: summarize(groups[f, k]) for k in (f, *CONTROLS)}
        comparisons = {k: contrast(groups[f, f], groups[f, k]) for k in CONTROLS}
        families[f] = dict(pilots=stats, specialist_minus=comparisons,
                           clears_both=all(c['simultaneous_ci'][0] > 0 for c in comparisons.values()))
    return dict(protocol='W4 structured simulator development only', pins=pin, games=5952,
                families=families, blocks=cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('manifest', 'check', 'score'))
    mode = parser.parse_args().mode
    result = manifest() if mode == 'manifest' else check_pins() if mode == 'check' else score(OUT)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))

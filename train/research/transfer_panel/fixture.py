"""T01 auxiliary development fixture. Build task records; never load an actor or play."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'eval'))
import gpu_eval as gpu

A = ROOT / 'native/artifacts/rl'
PARENT = 'v5_h512_s2-policy-16418930688-ema'
GENERAL = A / 'v5_h512_s2/run/checkpoints/policy-16418930688-ema.bin'
SPECIAL = {'drill-pin': 5, 'magnet-pull': 5, 'rewind-beam': 9}
# Steam examples and translation in README. Order is not a claim about the author's controls.
KITS = ((26, 25, 7), (9, 27, 10), (18, 8, 28), (5, 2, 27))
ORDERS = tuple(permutations(range(3)))
BASE = {12631: 86910000, 12632: 86920000}
N = 124


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def lineups(path):
    return [list(map(int, row.split(','))) for s in path.read_text().splitlines()
            if (row := s.partition('#')[0].strip())]


def identify(path, delay):
    side = Path(str(path) + '.json')
    meta = load(side)
    cfg, layout = meta['config'], gpu.layout
    env = cfg['native']['env']
    weights = digest(path)
    require(meta['weights_sha256'] == weights, f'weight hash: {path}')
    shape = meta['v4_shape']
    require(meta['architecture'] == layout.V4_ARCHITECTURE and meta['precision'] == 'float32'
            and meta['action_sizes'] == layout.ACTION_SIZES and cfg['weights'] == 'ema'
            and (meta['hidden'], meta['num_layers'], meta['aim_fourier'], meta['aim_ar']) == (512, 1, 4, 1)
            and cfg['v4_shape'] == shape and layout.check_writer_bits(shape['ablate']) == 112
            and meta['obs_size'] == layout.obs_size_of(env['obs_layout'], shape) == 4836
            and path.stat().st_size == 4 * layout.policy_v4_weights(512, 1, aim_ar=1, aim_fourier=4, **shape),
            f'format: {path}')
    require(layout.action_flags(cfg) == layout.action_flags(env) == 0
            and cfg['learner_delay_ticks'] == env['learner_delay'] == delay
            and cfg['observation_delay_ticks'] == env['observation_delay'] == 9
            and (env['players'], env['slots'], env['stocks'], env['action_repeat'], env['warmup_ticks'],
                 env['max_episode_ticks']) == (2, 3, 0, 4, 240, 10800), f'controls: {path}')
    return dict(path=str(path.relative_to(ROOT)), sha256=weights, metadata_sha256=digest(side),
                trained_delay=delay, learner_steps=meta['learner_steps'], flags=0, seed=cfg['seed']), cfg


def roster():
    parent, pc = identify(GENERAL, 9)
    require(pc['loadouts']['mode'] == 'pool' and pc['loadouts']['pool'] == gpu.POOL_ANY3, 'generalist')
    members = load(ROOT / 'league/train_pool_v5_h512.json')['members']
    out = {'s2': parent}
    for key, delay in SPECIAL.items():
        name = f'v5-exp-{key}-w2-d{delay}'
        m, = [m for m in members if m['name'] == name]
        model, c = identify(ROOT / m['path'], delay)
        env, lc = c['native']['env'], c['loadouts']
        require(m['id'] == model['sha256'] and m['metadata_sha256'] == model['metadata_sha256']
                and m['kind'] == 'exploiter' and m['parent'] == m['target'] == PARENT
                and c['init_weights'] == {k: parent[k] for k in ('sha256', 'metadata_sha256')}
                and c['v4_shape'] == pc['v4_shape'] and m['origin']['delay_ticks'] == delay
                and m['origin']['style'] == 'styles/' + Path(c['style']['paths'][-1]).name,
                f'lineage: {key}')
        kits = m['loadouts']['kits']
        src = ROOT / 'native/data' / Path(lc['set_file']).name
        require(lc['mode'] == m['loadouts']['mode'] == 'set' and lc['learner_first']
                and env['loadout_learner_first'] == 1 and env['banks'] > 0
                and env['mirror_share_ppm'] == lc['mirror_share'] == 0
                and lineups(src) == lc['lineups'] and len(set(map(tuple, kits))) == 4
                and Counter(tuple(r[:3]) for r in lc['lineups']) == {tuple(k): 60 for k in kits},
                f'lineups: {key}')
        out[key] = dict(model, kits=kits, init='s2', lineup_sha256=digest(src))
    return out


def ordered(kit, order):
    return [kit[i] for i in ORDERS[order % 6]]


def blocks(models):
    """Yield unique block name, B key and public evaluate_matchup kwargs. A is always the candidate."""
    for seed, base in BASE.items():
        # build_schedule shuffles the map list once per seed_base. Keep the same
        # pair index, sampling streams, world and side for all interventions.
        for order in range(6):
            left, right, same = [], [], []
            stress = {k: [] for k in SPECIAL}
            for pair in range(N):
                group, i = divmod(pair, 4)
                j = i ^ (1 + group % 3)  # one of three perfect matchings
                left.append(ordered(KITS[i], order))
                right.append(ordered(KITS[j], order + group + i))
                same.append(ordered(KITS[i], group + i))
                for k in SPECIAL:
                    stress[k].append(models[k]['kits'][(group + i) % 4])
            cells = [('xy', 's2', left, right), ('yx', 's2', right, left), ('same', 's2', left, same)]
            for k in SPECIAL:
                cells += [(k, b, left, stress[k]) for b in ('s2', k)]
            for track, opp, x, y in cells:
                yield f'{seed}/{track}/{opp}/{order}', opp, dict(
                    pairs=N, seed_base=base, maps=list(range(N)), a_kits=x, b_kits=y,
                    swap_kits=False, n_slots=2*N, n_threads=10, max_ticks=10800,
                    delay_a=0, delay_b=0, use_bf16=False, temp_a=[1.]*3, temp_b=[1.]*3)


def schedule(kw, flags=0):
    def player(bits):
        return dict(kind='model', ablate=112, actflags=bits)
    return gpu.build_schedule(pa=player(flags), pb=player(0), **{
        k: v for k, v in kw.items() if k not in ('n_slots', 'n_threads', 'temp_a', 'temp_b', 'use_bf16')})


def manifest():
    models = roster()
    mix = ROOT / 'native/data/lineups-human-mix.txt'
    authored = {tuple(sorted(k)) for k in lineups(mix)}
    require(len(authored) == 21 and all(len(set(k)) == 3 and set(k) <= set(gpu.POOL_ANY3)
            and tuple(sorted(k)) not in authored for k in KITS), 'external kits')
    h = sha256()
    n = 0
    for name, opp, kw in blocks(models):
        rows, _ = schedule(kw)
        h.update(json.dumps([name, opp, kw, rows], separators=(',', ':'), sort_keys=True).encode() + b'\n')
        n += len(rows)
    files = [mix, ROOT/'native/data/ability-coverage.json', ROOT/'native/data/map-sets.json',
             ROOT/'native/fixtures/movement.rep', A/'libbopl_sim.so', A/'libbopl_gpu_eval.so']
    files.extend(ROOT/'eval'/f for f in ['gpu_eval.py', 'evaluation_protocol.py', 'layout.py',
                                        'policy_v4.py', 'map_set.py', 'map_catalogue.py'])
    return dict(opponents=models, kits=KITS, base=BASE, legs_per_arm=n, schedule_sha256=h.hexdigest(),
                inputs={str(p.relative_to(ROOT)): digest(p) for p in files},
                numpy=gpu.np.__version__, torch=str(gpu.torch.__version__))


if __name__ == '__main__':
    print(json.dumps(manifest(), indent=2, sort_keys=True))

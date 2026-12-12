"""Frozen historical development panel. No games, model inference or trial data."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from transfer_panel.fixture import A, ROOT, KITS, digest, gpu, lineups, require

SEEDS = (16403, 16659, 16915, 17171, 17427, 17683)
OPP = {
    'b2': A/'stage1_from_scratch/B2/checkpoints/policy-1333395456.bin',
    'le1': A/'league-loops/l2/le-1/checkpoints/policy-8000110592.bin',
    'opt2': A/'scratch_opt2_long/run/checkpoints/policy-30000021504-ema.bin',
}
TRACKS = ('iid', 'same', 'external_a', 'external_b')
MIX = ROOT/'native/data/lineups-human-mix.txt'
CONCRETE = [i for i in range(2, 39) if i not in (12, 15)]
N = 124
BASE = 92_000_000


def identify(path):
    side = Path(str(path) + '.json')
    meta = json.loads(side.read_bytes())
    cfg, shape, layout = meta['config'], meta['v4_shape'], gpu.layout
    env = cfg['native']['env']
    h = digest(path)
    require(h == meta['weights_sha256'], f'wrong weights: {path}')
    require(meta['architecture'] == layout.V4_ARCHITECTURE and meta['precision'] == 'float32'
            and meta['action_sizes'] == layout.ACTION_SIZES and cfg['v4_shape'] == shape
            and (meta['hidden'], meta['num_layers'], meta['aim_fourier']) == (256, 1, 4)
            and meta['obs_size'] == layout.obs_size_of(env['obs_layout'], shape) == 4812
            and path.stat().st_size == 4 * layout.policy_v4_weights(
                256, 1, aim_ar=meta['aim_ar'], aim_fourier=4, **shape), f'format: {path}')
    # These sidecars predate learner_delay; resolve_delay falls back to observation_delay.
    delay = cfg.get('learner_delay_ticks', cfg['observation_delay_ticks'])
    require(delay == env.get('learner_delay', env['observation_delay']) == 9
            and layout.action_flags(cfg) == layout.action_flags(env) == 0
            and [env[k] for k in ('players', 'slots', 'stocks', 'action_repeat', 'warmup_ticks',
                                   'max_episode_ticks')] == [2, 3, 0, 4, 240, 10800], f'controls: {path}')
    require(cfg['map_catalogue'] == 'identity-124' and cfg['loadouts']['mode'] == 'pool'
            and cfg['loadouts']['pool'] == gpu.POOL_ANY3, f'generalist: {path}')
    return dict(path=str(path.relative_to(ROOT)), sha256=h, metadata_sha256=digest(side),
                trained_delay=delay, writer=layout.check_writer_bits(shape['ablate']), flags=0,
                seed=cfg['seed'], learner_steps=meta['learner_steps'], aim_ar=meta['aim_ar'],
                ffn=shape['ffn_dim'], weights=cfg.get('weights', 'raw'))


def schedule(kw):
    """Expected public game-row task fields, in file order (no actor or native calls)."""
    return gpu.build_schedule(**{key: kw[key] for key in (
        'pairs', 'seed_base', 'maps', 'swap_kits', 'a_kits', 'b_kits', 'max_ticks',
        'delay_a', 'delay_b')})[0]


def _balanced(rng, pool):
    # Random complete cycles, then a randomized remainder. Each map has one draw.
    return [pool[i] for _ in range((N + len(pool) - 1) // len(pool))
            for i in rng.permutation(len(pool))][:N]


def cells(seed: int):
    """Yield (cell name, absolute opponent Path, evaluate_matchup kwargs); candidate is A."""
    require(type(seed) is int and seed in SEEDS, f'unknown training seed: {seed}')
    authored = lineups(MIX)
    require(len(authored) == len({tuple(sorted(k)) for k in authored}) == 21
            and all(len(k) == 3 and set(k) <= set(CONCRETE) for k in authored), 'authored kits')
    for j, (key, path) in enumerate(OPP.items()):
        base = BASE + (SEEDS.index(seed)*len(OPP) + j)*len(TRACKS)*1000
        # Separate kit tapes. The asymmetric intervention intentionally reuses only
        # ordered kits by map, NOT world seeds, task indices or policy RNGs.
        rng = gpu.np.random.default_rng([base, 0])
        iid = rng.choice(CONCRETE, (N, 2, 3), replace=True).tolist()
        rng = gpu.np.random.default_rng([base, 1])
        same = [(rng.permutation(k).tolist(), rng.permutation(k).tolist())
                for k in _balanced(rng, authored)]
        rng = gpu.np.random.default_rng([base, 2])
        asym = [(rng.permutation(k).tolist(), rng.choice(CONCRETE, 3, replace=True).tolist())
                for k in _balanced(rng, KITS)]
        for i, (track, by_map) in enumerate(zip(TRACKS, [iid, same, asym, asym], strict=True)):
            kw = dict(pairs=N, seed_base=base + 1000*i, maps=list(range(N)), swap_kits=False,
                      n_slots=2*N, n_threads=10, max_ticks=10800, use_bf16=False,
                      temp_a=[1.]*3, temp_b=[1.]*3, delay_a=0, delay_b=0)
            # build_schedule shuffles maps per cell, but indexes explicit kits by pair.
            # Ask it for the order rather than reproducing its permutation algorithm.
            order = schedule(dict(kw, a_kits=[[2]*3], b_kits=[[2]*3]))[::2]
            a = int(track == 'external_b')
            kw['a_kits'] = [list(by_map[r['map']][a]) for r in order]
            kw['b_kits'] = [list(by_map[r['map']][1-a]) for r in order]
            yield f'{key}_{track}', path, kw


def manifest():
    files = [HERE/'fixture.py', HERE.parent/'transfer_panel/fixture.py', MIX,
             ROOT/'native/data/ability-coverage.json', ROOT/'native/data/map-set.json',
             ROOT/'native/data/map-sets.json', ROOT/'native/fixtures/movement.rep',
             A/'libbopl_sim.so', A/'libbopl_gpu_eval.so']
    files += [ROOT/'eval'/f for f in ('gpu_eval.py', 'evaluation_protocol.py', 'policy_v4.py',
                                      'layout.py', 'map_set.py', 'map_catalogue.py')]
    blocks = {}
    for seed in SEEDS:
        for name, path, kw in cells(seed):
            data = [str(path.relative_to(ROOT)), kw, schedule(kw)]
            encoded = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
            base = kw['seed_base']
            blocks[f'{seed}/{name}'] = dict(seed_base=base, sampler_a=base*13+1,
                                           sampler_b=base*17+2, schedule_sha256=sha256(encoded).hexdigest())
    return dict(opponents={key: identify(path) for key, path in OPP.items()}, cells=blocks,
                legs_per_seed=len(OPP)*len(TRACKS)*N*2,
                inputs={str(p.relative_to(ROOT)): digest(p) for p in files},
                torch=str(gpu.torch.__version__), numpy=gpu.np.__version__)


def verify():
    """Fail closed on changed inputs/schedules. Run once before the batch and again on resume."""
    expected = json.loads((HERE/'frozen.json').read_bytes())
    current = manifest()
    require(current == expected, 'anchor panel inputs or schedules changed; diff fixture.py output against frozen.json')
    return current


if __name__ == '__main__':
    print(json.dumps(manifest(), sort_keys=True, indent=2))

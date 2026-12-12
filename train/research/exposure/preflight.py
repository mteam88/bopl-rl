"""Resolve the candidate D01 student recipes with the private native module, CPU only."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import build_private as build
import recipe
from recipe import rsp
from preload import inputs, require, tables

ROOT = build.ROOT
BUILD_SHA = '3ea0ea60f08d766ef203fc0cc61e787e773b83699d8f73f04a5c053181831469'
ENV = dict(rsp.ENV, PYTHONPATH=str(build.PRIVATE), BOPL_BATCHED_FWD='1', BOPL_GPU_SPLIT='32')


def checksum(obj):
    return sha256(rsp.canonical(obj)).hexdigest()


def runtime_files(private, upstream):
    def copies(root):
        return {str(p.relative_to(root)): build.digest(p) for sub, ext in [('config', '*.ini'), ('pufferlib', '*.py')]
                for p in (root/sub).rglob(ext)}
    actual, expected = copies(private), copies(upstream)
    expected['config/bopl.ini'] = build.digest(ROOT/'train/bopl.ini')
    require(actual == expected, 'private PufferLib Python or configuration drift')
    return actual


def check_build():
    record = build.BUILD/'receipt.json'
    require(build.digest(record) == BUILD_SHA and build.receipt() == rsp.read(record), 'private build drift')
    return runtime_files(build.PRIVATE, build.UPSTREAM)


def check_modules(t):
    from pufferlib import _C, pufferl, selfplay
    folder = build.PRIVATE/'pufferlib'
    binding, = folder.glob('_C.*.so')
    require(Path(_C.__file__).resolve() == binding and _C is selfplay._C is sys.modules.get('pufferlib._C')
            and Path(selfplay.__file__).resolve() == folder/'selfplay.py'
            and Path(pufferl.__file__).resolve() == folder/'pufferl.py'
            and _C.gpu and _C.precision_bytes == 4 and callable(_C.frozen_bank_bytes), 'wrong PufferLib runtime')
    tables(t.bank_kits.library(_C))
    return _C


def resolve(t, pair, registry, dest, arm, seed):
    import torch
    native = check_modules(t)
    args = recipe.arguments(pair, registry, arm, dest, seed)
    class Resolved(Exception):
        pass
    def capture(path, data):
        require(path == dest/'config.json', 'unexpected trainer write')
        raise Resolved(json.loads(rsp.canonical(data)))
    with patch.dict(os.environ, dict(ENV, CUDA_VISIBLE_DEVICES=''), clear=True), \
            patch.object(sys, 'argv', ['train.py', *args]), patch.object(t, 'atomic_json', capture), \
            patch.object(torch.cuda, 'init'), patch.object(torch.cuda, 'set_device'), patch.object(torch, 'manual_seed'), \
            patch.object(native, 'create_pufferl', side_effect=AssertionError('no device creation')), \
            redirect_stdout(io.StringIO()):
        a = t.arguments()
        _, _, _, banks = inputs(t, a, arm)
        with patch.object(t, 'arguments', return_value=a):
            try:
                t.main()
            except Resolved as done:
                cfg, = done.args
            else:
                raise RuntimeError('config write not reached')
    require(not torch.cuda.is_initialized(), 'unexpected CUDA initialization')
    require(len(set(cfg['training_maps'])) == 111 and build.digest(dest/'style.bin') == cfg['style']['sha256'], 'maps/style')
    rsp.expect(cfg, seed=seed, learner_steps=recipe.STEPS, steps=recipe.PHYSICAL*recipe.UPDATES,
               observation_delay_ticks=0, learner_delay_ticks=0, evaluation_baseline=None,
               evaluation_baseline_identity=None, native_binding_sha256=rsp.read(build.BUILD/'receipt.json')['binary'])
    rsp.expect(cfg['native']['env'], seed=seed, learner_delay=0, observation_delay=9, action_repeat=4,
               banks=4, historical_every=2, bank_kits=1, scripted_kinds=0, loadout_no_dup=0, mirror_share_ppm=0)
    rsp.expect(cfg['native']['vec'], primary_rows=48, num_buffers=4, num_frozen_banks=4, total_agents=448)
    rsp.expect(cfg['native']['train'], seed=seed, horizon=128, minibatch_size=12288, learning_rate=2e-5,
               gae_lambda=.9, gamma=.995, total_timesteps=recipe.UPDATES*128*448)
    rsp.expect(cfg['selfplay'], bank_groups=['all']*4 if arm == 'plain' else pair.GROUPS, historical_games_per_bank=16,
               min_games=pair.FREEZE, snapshot_interval=pair.FREEZE, opponent_timeout=pair.FREEZE)
    return cfg, banks


def normalized(cfg, registry, arm):
    # Only this path changes when disposable registries are restaged. All other
    # paths (model, style, game) are absolute pins on this host.
    cfg = dict(cfg, selfplay=cfg['selfplay'].copy())
    if arm != 'plain':
        require(cfg['selfplay'].pop('opponents_file') == str(registry/arm/'registry.json'), 'wrong registry')
    return cfg


def plan():
    require(Path.cwd() == ROOT and Path(sys.prefix) == build.A/'venv' and os.getenv('CUDA_VISIBLE_DEVICES') == ''
            and os.getenv('PYTHONPATH') == str(build.PRIVATE) and __debug__, 'use private PYTHONPATH, CUDA hidden, RL venv')
    copies = check_build()
    sys.path.insert(0, str(ROOT/'train'))
    import train
    check_modules(train)
    import registry_pair as pair
    trials = {}
    with TemporaryDirectory(prefix='exposure-config-') as tmp:
        root = Path(tmp).resolve()
        registry = root/'registry'
        staged = pair.prepare(registry, recipe.FAMILY)
        for seed in recipe.SEEDS:
            shared = None
            for arm in ('plain', 's3', 'w4'):
                dest = root/f'{arm}_{seed}'
                cfg, banks = resolve(train, pair, registry, dest, arm, seed)
                norm = normalized(cfg, registry, arm)
                common = dict(norm, selfplay={k:v for k,v in norm['selfplay'].items() if k != 'bank_groups'},
                              bank_kits={k:v for k,v in norm['bank_kits'].items() if k != 'pinned_opponents'})
                require(shared is None or common == shared, 'config mismatch across treatments')
                shared = common
                trials[dest.name] = dict(config_sha256=checksum(norm), banks=banks,
                    args=recipe.arguments(pair, Path('REGISTRY'), arm, Path('OUTPUT'), seed))
    files = [recipe.HERE/n for n in ('preflight.py','preload.py','recipe.py','registry_pair.py')]
    files += [Path(rsp.__file__), rsp.STYLE, ROOT/'native/tools/reference.py']
    files += [p for d in ('eval','train','league') for p in (ROOT/d).glob('*.py')]
    require(all(build.digest(ROOT/k) == v for k,v in rsp.pins()['inputs'].items()), 'upstream pin drift')
    return dict(build=BUILD_SHA, copies=copies, inputs={str(f.relative_to(ROOT)):build.digest(f) for f in files},
                teacher=pair.PIN_SHA, environment=ENV, sources=staged['sources'], kits=staged['kits'], trials=trials)


if __name__ == '__main__':
    require(len(sys.argv) == 1, 'CPU check only')
    p = plan()
    print(len(p['copies']), 'runtime files;', len(p['trials']), 'resolved configs; CPU plan SHA256', checksum(p))

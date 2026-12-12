"""Stage one W4 vs its S3 parent with identical ordered kit rows, for a D0 bank.

Run with the RL venv. Default: disposable CPU preflight. --output NEW_DIR keeps
both private registries; --verify DIR repeats validation and the offline probe.
No native module, world, rollout, or scored game is run. The only timing tested
is the Python pool state machine, not when the native environments align/reset.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pufferlib

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / 'native/artifacts/rl'
PINS = Path(__file__).resolve().parents[1] / 'teacher_screen/pins.json'
PIN_SHA = 'efd3c55b9be4286aae701b528bf55de104e465b31ba73862219ca635f8b3187a'
FREEZE = 10**12
GROUPS = ['all', 'all', 'all', 'pinned']
ARMS = ('w4', 's3')
# train.py imports pufferlib.selfplay, which normally imports the CUDA extension.
sys.path.insert(0, str(ROOT / 'train'))
spec = importlib.util.spec_from_file_location('exposure_train', ROOT / 'train/train.py')
t = importlib.util.module_from_spec(spec)
with patch.object(pufferlib, '_C', Mock(), create=True):
    spec.loader.exec_module(t)
reg = t.registry
sp = t.native_selfplay


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def encoded(obj):
    return (json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + '\n').encode()


def sources(family):
    data = PINS.read_bytes()
    require(sha256(data).hexdigest() == PIN_SHA, 'teacher_screen pins changed')
    pins = json.loads(data)
    require(family in pins['kits'], 'unknown W4 family')
    kits = pins['kits'][family]
    selected = {arm: pins['models'][name] for arm, name in
                [('w4', family), ('s3', 's3'), ('142b', '142b')]}
    for arm, source in selected.items():
        path = ROOT / source['path']
        data = Path(str(path) + '.json').read_bytes()
        require(sha256(data).hexdigest() == source['metadata_sha256'] and
                reg.sha256_file(path) == json.loads(data)['weights_sha256'] == source['sha256'],
                f'{arm}: source bytes changed')
        require(reg.trained_delay(path) == 9 and reg.action_flags(path) == 0 and
                reg.writer_ablate(path) == 112, f'{arm}: source policy flags changed')
    cfg = json.loads((ROOT / (selected['w4']['path'] + '.json')).read_text())['config']
    require(cfg['init_weights'] == {k: selected['s3'][k] for k in ('sha256', 'metadata_sha256')},
            'W4 not initialized from pinned parent')
    require(len(kits) == 4 and cfg['loadouts']['learner_first'] and
            cfg['native']['env']['loadout_learner_first'] == 1 and
            Counter(tuple(r[:3]) for r in cfg['loadouts']['lineups']) == {tuple(k): 60 for k in kits},
            'specialist training kits differ')
    return selected, kits


def stage(directory, source, kits, create):
    original = ROOT / source['path']
    weights = directory / 'teacher.bin'
    sidecar = directory / 'teacher.bin.json'
    manifest = directory / 'registry.json'
    meta = json.loads(Path(str(original) + '.json').read_bytes())
    # Only the registry's delay lookup changes. Preserve config.native (training
    # history) and make provenance explicit on the copy even away from receipt.json.
    meta['config'].update(learner_delay_ticks=0, observation_delay_ticks=0)
    meta['exposure_bank'] = dict(source=source, runtime_delay_ticks=0, training_delay_ticks=9)
    expected = encoded(meta)
    row = reg.member('teacher', 'specialist', id=source['sha256'], path=weights,
                     metadata_sha256=sha256(expected).hexdigest(), loadouts=dict(mode='set', kits=kits))
    if create:
        directory.mkdir(mode=0o700)
        shutil.copyfile(original, weights)
        sidecar.write_bytes(expected)
        reg.write([row], {}, path=manifest)
    require(not directory.is_symlink() and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1
                                               for p in (weights, sidecar, manifest)),
            f'{directory}: expected private files')
    require(sidecar.read_bytes() == expected and reg.trained_delay(weights) == 0,
            f'{directory}: private sidecar changed')
    league = reg.load(manifest)
    require(league['members'] == [row] and league['verified']['weights_rehashed'] == 1 and
            not league['conditions'], f'{manifest}: expected exactly one pinned teacher')
    return dict(weights_sha256=row['id'], metadata_sha256=row['metadata_sha256'],
                registry_sha256=reg.sha256_file(manifest), league_sha256=league['league_sha256'])


def bank_args(directory, arm):
    require(arm in ARMS, 'unknown arm')
    return ['--opponents', 'teacher', '--opponents-file', str(directory / arm / 'registry.json'),
            '--pinned-opponents', 'auto', '--bank-groups', ','.join(GROUPS),
            '--min-games', str(FREEZE), '--snapshot-interval', str(FREEZE), '--opponent-timeout', str(FREEZE)]


class SetupComplete(Exception):
    """Stop at the first vector reset, before even a mock rollout."""


def probe(directory, arm, selected, kits, scratch):
    """Run train.main through bootstrap, then advance the actual pool on fake boundaries."""
    init = ROOT / selected['142b']['path']
    teacher = str(directory / arm / 'teacher.bin')
    shape = reg.policy_shape(init)
    argv = [str(ROOT / 'train/train.py'), '--output', str(scratch), '--init-weights', str(init),
            '--game', str(A / 'libbopl_sim.so'),
            *('--learner-delay 0 --workers 128 --buffers 4 --banks 4 --historical-every 2 --horizon 128 '
              '--minibatch-div 2 --loadout-pool all-1 --training-maps training-111 '
              '--episode-ticks 10800 --no-eval --no-in-run-rating --encoder v4 --hidden 512 --layers 1 '
              '--aim-fourier 4 --aim-ar 1 --v4-row-budget 6,12,18,8 --v4-full-rows 0').split(),
            *bank_args(directory, arm)]
    for name, (_, key) in t.V4_SHAPE.items():
        argv.extend(['--v4-' + name.replace('_', '-'), str(shape['v4_shape'][key])])
    # Use the real path for train.py's freshness check, but never import/dlopen the binding.
    binding, = Path(pufferlib.__file__).parent.glob('_C.*.so')
    native, lib = Mock(__file__=str(binding), gpu=True), Mock()
    trainer = SimpleNamespace(global_step=0)
    native.create_pufferl.return_value = trainer
    native.save_weights.side_effect = lambda _, dest: shutil.copyfile(init, dest)
    for name in ('ablate', 'actflags', 'delay'):
        getattr(lib, f'bopl_bank_{name}_install').return_value = 0
    lib.bopl_bot_kit_install.return_value = 0
    tables = []

    def install(bank, flat, count):
        tables.append((bank, [list(flat[6*i:6*i+6]) for i in range(count)]))
        return len(tables)

    lib.bopl_bank_kits_install.side_effect = install
    seen = {}

    def capture(key, fn):
        def wrapped(*args, **kwargs):
            seen[key] = fn(*args, **kwargs)
            return seen[key]
        return wrapped

    fake_config = dict(train={'gae_lambda': 0.95}, vec={}, policy={}, env={})
    pufferl = Mock()
    pufferl.load_config.return_value = fake_config
    with ExitStack() as stack:
        enter = stack.enter_context
        enter(patch.dict(os.environ, BOPL_RL_BACKEND='rust', CUDA_VISIBLE_DEVICES='', BOPL_GPU_SPLIT='0',
                         BOPL_OMP_THREADS='1'))
        enter(patch.object(sys, 'argv', argv))
        enter(patch.dict(sys.modules, {'torch': Mock(), 'pufferlib._C': native}))
        enter(patch.object(pufferlib, '_C', native, create=True))
        enter(patch.object(pufferlib, 'pufferl', pufferl, create=True))
        enter(patch('ctypes.CDLL', return_value=lib))
        enter(patch.object(t.counters, 'bind', return_value=lib))
        enter(patch.object(t.signal, 'signal'))
        for fn in ('install_loadout_set', 'install_loadout_kits', 'install_loadout_weights', 'install_style'):
            enter(patch.object(t, fn))
        enter(patch.object(t.NativeVector, 'attach', lambda v, _: setattr(v, 'gpu_obs_ptr', 0)))
        enter(patch.object(t.NativeVector, 'reset', side_effect=SetupComplete))
        for obj, name in [(t, 'NativeVector'), (sp, 'CheckedBackend'), (sp, 'state'), (sp, 'members')]:
            enter(patch.object(obj, name, capture(name, getattr(obj, name))))
        with redirect_stdout(io.StringIO()):
            try:
                t.main()
            except SetupComplete:
                pass
            else:
                raise RuntimeError('did not reach initial reset')
    native.load_weights.assert_called_once_with(trainer, str(init))
    env = fake_config['env']
    require(env['learner_delay'] == 0 and env['observation_delay'] == 9 and env['bank_kits'] == 1
            and not env['scripted_kinds'] and not env.get('loadout_kits_share_ppm') and not env['loadout_no_dup'], 'wrong runtime settings')
    pool, ledger = seen['state'], seen['members']
    vector, backend = seen['NativeVector'], seen['CheckedBackend']
    banks = pool['banks']
    bootstrap = banks[0]['cur_opp_path']
    require([b['group'] for b in banks] == GROUPS and len(pool['pool']) == 2, 'wrong pool')
    for group, path in [('pinned', teacher), ('all', bootstrap)]:
        require([m['path'] for m in sp.candidates(pool, group)] == [path], 'non-exclusive bank')
    require([b['cur_opp_path'] for b in banks] == [bootstrap]*4 and
            reg.sha256_file(bootstrap) == selected['142b']['sha256'], 'wrong bootstrap')
    native_batch = vector.total_agents * fake_config['train']['horizon']
    learner_batch = vector.learner_rows * fake_config['train']['horizon']
    for epoch, aligned in enumerate((0, vector.historical_per_bank-1, vector.historical_per_bank)):
        native.count_aligned.return_value = aligned
        trainer.global_step += native_batch
        sp.step(trainer, backend, pool, ledger, epoch)
        if epoch < 2:
            require(banks[3]['pending_opp_path'] == teacher and banks[3]['cur_opp_path'] == bootstrap,
                    'missing or premature pinned swap')
    # Stress both retirement and timeout well beyond the proposed pilot duration.
    trainer.global_step = (10**9 // learner_batch + 1) * native_batch
    for bank in banks:
        bank.update(hist_n=10**9, hist_wins=10**9)
    sp.step(trainer, backend, pool, ledger, 3)
    expected_paths = [bootstrap]*3 + [teacher]
    require([b['cur_opp_path'] for b in banks] == expected_paths and pool['picks'] == [teacher]
            and not any(b['pending_opp_path'] for b in banks) and len(pool['pool']) == 2,
            'unexpected PFSP swap/snapshot')
    require([c.args[1:] for c in native.load_frozen_bank.call_args_list] ==
            list(enumerate([bootstrap]*4)) + [(3, teacher)], 'wrong native load order')
    for field, value in [('delay', 0), ('actflags', 0), ('ablate', -1)]:
        calls = getattr(lib, f'bopl_bank_{field}_install').call_args_list
        require([c.args for c in calls] == [(i, value) for i in [0, 1, 2, 3, 3]], f'wrong bank {field}')
    require(tables == [(i, []) for i in range(4)] + [(3, [k + [0]*3 for k in kits])], 'kit/mirror mismatch')
    return dict(learner_per_update=learner_batch, physical_per_update=vector.physical_per_step*128,
                teacher_per_update_after_alignment=vector.historical_per_bank*128,
                teacher_envs=vector.historical_per_bank, envs=vector.workers, bank_delay_install=0,
                forced_mirror_rows=0, stale_swaps=1, additional_swaps_at_1B=0,
                binding_sha256=reg.sha256_file(binding))


def prepare(directory, family, *, verify=False):
    directory = Path(directory).resolve()
    selected, kits = sources(family)
    if not verify:
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    receipt = dict(schema=1, family=family, pins_sha256=PIN_SHA, sources=selected, kits=kits,
                   bank_groups=GROUPS, freeze=FREEZE, arms={},
                   scope='CPU mocked setup; nominal capacity only. Bootstrap until alignment, kits from next reset.')
    with TemporaryDirectory(prefix='exposure-probe-') as scratch:
        for arm in ARMS:
            receipt['arms'][arm] = stage(directory / arm, selected[arm], kits, not verify)
            result = probe(directory, arm, selected, kits, Path(scratch) / arm)
            require(receipt.setdefault('probe', result) == result, 'unmatched routing between arms')
    require(sources(family) == (selected, kits), 'source files changed during preflight')
    path = directory / 'receipt.json'
    if verify:
        require(path.read_bytes() == encoded(receipt), 'registry receipt changed')
    else:
        path.write_bytes(encoded(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', required=True, choices=('close-brawl', 'magnet-pull'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--output', type=Path)
    mode.add_argument('--verify', type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix='exposure-pair-') as tmp:
        result = prepare(args.output or args.verify or Path(tmp) / 'pair', args.family, verify=bool(args.verify))
        print(encoded(result).decode(), end='')


if __name__ == '__main__':
    main()

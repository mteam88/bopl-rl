"""Packed frozen-actor canary. No training. Read README before using --gpu."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/'eval'), str(HERE.parent/'exposure')]
import layout

ARMS = ('AAA', 'AAB', 'ABA', 'ABB')  # prime, prime, play
HORIZON, ROWS = 128, 48
SEED = 57371  # disjoint from the D01 training seeds
PRIV, OWN = layout.V4_PRIVILEGED_OFFSET, layout.V4_PREVIOUS_OFFSET


def require(ok, message):
    if not ok:
        raise RuntimeError(f'bank route: {message}')


def canary(data, meta):
    """Change ONLY the actor aim rows, read via q.wt[g].actor in br4_run."""
    h, n = meta['hidden'], meta['num_layers']
    f, ar = meta['aim_fourier'], meta['aim_ar']
    require((h, n, f, ar) == (512, 1, 4, 1), 'unexpected model')
    w = np.frombuffer(data, dtype='<f4').copy()
    offset = 0
    changed = False
    for name, (rows, cols) in layout.policy_v4_tensors(h, n, f, ar, **meta['v4_shape']):
        if name == 'actor':
            require(not changed and rows == layout.decoder_logits(f, ar) and cols == h, 'actor shape')
            aim = w[offset:offset + cols*layout.decoder_buttons_offset(f, ar)]
            require(np.isfinite(aim).all() and aim.any(), 'invalid aim weights')
            aim *= -1
            changed = True
        offset += layout.aligned(rows*cols)
    require(changed and offset == len(w), 'checkpoint layout')
    return w.tobytes()


def compact(obs):
    # bopl_policy_rows returns actual observations, but recomputes *learner*
    # logits with zero state. Discard the latter, including at t=0.
    require(obs.dtype == np.float32 and obs.shape == (ROWS, layout.OBS_STRIDE)
            and np.isfinite(obs).all(), 'bad learner observations')
    digests = np.array([sha256(row.tobytes()).hexdigest() for row in obs], dtype='S64')
    # Own previous action + latch and run lengths; foe held buttons, hold_left,
    # neutral, cos and sin. On reset the foe action pointer is NULL, so even
    # its neutral flag is zero, unlike a real neutral decision.
    return digests, np.c_[obs[:, OWN:OWN+12], obs[:, PRIV+35:PRIV+43], obs[:, PRIV]]


def compare(runs):
    a, b, restored, repeat = (runs[k] for k in ARMS)
    for r in runs.values():
        require(r['hashes'].shape == (HORIZON, ROWS) and r['actions'].shape == (HORIZON, ROWS, 21), 'trace size')
        require(np.array_equal(r['start'], a['start']) and np.array_equal(r['hashes'][0], a['hashes'][0]),
                'initial states differ')
    for ref, trial in ((a, restored), (b, repeat)):
        for key in ('hashes', 'actions', 'end'):
            require(np.array_equal(ref[key], trial[key]), f'restore or repeat mismatch: {key}')
    start = a['start']
    require(start.shape == (128, 32) and np.array_equal(start[1::2, 5], np.arange(64) % 4)
            and (start[::2, 5] == -1).all() and np.array_equal(start[1:32:2, 8], np.arange(2, 48, 3)),
            'unexpected bank routing')
    target = start[:, 5] == 3
    require(np.array_equal(a['end'][~target], b['end'][~target]), 'other games changed at barrier')
    rows = start[:32][target[:32], 8]
    control = ~np.isin(np.arange(ROWS), rows)
    diff = a['hashes'] != b['hashes']
    require(not diff[:, control].any(), 'other learner observations changed')
    evidence = []
    for row in rows:
        times = np.flatnonzero(diff[:, row])
        if not len(times):
            continue
        t = int(times[0])
        x, y = (r['actions'][:t+1, row] for r in (a, b))
        for trace in (x, y):
            aim = trace[:, 17:20]
            require((trace[:, 20] == 1).all() and not aim[0].any()
                    and np.allclose((aim[1:]**2).sum(1), 1, rtol=0, atol=1e-6), 'reset or missing enemy')
        # First divergence must actually be a new aim, not a hold change,
        # learner action, episode boundary, or unrelated numerical drift.
        require(np.array_equal(x[-1, :17], y[-1, :17]) and not np.allclose(x[-1, 17:20], y[-1, 17:20]),
                'first divergence is not isolated to enemy aim')
        evidence.append(dict(row=int(row), decision=t-1, aim_a=x[-1, 17:20].tolist(), aim_b=y[-1, 17:20].tolist()))
    require(len(evidence) >= 3, 'fewer than 3 of 4 live bank-3 games changed aim')
    return dict(control_rows=int(control.sum()), target_rows=len(rows), witnesses=evidence)


def probe(native, trainer, vector, read, arm, paths, hashes, rollout):
    def barrier(n, which):
        require(not native.rollout_in_flight(trainer), 'rollout in flight')
        actual = [sha256(native.frozen_bank_bytes(trainer, i)).hexdigest() for i in range(4)]
        require(actual == [hashes['A']]*3 + [hashes[which]], 'bank readback mismatch')
        vector.check(n)
        lib = vector.kit_lib
        return np.hstack(read(lib, vector.gpu_obs_ptr, vector.workers))

    start = barrier(0, 'A')
    for i, which in enumerate(arm):
        # Raw weight reload only. Never apply the source's historical D9
        # sidecar or redraw kits in the middle of the experiment.
        native.load_frozen_bank(trainer, 3, str(paths[which]))
        require(np.array_equal(barrier(0, which), start), 'load changed live routing')
        if i < 2:
            native.bopl_chain_rows(trainer, np.zeros((1, layout.OBS_STRIDE), np.float32))
    rollout(trainer)
    end = barrier(1, arm[-1])
    obs = [compact(native.bopl_policy_rows(trainer, t, ROWS)[0]) for t in range(HORIZON)]
    digests, actions = map(np.stack, zip(*obs))
    return dict(start=start, end=end, hashes=digests, actions=actions)


def worker(build, recipe, arm, dest, fd):
    require(os.path.samestat(os.fstat(fd), (build.A/'research-gpu.lock').stat()), 'wrong GPU lock')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(ROOT/'train'))
    import train
    from pufferlib import _C
    import pufferlib.selfplay as sp
    import preload
    import preflight
    preflight.check_modules(train)
    import registry_pair as pair  # mock import must come AFTER the real trainer
    binding, = (build.PRIVATE/'pufferlib').glob('_C.*.so')
    require(SEED not in recipe.SEEDS and recipe is preload.recipe, 'unexpected recipe')
    require(Path(_C.__file__).resolve() == binding and _C is sp._C and _C.precision_bytes == 4, 'wrong binding')
    paths = {'A': ROOT/recipe.rsp.pins()['models']['142b']['path'], 'B': dest/'canary.bin'}
    hashes = {k: build.digest(p) for k, p in paths.items()}
    create, rollout = _C.create_pufferl, _C.rollouts
    vectors = []

    class Vector(train.NativeVector):
        def attach(self, trainer):
            super().attach(trainer)
            vectors.append(self)

    def reset_states(cfg):
        # br_chain_rows calls br_prepare but also steps the recurrent core.
        # Have rollouts_start_impl clear *all* group states after the primes.
        require(not cfg['reset_state'] and cfg['env']['action_repeat'] == 4, 'wrong trainer geometry')
        return create(dict(cfg, reset_state=True))

    class Captured(Exception):
        def __str__(self):
            return 'intentional diagnostic stop before first training update'

    def collect(trainer):
        v, = vectors
        out = probe(_C, trainer, v, train.bank_kits.read, arm, paths, hashes, rollout)
        raise Captured(out)

    # Use the D01 plain setup and its audits; borrow no training seed. The
    # intercepted bootstrap rollout exits via train.main's finally (_C.close).
    with tempfile.TemporaryDirectory(dir=dest) as tmp, patch.object(recipe, 'SEEDS', (SEED,)), \
            patch.object(train, 'NativeVector', Vector), patch.object(_C, 'create_pufferl', reset_states), \
            patch.object(_C, 'rollouts', collect), patch.object(_C, 'train', side_effect=RuntimeError('no train')):
        sys.argv = [__file__, *recipe.arguments(pair, None, 'plain', Path(tmp)/'run', SEED)]
        try:
            preload.run(train, 'plain')
        except Captured as capture:
            np.savez(dest/f'{arm}.npz', **capture.args[0])
        else:
            raise RuntimeError('bootstrap interception failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=Path, required=True, metavar='NEW_DIRECTORY')
    parser.add_argument('--worker', choices=ARMS, help=argparse.SUPPRESS)
    parser.add_argument('--fd', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    import build_private as build
    import recipe
    import preflight
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '0' and Path(sys.prefix) == build.A/'venv', 'use GPU 0 and RL venv')
    preflight.check_build()
    dest = args.gpu.resolve()
    if args.worker:
        return worker(build, recipe, args.worker, dest, args.fd)
    with (build.A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest.mkdir(mode=0o700, exist_ok=False)
        env = {k: os.environ[k] for k in ('HOME', 'PATH', 'LD_LIBRARY_PATH', 'TMPDIR', 'LANG') if k in os.environ}
        env.update(preflight.ENV)
        pins = recipe.rsp.pins()
        require(all(build.digest(ROOT/k) == pins['inputs'][k] for k in
                    ('native/artifacts/rl/libbopl_sim.so', 'native/fixtures/movement.rep', 'eval/layout.py')),
                'simulation or layout drift')
        model = pins['models']['142b']
        src = ROOT/model['path']
        sidecar = Path(str(src)+'.json')
        require(build.digest(src) == model['sha256'] and build.digest(sidecar) == model['metadata_sha256'], 'bad 142b')
        b = dest/'canary.bin'
        try:
            b.write_bytes(canary(src.read_bytes(), json.loads(sidecar.read_bytes())))
            b_hash = build.digest(b)
            runs = {}
            for arm in ARMS:
                cmd = [sys.executable, '-B', __file__, '--gpu', str(dest), '--worker', arm, '--fd', str(lock.fileno())]
                with (dest/f'{arm}.log').open('x') as log:
                    subprocess.run(cmd, pass_fds=(lock.fileno(),), cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=240)
                with np.load(dest/f'{arm}.npz', allow_pickle=False) as trace:
                    runs[arm] = dict(trace)
                require(build.digest(b) == b_hash, 'canary drift')
            result = dict(schema=1, seed=SEED, script=build.digest(Path(__file__)), pins=recipe.rsp.PINS_SHA,
                          a=model['sha256'], b=b_hash, reset_state=True,
                          private_receipt=build.digest(build.BUILD/'receipt.json'),
                          traces={k:build.digest(dest/f'{k}.npz') for k in ARMS}, **compare(runs))
            (dest/'route.json').write_text(json.dumps(result, indent=2)+'\n')
            print(json.dumps(result))
        finally:
            b.unlink(missing_ok=True)


if __name__ == '__main__':
    main()

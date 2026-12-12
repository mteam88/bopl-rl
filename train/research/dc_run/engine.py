"""DC01 private trainer. Only `resolve` may run without the supervisor's lock.

Witness the actual bank load calls, installed host tables, and the post-reset
and post-rollout boundaries. This binding has no device bank readback.
"""
from contextlib import redirect_stdout
import ctypes as C
import fcntl
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dc_run import study as s
from dc_train import deals
from response import run as rsp
from response.run import A, ROOT, canonical, digest, read, require


def trainer():
    require(digest(rsp.RECORD) == rsp.BUILD_SHA and rsp.fp32.receipt() == read(rsp.RECORD)
            and digest(rsp.BINDING) == read(rsp.RECORD)['binary'], 'private build drift')
    sys.path.insert(0, str(ROOT/'train'))
    import train as t
    from pufferlib import _C, pufferl, selfplay
    folder = rsp.fp32.PRIVATE/'pufferlib'
    require(Path(t.__file__).resolve() == ROOT/'train/train.py'
            and Path(_C.__file__).resolve() == rsp.BINDING and _C is selfplay._C is sys.modules['pufferlib._C']
            and Path(selfplay.__file__).resolve() == folder/'selfplay.py'
            and Path(pufferl.__file__).resolve() == folder/'pufferl.py'
            and _C.gpu and _C.precision_bytes == 4, 'wrong trainer or PufferLib runtime')
    return t, _C


def inputs(t, job, dest):
    a = t.arguments()
    require(a.output.resolve() == dest/'train' and a.seed == a.pool_seed == job['seed']
            and a.steps == job['updates'] * rsp.BATCH and a.schedule_steps == rsp.STEPS
            and a.minibatch_div == 2 and a.no_eval and a.no_in_run_rating
            and not (a.resume or a.sync_server or a.sync_rank or a.dump_rows or a.ema_decay or a.kl_reference)
            and a.gpus == 1 and a.ddp_rank < 0 and a.world_size in (0, 1) and a.sync_world == 1,
            'fresh local single-device training only')
    require((a.workers, a.buffers, a.banks, a.historical_every, a.horizon, a.team_every) == (192, 4, 2, 1, 128, 0)
            and a.learner_delay == 0 and not (a.single_slot_only or a.no_idle_hold or a.renewable_hold)
            and a.encoder == 'v4' and a.v4_ablate == 112, 'wrong geometry, delay, action flags or writer')
    require(a.opponents == 'self' and a.pool_size == 1 and not (a.n_scripted or a.pinned_bank or a.pinned_mirror
            or a.bank_kits or a.pinned_opponents or a.opponents_file or a.bot_kit or a.bank_groups)
            and a.min_games == a.snapshot_interval == a.opponent_timeout == rsp.STEPS + 1, 'unexpected opponent')
    rows = s.rows(job)
    require(a.loadout_set.resolve() == dest/'lineups.txt' and a.loadout_set.read_bytes() == rsp.table(rows)
            and a.loadouts == dict(s.config(job)['loadouts'], set_file=str(dest/'lineups.txt'))
            and a.loadouts['learner_first'] and a.loadouts['lineups'] == rows and not a.mirror_share,
            'wrong table or loadout routing')
    parent = rsp.pins()['models']['142b']
    require(a.init_weights.resolve() == ROOT/parent['path'] and t.checkpoint_identity(a.init_weights) ==
            {k: parent[k] for k in ('sha256', 'metadata_sha256')}, 'wrong bootstrap')
    return a


def resolve(t, native):
    """Stop the real CLI at its first config write, before any trainer is created."""
    import torch
    class Resolved(Exception):
        pass

    hashes = {}
    with TemporaryDirectory(prefix='dc01-config-') as tmp:
        for job in s.jobs(False) + s.jobs(True):
            dest = Path(tmp).resolve()/job['name']
            dest.mkdir()
            (dest/'lineups.txt').write_bytes(rsp.table(s.rows(job)))
            argv = job['argv'][3:]
            for flag, name in [('--output', 'train'), ('--loadout-set', 'lineups.txt')]:
                argv[argv.index(flag)+1] = str(dest/name)

            def capture(path, data):
                require(path == dest/'train/config.json', 'unexpected config write')
                raise Resolved(json.loads(canonical(data)))

            with patch.dict(os.environ, dict(rsp.TRAIN_ENV, CUDA_VISIBLE_DEVICES=''), clear=True), \
                    patch.object(sys, 'argv', argv), patch.object(t, 'atomic_json', capture), \
                    patch.object(torch.cuda, 'init'), patch.object(torch.cuda, 'set_device'), patch.object(torch, 'manual_seed'), \
                    patch.object(native, 'create_pufferl', side_effect=AssertionError('CPU probe only')), redirect_stdout(io.StringIO()):
                a = inputs(t, job, dest)
                with patch.object(t, 'arguments', return_value=a):
                    try:
                        t.main()
                    except Resolved as result:
                        cfg, = result.args
                    else:
                        raise RuntimeError('initial config not reached')
            bank_views(t.bank_kits.library(native), s.rows(job))  # installed full table and live symbols
            expected = s.config(job)
            require(not torch.cuda.is_initialized() and digest(dest/'train/style.bin') == cfg['style']['sha256']
                    and cfg['loadouts']['set_file'] == str(dest/'lineups.txt'), 'runtime, style or table drift')
            cfg['loadouts']['set_file'] = expected['loadouts']['set_file']
            require(canonical(cfg) == canonical(expected), f"{job['name']}: resolved config drift")
            hashes[job['name']] = s.design.pin(cfg)
    return hashes


def bank_views(lib, rows):
    """Inspect, never install. The ordinary D01 bank-kits path stays disabled."""
    require(C.c_int.in_dll(lib, 'bopl_loadout_set_count').value == 256
            and bytes((C.c_uint8 * (256*6)).in_dll(lib, 'bopl_loadout_sets')) == np.asarray(rows, 'u1').tobytes(),
            'installed loadout table differs')
    return tuple((C.c_int * 2).in_dll(lib, 'bopl_bank_'+suffix) for suffix in ('delay', 'actflags', 'ablate'))


CLOCKS = ('learner_steps', 'game_steps', 'opponent_game_decisions', 'matches')
FRAME = (deals.WORKERS, 22+6+4)
DTYPE = np.dtype('<i4')


def count_record(counts, live):
    delays, flags, writers = map(list, live)
    # Zero delay in this array inherits D9. Explicit D0 and mask 0
    # encode as 1; writer 0 inherits the learner's ablation 112.
    require(delays == flags == [1, 1] and writers == [0, 0], 'live bank delay, flags or writer drift')
    maps = counts['map_matches']
    require(all(type(counts[k]) is int for k in CLOCKS) and isinstance(maps, dict)
            and all(type(v) is int and v > 0 for v in maps.values()), 'noninteger counts')
    return dict({k: counts[k] for k in CLOCKS}, map_matches=maps, delays=delays, flags=flags, writers=writers)


def replay(job, dest):
    """Reconstruct exposure from the raw traces, not the worker's summary. CPU only."""
    total = job['updates']
    audit = deals.BoundaryAudit(job['seed'], s.rows(job), s.config(job)['training_maps'])
    size = FRAME[0] * FRAME[1] * DTYPE.itemsize
    require((dest/'deals.bin').stat().st_size == size*(1+total), 'wrong boundary trace size')
    with (dest/'deals.bin').open('rb') as trace, (dest/'counts.jsonl').open('rb') as counters, \
            patch.object(deals, 'ROLLOUTS', total):
        for _ in range(total + 1):
            frame = np.frombuffer(trace.read(size), DTYPE).reshape(FRAME)
            line = counters.readline()
            counts = json.loads(line)
            expected = count_record(counts, ([1, 1], [1, 1], [0, 0]))
            require(line == canonical(expected), 'noncanonical counters or wrong bank settings')
            audit.observe(frame[:, :22], frame[:, 22:28], frame[:, 28:], counts)
        require(not counters.read(1) and not trace.read(1), 'extra boundary data')
        witness = dict(loads=[str(dest/'train'/rsp.INITIAL)]*2, updates=total, exposure=audit.finish())
    require((dest/'witness.json').read_bytes() == canonical(witness), 'worker witness mismatch')
    return witness


def train(t, job, dest):
    a = inputs(t, job, dest)
    output = dest/'train'
    initial = str(output/rsp.INITIAL)
    parent_sha = rsp.pins()['models']['142b']['sha256']
    rows = s.rows(job)
    audit = deals.BoundaryAudit(a.seed, rows, a.training_maps)
    sp = t.native_selfplay
    state, step = sp.state, sp.step
    loads = []
    pool = None
    updates = 0
    total = job['updates']

    class Banks(sp.CheckedBackend):
        def load_frozen_bank(self, trainer, bank, path):
            require(pool is None and bank == len(loads) < 2 and path == initial, 'unexpected bank load or swap')
            require(t.registry.sha256_file(path) == parent_sha and t.registry.trained_delay(path) == 0
                    and t.registry.action_flags(path) == 0 and t.registry.writer_ablate(path) == 112,
                    f'bank {bank}: wrong weights or runtime settings')
            super().load_frozen_bank(trainer, bank, path)
            loads.append(path)

        def save_weights(self, trainer, path):
            raise ValueError('unexpected pool snapshot')

    def check_pool(p):
        require(p is not None and p is pool and loads == [initial]*2 and p['num_banks'] == len(p['banks']) == 2
                and not p['picks'] and p['pool'] == [dict(path=initial, name='self@0', permanent=False)]
                and all(b['group'] == 'all' and b['cur_opp_path'] == initial and b['pending_opp_path'] is None
                        and b['num_hist_envs'] == 96 for b in p['banks']), 'pool drift or pending swap')

    def preload(*args, **kwargs):
        nonlocal pool
        require(pool is None and loads == [initial]*2, 'expected two bank loads before pool setup')
        pool = state(*args, **kwargs)
        check_pool(pool)
        return pool

    def checked_step(trainer, backend, p, ledger, epoch):
        nonlocal updates
        require(epoch == updates < total and updates + 1 <= audit.n <= updates + 2, 'update or rollout out of order')
        check_pool(p)
        step(trainer, backend, p, ledger, epoch)
        check_pool(p)
        updates += 1

    class Vector(t.NativeVector):
        def reset(self):
            require(audit.n == -1, 'extra vector reset')
            check_pool(pool)
            super().reset()
            require(canonical(read(output/'config.json')) == canonical(s.config(job)), 'device config drift')
            self.bank_lib = t.bank_kits.library(self.backend)
            self.live = bank_views(self.bank_lib, rows)
            self.record(super().snapshot())

        def snapshot(self):
            # Overlap pre-collects batch one and skips collection on the final
            # update. The pool step alone would duplicate the final boundary.
            counts = super().snapshot()
            if counts['learner_steps']:
                self.record(counts)
            return counts

        def record(self, counts):
            record = count_record(counts, self.live)
            layout, kits, pins = t.bank_kits.read(self.bank_lib, self.gpu_obs_ptr, self.workers)
            audit.observe(layout, kits, pins, counts)
            trace.write(np.column_stack((layout, kits, pins)).astype(DTYPE, copy=False).tobytes())
            counters.write(canonical(record))

    with (dest/'deals.bin').open('xb') as trace, (dest/'counts.jsonl').open('xb') as counters, \
            patch.object(deals, 'ROLLOUTS', total), patch.object(t, 'arguments', lambda: a), \
            patch.object(t, 'NativeVector', Vector), patch.object(sp, 'CheckedBackend', Banks), \
            patch.object(sp, 'state', preload), patch.object(sp, 'step', checked_step):
        t.main()
        result = read(output/'result.json')
        require(result['status'] == 'complete' and updates == total and result['learner_steps'] == a.steps
                and result['step'] == 2*a.steps, 'incomplete training')
        check_pool(pool)
        exposure = audit.finish()
    with (dest/'witness.json').open('xb') as witness:
        witness.write(canonical(dict(loads=loads, updates=updates, exposure=exposure)))


def worker(mode, key, pin, fd):
    require(mode in ('canary', 'run') and all(os.environ.get(k) == v for k, v in rsp.TRAIN_ENV.items())
            and not any(k.startswith('BOPL') and k not in rsp.TRAIN_ENV for k in os.environ), 'wrong worker mode/env')
    require(os.path.samestat(os.fstat(int(fd)), (A/'research-gpu.lock').stat()), 'worker missing GPU lock')
    fcntl.flock(int(fd), fcntl.LOCK_EX | fcntl.LOCK_NB)
    short = mode == 'canary'
    folder = s.folder(short)
    plan = read(folder/'plan.json')
    spec = plan['spec']
    require(plan['pin'] == pin == s.design.pin(spec) and spec['canary' if short else 'trials'] == s.jobs(short),
            'unplanned job')
    s.check_sources(spec)
    job, = (j for j in s.jobs(short) if j['name'] == key)
    require(s.design.pin(s.config(job)) == spec['configs'][key], 'unplanned config')
    s.guard()
    t, _ = trainer()
    with patch.object(sys, 'argv', job['argv'][3:]):
        train(t, job, folder/key)


def main():
    require(Path.cwd() == ROOT and Path(sys.prefix) == A/'venv' and __debug__
            and os.getenv('PYTHONPATH') == str(rsp.fp32.PRIVATE), 'wrong engine environment')
    if sys.argv[1:] == ['resolve']:
        require(os.getenv('CUDA_VISIBLE_DEVICES') == '', 'CPU probe needs CUDA hidden')
        result = resolve(*trainer())
        print(canonical(result).decode(), end='')
    else:
        worker(*sys.argv[1:])


if __name__ == '__main__':
    main()

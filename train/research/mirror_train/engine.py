"""Isolated real parser/binding; CPU probe or lock-inheriting worker only."""
from contextlib import redirect_stdout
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
sys.path[:0] = [str(HERE.parent),str(HERE.parent/'exposure')]
from mirror_train import trial as mx
from mirror_train.trial import ROOT, A, deals, rsp, require, expect, digest, read, checksum
import preflight as pf
import preload


def inputs(t,a,job):
    share = mx.ARMS[job['arm']]
    require(a.seed == a.pool_seed == job['seed'] and a.steps == job['updates']*mx.LEARNER
            and a.schedule_steps == mx.STEPS and a.minibatch_div == 2 and a.no_eval and a.no_in_run_rating
            and not (a.resume or a.sync_server or a.sync_rank or a.dump_rows or a.ema_decay or a.kl_reference)
            and a.gpus == 1 and a.ddp_rank < 0 and a.world_size in (0,1) and a.sync_world == 1,
            'fresh, local single device only')
    require((a.workers,a.buffers,a.banks,a.historical_every,a.horizon,a.team_every) == (128,4,4,2,128,0)
            and a.learner_delay == 0 and not (a.single_slot_only or a.no_idle_hold or a.renewable_hold)
            and a.encoder == 'v4' and a.v4_ablate == 112, 'wrong geometry or action contract')
    require(a.opponents == 'self' and a.pool_size == 1 and not (a.n_scripted or a.pinned_bank or a.pinned_mirror
            or a.bank_kits or a.pinned_opponents or a.opponents_file or a.bot_kit)
            and a.min_games == a.snapshot_interval == a.opponent_timeout == mx.STEPS+1, 'unexpected opponent')
    require(a.mirror_share == share and a.loadouts == t.resolve_loadouts(pool=deals.IDS,mirror_share=share),
            'not uniform concrete with replacement')
    parent = rsp.pins()['models']['142b']
    require(a.init_weights.resolve() == ROOT/parent['path'] and
            t.checkpoint_identity(a.init_weights) == {k:parent[k] for k in ('sha256','metadata_sha256')},'wrong bootstrap')
    # As in D01 plain, turn on table introspection with four EMPTY tables only.
    a.bank_kits = True
    return None,None,[],[parent['sha256']]*4


def resolve(t,native):
    import torch
    class Resolved(Exception): pass
    hashes = {}
    controls = {}
    with TemporaryDirectory(prefix='mx01-config-') as tmp:
        for job in [*mx.jobs(False),*mx.jobs(True)]:
            dest = Path(tmp).resolve()/job['name']
            def capture(path,data):
                require(path == dest/'config.json','unexpected config write')
                raise Resolved(json.loads(rsp.canonical(data)))
            args = job['args'].copy()
            args[1] = str(dest)
            with patch.dict(os.environ,dict(mx.ENV,CUDA_VISIBLE_DEVICES=''),clear=True), \
                    patch.object(sys,'argv',['train.py',*args]),patch.object(t,'atomic_json',capture), \
                    patch.object(torch.cuda,'init'),patch.object(torch.cuda,'set_device'),patch.object(torch,'manual_seed'), \
                    patch.object(native,'create_pufferl',side_effect=AssertionError('CPU probe only')),redirect_stdout(io.StringIO()):
                a = t.arguments()
                inputs(t,a,job)
                with patch.object(t,'arguments',return_value=a):
                    try:
                        t.main()
                    except Resolved as result:
                        cfg, = result.args
                    else:
                        raise RuntimeError('initial config not reached')
            seed,n = job['seed'],job['updates']
            require(not torch.cuda.is_initialized() and len(set(cfg['training_maps'])) == 111
                    and digest(dest/'style.bin') == cfg['style']['sha256'],'runtime/maps/style')
            expect(cfg,seed=seed,learner_steps=n*mx.LEARNER,steps=n*mx.PHYSICAL,observation_delay_ticks=0,
                   learner_delay_ticks=0, optimizer='muon-adamw', evaluation_baseline=None,evaluation_baseline_identity=None,
                   native_binding_sha256=read(pf.build.BUILD/'receipt.json')['binary'])
            expect(cfg['native']['env'],seed=seed,learner_delay=0,observation_delay=9,action_repeat=4,banks=4,
                   historical_every=2,bank_kits=1,scripted_kinds=0,loadout_no_dup=0,
                   mirror_share_ppm=int(1_000_000*mx.ARMS[job['arm']]))
            expect(cfg['native']['vec'],primary_rows=48,num_buffers=4,num_frozen_banks=4,total_agents=448)
            expect(cfg['native']['train'],seed=seed,horizon=128,minibatch_size=12288,learning_rate=2e-5,
                   gae_lambda=.9,gamma=.995,total_timesteps=n*mx.PADDED,adam=2,adam_lr_scale=.5)
            expect(cfg['selfplay'],bank_groups=['all']*4,historical_games_per_bank=16,max_size=1,
                   min_games=mx.STEPS+1,snapshot_interval=mx.STEPS+1,opponent_timeout=mx.STEPS+1)
            shape = t.registry.policy_shape(a.init_weights)
            expect(shape,architecture=t.layout.V4_ARCHITECTURE,obs_size=cfg['layout']['obs_size'],hidden=cfg['hidden'],
                   num_layers=cfg['layers'],aim_fourier=cfg['aim_fourier'],aim_ar=cfg['aim_ar'],v4_shape=cfg['v4_shape'])
            hashes[job['name']] = checksum(cfg)
            del cfg['loadouts']['mirror_share'],cfg['native']['env']['mirror_share_ppm']
            require(controls.setdefault(seed,cfg) == cfg,'extra differences between treatments')
    return dict(configs=hashes,shape=shape,build=pf.BUILD_SHA,
                runtime=dict(copies=checksum(pf.check_build()),numpy=np.__version__,torch=torch.__version__))


def route():
    from bank_route import route as r
    folder = mx.ROUTE
    runs = {}
    for arm in r.ARMS:
        with np.load(folder/f'{arm}.npz',allow_pickle=False) as trace:
            runs[arm] = dict(trace)
    model = rsp.pins()['models']['142b']
    src = ROOT/model['path']
    data = r.canary(src.read_bytes(),read(Path(str(src)+'.json')))
    expected = dict(schema=1,seed=r.SEED,script=digest(Path(r.__file__)),pins=rsp.PINS_SHA,
                    a=model['sha256'],b=mx.sha256(data).hexdigest(),reset_state=True,private_receipt=pf.BUILD_SHA,
                    traces={arm:digest(folder/f'{arm}.npz') for arm in r.ARMS},**r.compare(runs))
    require(read(folder/'route.json') == expected, 'packed aim canary mismatch')
    return dict(receipt=digest(folder/'route.json'),logs={arm:mx.check_log(folder/f'{arm}.log') for arm in r.ARMS})


def worker(t):
    _,mode,key,pin,fd = sys.argv
    require(mode in ('canary','run') and all(os.environ[k] == v for k,v in mx.ENV.items()),'wrong worker mode/env')
    require(os.path.samestat(os.fstat(int(fd)),(A/'research-gpu.lock').stat()),'worker missing GPU lock')
    fcntl.flock(int(fd),fcntl.LOCK_EX|fcntl.LOCK_NB)
    short = mode == 'canary'
    folder = mx.SMOKE if short else mx.OUT
    spec = read(folder/'plan.json')['spec']
    job, = (j for j in spec['canary' if short else 'trials'] if j['name']==key)
    require(checksum(spec) == pin and {k:v for k,v in job.items() if k!='config_sha256'} in list(mx.jobs(short)),
            'unplanned job')
    mx.guard()
    dest = folder/key
    def validate(module,a,arm):
        require(module is t and sys.argv[1:] == job['args'] and arm == job['arm'],'worker command mismatch')
        return inputs(t,a,job)
    # Let preload.Vector inherit these hooks: it independently requires one reset,
    # a snapshot per completed rollout, exact clocks and live D0 bank state.
    class Vector(t.NativeVector):
        def reset(self):
            super().reset()
            require(checksum(read(dest/'train/config.json')) == job['config_sha256'],'resolved device config drift')
            self.routing = self.layout()[:,8:]
            self.record()

        def snapshot(self):
            counts = super().snapshot()
            if counts['learner_steps']:
                self.record()
            return counts

        def record(self):
            lay,kits,pins = t.bank_kits.read(self.kit_lib,self.gpu_obs_ptr,self.workers)
            require(np.array_equal(lay[:,8:],self.routing),'slot permutation drift')
            rows = np.column_stack((lay[:,6],pins[:,0],lay[:,4],kits,lay[:,5]))
            trace.write(rows.astype(deals.DTYPE,copy=False).tobytes())

    with (dest/'deals.bin').open('xb') as trace, patch.object(preload,'inputs',validate), \
            patch.object(t,'NativeVector',Vector), patch.object(sys,'argv',['train.py',*job['args']]):
        preload.run(t,job['arm'])


def main():
    require(Path.cwd()==ROOT and Path(sys.prefix)==A/'venv' and os.getenv('PYTHONPATH') == str(mx.PRIVATE)
            and __debug__ and pf.ENV == mx.ENV,'wrong engine environment')
    pf.check_build()
    sys.path.insert(0,str(ROOT/'train'))
    import train as t
    native = pf.check_modules(t)
    if sys.argv[1:] in (['resolve'],['route']):
        require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU probe needs CUDA hidden')
        result = resolve(t,native) if sys.argv[1]=='resolve' else route()
        print(rsp.canonical(result).decode(),end='')
    else:
        worker(t)


if __name__ == '__main__':
    main()

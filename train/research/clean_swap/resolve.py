"""CL01: CPU parser check against the private exposure runtime. Never allocate a trainer."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT/'native/artifacts/rl'
PRIVATE = A/'exposure01-fp32-build/dependency'
SEED = 98304 + 781
INTERVAL = 14_745_600
LEARNER, PHYSICAL, PADDED = 24576, 32768, 40960
UPDATES = 1000


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def guard():
    for path in (ROOT, ROOT/'train', HERE.parent, HERE, ROOT/'native', A.parent, A,
                 *(A/name for name in ('horizon01','teacher_screen01','defense01','response01','br01',
                                       'qm01','fm01','fm01-canary','cl01'))):
        require(not (path/'PAUSE').exists(), f'paused: {path}')


def runtime():
    guard()
    require(os.sched_getaffinity(0) == {7} and os.nice(0) == 19 and os.getenv('PYTHONNOUSERSITE') == '1'
            and all(os.getenv(k+'_NUM_THREADS') == '1' for k in ('OPENBLAS','OMP','MKL','RAYON','NUMEXPR'))
            and not {'PYTHONPATH','LD_PRELOAD','LD_AUDIT','LD_LIBRARY_PATH','PYTHONHOME'} & os.environ.keys(),
            'use the pinned single-thread CPU command')
    require(__debug__ and sys.dont_write_bytecode and Path.cwd() == ROOT and Path(sys.prefix) == A/'venv'
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_TF32_OVERRIDE') == '0'
            and not any(k.startswith('BOPL') for k in os.environ), 'use clean CPU-only RL venv')
    sys.path[:0] = [str(HERE.parent/'exposure'), str(PRIVATE), str(ROOT/'train')]
    import preflight as p
    require(p.build.PRIVATE == PRIVATE and Path(p.__file__).resolve() == HERE.parent/'exposure/preflight.py',
            'unexpected dependencies')
    copies = p.check_build()
    import train as t
    import torch
    require(Path(t.__file__).resolve() == ROOT/'train/train.py' and not torch.cuda.is_initialized(), 'imports')
    return p, t, p.check_modules(t), torch, copies


def argv(dest):
    return ['train.py', '--output', str(dest), '--game', str(A/'libbopl_sim.so'), *f'''
        --steps {UPDATES*LEARNER} --seed {SEED} --learner-delay 0
        --workers 128 --buffers 4 --banks 2 --historical-every 2 --training-maps training-111
        --episode-ticks 10800 --loadout-pool all-1 --opponents self --pool-size 2
        --pfsp-f hard --pfsp-p 0 --pool-seed 0 --pfsp-window 512 --min-games 24576001
        --snapshot-interval {INTERVAL} --opponent-timeout {INTERVAL} --checkpoint-every {INTERVAL}
        --encoder v4 --hidden 512 --layers 1 --aim-fourier 4 --aim-ar 1 --v4-set-dim 128
        --v4-set-inner 64 --v4-flat-dim 256 --v4-ffn-dim 512 --v4-critic-dim 512
        --v4-critic-privileged 1 --v4-mean-pool 1 --v4-ablate 112 --v4-ent-attn 4
        --v4-pre-ffn-dim 512 --v4-critic-bins 21 --v4-belief-aux 1 --v4-geo-ext 1
        --v4-full-rows 0 --v4-row-budget 6,12,18,8 --optimizer muon-adamw --learning-rate 0.0004852184640654399
        --adam-lr 0.0003 --weight-decay 0.00015 --vf-coef 0.5 --horizon 128 --learner-passes 1 --minibatch-div 4
        --gamma .995 --gae-lambda .9 --reward-kill 0.2883693237829292 --reward-timeout -1
        --style styles/offense_kill_12_fast.toml --style-fade-steps 1000000000000000000 --no-eval --no-in-run-rating
        --entropy 0.008 --entropy-floor 0.001 --entropy-half-life 500000000 --entropy-head-scale 0.04,1.5,0.25
        --entropy-free-rows 1 --metrics-every 245760
    '''.split()]


def check_args(t, a, dest):
    require(sys.argv == argv(dest) and a.output == dest and a.seed == SEED and a.pool_seed == 0,
            'recipe drift')
    require(not (a.resume or a.init_weights or a.kl_reference or a.sync_server or a.sync_rank or a.dump_rows
                 or a.evaluation_baseline or a.evaluation_opponents is not None or a.opponents_file or a.n_scripted or a.pinned_bank or a.pinned_mirror
                 or a.bank_kits or a.pinned_opponents or a.mirror_share or a.team_every)
            and a.opponents == 'self' and a.gpus == a.sync_world == 1 and a.world_size in (0, 1) and a.ddp_rank < 0
            and a.no_eval and a.no_in_run_rating, 'not isolated scratch')
    require(a.learner_delay == 0 and not (a.single_slot_only or a.no_idle_hold or a.renewable_hold)
            and a.v4_ablate == 112 and a.loadouts == t.resolve_loadouts(pool=t.loadout_pool('all-1')),
            'action/observation or loadout drift')


def environment(p):
    return dict(p.ENV, CUDA_VISIBLE_DEVICES='', RAYON_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')


def effective(dest):
    env = os.environ.copy()
    require(env['BOPL_RL_LOG_DIR'] == str(dest/'game-logs'), 'unexpected log directory')
    return dict(env, BOPL_RL_LOG_DIR='OUTPUT/game-logs')


def resolve(rt):
    guard()
    p, t, native, torch, copies = rt
    class Captured(Exception):
        pass
    with TemporaryDirectory(prefix='cl01-config-') as tmp:
        dest = Path(tmp).resolve()/'scratch'
        env = environment(p)
        with patch.dict(os.environ, env, clear=True), patch.object(sys, 'argv', argv(dest)), \
                patch.object(t.signal, 'signal'), patch.object(t.registry, 'load', side_effect=AssertionError('registry')), \
                patch.object(t, 'checkpoint_identity', side_effect=AssertionError('checkpoint')), \
                patch.object(torch.cuda, 'init'), patch.object(torch.cuda, 'set_device'), patch.object(torch, 'manual_seed'), \
                patch.object(native, 'create_pufferl', side_effect=Captured) as create, redirect_stdout(StringIO()):
            a = t.arguments()
            check_args(t, a, dest)
            with patch.object(t, 'arguments', return_value=a):
                try:
                    t.main()
                except Captured:
                    at_create = effective(dest)
                else:
                    raise RuntimeError('allocation sentinel not reached')
        require(not torch.cuda.is_initialized() and create.call_count == 1, 'device or call count')
        cfg = json.loads((dest/'config.json').read_bytes())
        native_args = create.call_args.args[0].copy()
        require(native_args.pop("nccl_id") == b"", "distributed setup")
        require(p.checksum(dict(native_args, nccl_id="")) == p.checksum(cfg['native']), 'native args differ')
        maps = sorted(set(range(124)) - {3,4,10,14,27,41,49,63,68,73,90,95,107})
        require(cfg['training_maps'] == maps and p.build.digest(dest/'style.bin') == cfg['style']['sha256'],
                'maps/style')
        expect = p.rsp.expect
        expect(cfg, seed=SEED, steps=UPDATES*PHYSICAL, learner_steps=UPDATES*LEARNER,
               observation_delay_ticks=0, learner_delay_ticks=0, evaluation_baseline=None,
               evaluation_baseline_identity=None, frozen_opponents=[],
               native_binding_sha256=p.rsp.read(p.build.BUILD/'receipt.json')['binary'])
        expect(cfg['native'], seed=SEED, load_model_path=None, load_enemy_model_path=None, load_id=None,
               cudagraphs=1, world_size=1, reset_state=False)
        e = cfg['native']['env']
        require('bank_kits' not in e and 'bank_kits' not in cfg, 'bank kits enabled')
        for i, suffix in enumerate(('', '_hi', '_2', '_3')):
            require(e['training_map_mask'+suffix] == sum(1 << (m%31) for m in maps if m//31 == i),
                    'native map mask')
        expect(e, players=2, slots=3, mode=0, loadout_pool=2147446780, loadout_pool_hi=255, seed=SEED, learner_delay=0, observation_delay=9, action_repeat=4,
               warmup_ticks=240, banks=2, historical_every=2, max_episode_ticks=10800, stocks=0, scripted_kinds=0,
               loadout_no_dup=0, mirror_share_ppm=0)
        expect(cfg['native']['vec'], primary_rows=48, num_buffers=4, num_frozen_banks=2, total_agents=320)
        expect(cfg['native']['train'], seed=SEED, horizon=128, minibatch_size=6144, gae_lambda=.9, gamma=.995,
               total_timesteps=UPDATES*PADDED)
        expect(cfg['selfplay'], bank_groups=["all"]*2, seed=0, pfsp_p=0, historical_games_per_bank=32, min_games=24576001,
               snapshot_interval=INTERVAL, opponent_timeout=INTERVAL)
        return dict(config=cfg, argv=argv('OUTPUT'), env=env, at_create=at_create, runtime=p.checksum(copies),
                    build=p.BUILD_SHA, numpy=sys.modules['numpy'].__version__, python=sys.version)


if __name__ == '__main__':
    require(len(sys.argv) == 1, 'no launch or overrides')
    rt = runtime()
    result = resolve(rt)
    print(rt[0].checksum(result), 'CPU recipe only')

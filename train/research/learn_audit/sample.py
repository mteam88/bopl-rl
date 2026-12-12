"""CPU, zero-delay, sampled 1v1 policy-vs-itself trajectories for priority audit."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', BOPL_QUIET_OVERFLOW='1', BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1', BOPL_RL_NO_RECORD='1')
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
sys.path.insert(0, str(ROOT / 'eval'))
from environment import Environment, configure
from telemetry import FIELDS
import native_policy


def collect(path, seed, nrows, horizon=128):
    p, meta = native_policy.load(path)
    p.use_fast_path(value=True)
    cfg = meta['config']
    stepper = native_policy.Stepper(p, 2)
    assert p.v4_shape['critic_bins'] == 21 and cfg['stocks'] == 0 and cfg['native']['train']['horizon'] == horizon
    style = (ART / 'renew_ab/direct_12401/style.bin').read_bytes()
    assert hashlib.sha256(style).hexdigest() == cfg['style']['sha256']
    assert cfg['reward']['self_death'] == 0
    gen = np.random.default_rng(seed)
    maps = cfg['training_maps']
    kits = cfg['loadouts']
    assert not kits['no_dup'] and not kits['mirror_share']
    def kit():
        if gen.random() < kits['kits_share']:
            return kits['kits'][gen.integers(len(kits['kits']))]
        return gen.choice(kits['pool'], 3).tolist()
    vals, rewards, done, ticks, bonus = np.zeros((5, nrows*horizon//2, 2), dtype=np.float64)
    actions = np.zeros((2, 3), dtype=np.int32)
    cols = [FIELDS.index('reward_'+k) for k in ('outcome', 'kills', 'deaths')]
    with Environment(seed, maps[0], cfg['episode_ticks'], delay=0, reward=cfg['reward']) as env:
        for seat in range(2):
            env.set_layout(seat, 4, p.v4_shape['ablate'])
            env.set_actflags(seat, p.actflags)
        assert env.install_style(style) == 1
        for i in range(len(vals)):
            if i==0 or env.ended:
                lineup = kit()+kit()
                env.configure_loadouts(dict(kits, pool=[], lineups=[lineup]))
                env.reset(int(gen.integers(2**31)), int(gen.choice(maps)))
                assert sum(env.loadouts, []) == lineup
                stepper.state.fill(0.)
                prev = np.zeros(2)
            stepper.step(env.rows)
            noise = gen.gumbel(size=env.mask.shape)
            noise[env.mask==0] = -np.inf
            logits = stepper.game_logits()
            actions[:,1] = np.argmax(logits[:,256:272]+noise[:,256:272], 1)
            if p.aim_ar:
                logits = stepper.game_logits(actions[:,1])
            actions[:,0] = np.argmax(logits[:,:256]+noise[:,:256], 1)
            actions[:,2] = np.argmax(logits[:,272:]+noise[:,272:], 1)
            vals[i] = stepper.out[:,-1]
            ticks[i] = env.state.header.episode_ticks
            env.step(actions)
            pay = np.array([row['pay'][0] for row in env.style_tallies()])
            bonus[i] = pay-prev
            prev = pay
            rewards[i] = env.telemetry[:,cols].sum(1)+bonus[i]
            done[i] = env.ended
    return dict(values=vals, rewards=rewards, done=done, ticks=ticks, bonus=bonus,
                checkpoint=meta['weights_sha256'], seed=seed)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,default=ART/'v5_h512_142b/v5-142b-ema.bin')
    ap.add_argument('--rows',type=int,default=192)
    ap.add_argument('--seed',type=int,default=48801)
    ap.add_argument('--out',type=Path,required=True)
    a = ap.parse_args(); assert a.rows>0 and a.rows%2==0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    configure(a.out.parent/'logs', ART/'libbopl_sim.so')
    t = time.monotonic()
    data = collect(a.checkpoint, a.seed, a.rows)
    np.savez_compressed(a.out, **data)
    print(json.dumps({'out':str(a.out),'decisions':data['done'].size,'matches':int(data['done'].sum()//2),'value_std':float(data['values'].std()),'seconds':time.monotonic()-t}))

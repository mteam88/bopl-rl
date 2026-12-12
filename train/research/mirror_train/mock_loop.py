"""Disposable CPU exercise of the canary worker and receipt. Not strength evidence."""
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import engine
from engine import mx, deals, require, ROOT


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__, 'must hide CUDA')
    sys.path.insert(0,str(ROOT/'train'))
    import train as t
    import pufferlib
    import torch
    native = Mock(__file__=engine.pf.check_modules(t).__file__,gpu=True)
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        enter = stack.enter_context
        folder = Path(tmp)/'canary'
        enter(patch.object(mx,'SMOKE',folder))
        spec = mx.plan()
        job = spec['canary'][1]
        dest = folder/job['name']
        dest.mkdir(parents=True)
        mx.save(folder/'plan.json',dict(spec=spec,pin=mx.checksum(spec)))
        lock = enter((Path(tmp)/'research-gpu.lock').open('a'))
        maps = t.map_ids('training-111')
        draws = deals.stream(job['seed'],job['arm'],maps,mx.SHORT+2)
        lay = np.zeros((128,22),np.int32)
        pins = np.zeros((128,4),np.int32)
        pins[1::2,3] = 1
        device = {}
        trainer = SimpleNamespace(global_step=0,hypers=SimpleNamespace(prio_beta0=.5))
        weights = (ROOT/spec['parent']['path']).read_bytes()
        n = 0
        def attach(v,_):
            v.gpu_obs_ptr = 0
            lay[:,[0,1,2,3,5]] = v.expected_layout()
        def read(*_):
            lay[:,4] = draws[n+1,:,1]
            lay[:,6] = n+2
            lay[:,7] = n*128
            pins[:,0] = draws[n+1,:,0]
            return lay,draws[n+1,:,2:8],pins
        def rollout(_):
            nonlocal n
            n += 1
            return .1
        def snapshot(*_):
            return dict(t.empty_counters(),learner_steps=n*mx.LEARNER,game_steps=n*mx.PHYSICAL,
                        opponent_game_decisions=n*8192,matches=n*128,
                        map_matches=dict(Counter(map(str,draws[1:n+1,:,0].ravel()))))
        def train(_):
            trainer.global_step += mx.PADDED
        def log(_):
            epoch = trainer.global_step//mx.PADDED
            env = dict(n=1,**{f'hist_n_bank_{b}':16 for b in range(4)})
            loss = dict(policy=0,value=0,kl=0,entropy=1,clipfrac=0,gradient_norm=1,learning_rate=2e-5,entropy_coefficient=.0005)
            return dict(env=env,perf={},loss=loss,agent_steps=trainer.global_step,epoch=epoch)
        native.create_pufferl.return_value = trainer
        native.rollouts.side_effect = native.rollouts_finish.side_effect = rollout
        native.train.side_effect = train
        native.log.side_effect = log
        native.bopl_v4_overflow.return_value = [0]*4
        native.num_rollout_slots.return_value = 2
        native.save_weights.side_effect = lambda _,p: Path(p).write_bytes((bytes([weights[0]^1])+weights[1:]) if n else weights)
        native.load_frozen_bank.side_effect = lambda _,i,p: device.update({i:Path(p).read_bytes()})
        native.frozen_bank_bytes.side_effect = lambda _,i:device[i]
        enter(patch.object(engine,'A',Path(tmp)))
        enter(patch.object(mx,'ENV',dict(mx.ENV,CUDA_VISIBLE_DEVICES='')))
        enter(patch.dict(os.environ,mx.ENV))
        enter(patch.object(mx,'guard'))
        enter(patch.object(sys,'argv',['engine.py','canary',job['name'],mx.checksum(spec),str(lock.fileno())]))
        enter(patch.object(torch.cuda,'init'))
        enter(patch.object(torch.cuda,'set_device'))
        enter(patch.object(torch,'manual_seed'))
        enter(patch.object(pufferlib,'_C',native))
        enter(patch.dict(sys.modules,{'pufferlib._C':native}))
        enter(patch.object(t.signal,'signal'))
        enter(patch.object(t.StyleBinding,'read',return_value=None))
        enter(patch.object(t.NativeVector,'attach',attach))
        enter(patch.object(t.NativeVector,'layout',lambda v:lay.copy()))
        enter(patch.object(t.NativeVector,'reset',lambda v:None))
        enter(patch.object(t.bank_kits,'read',read))
        enter(patch.object(t.counters,'snapshot',snapshot))
        with (dest/'train.log').open('x') as f, redirect_stdout(f):
            engine.worker(t)
        require(not torch.cuda.is_initialized() and native.train.call_count==mx.SHORT,'unexpected CUDA or loop count')
        check = mx.progress(spec,job,dest)
        check(os.getpid())
        check(os.getpid())  # no duplicate metric reads on recheck
        rec = mx.receipt(spec,job,dest)
        require(rec['deals']['completed']['games']==128*mx.SHORT,'receipt')
        sidecar = Path(rec['path']+'.json')
        meta = mx.read(sidecar)
        meta['config']['learner_delay_ticks'] = 9
        sidecar.write_bytes(mx.canonical(meta))
        try:
            mx.receipt(spec,job,dest)
        except ValueError as e:
            require('endpoint drift' in str(e),'unexpected receipt failure')
        else:
            raise AssertionError('tampered sidecar accepted')


if __name__=='__main__':
    main()

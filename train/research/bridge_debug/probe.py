"""Numerics only. No game files, training, panel inputs or scorer. Run once under GPU lock."""
from copy import copy
import fcntl
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from scratch_bridge import run as b
from history_gap.parity import transposed, tally
from kit_transfer import kit_transfer as k
from response.run import A, canonical, digest, require, preflight

gpu, torch = b.h.gpu, b.h.gpu.torch
OUT = A/'bridge-numerics01'


class Tap:
    def __init__(self, w):
        self.w = w

    def __rmatmul__(self, y):
        self.raw = y @ self.w
        return self.raw


def law(policy, raw, mask):
    """FP64 analysis of every conditional combo, not only the sampled one."""
    offset = gpu.layout.decoder_buttons_offset(policy.aim_fourier, policy.aim_ar)
    blocks = raw[:, :offset].double().reshape(len(mask), -1 if policy.aim_ar else 1,
                                            gpu.layout.aim_block_width(policy.aim_fourier))
    if policy.aim_fourier:
        blocks = blocks @ gpu.policy_v4.fourier_aim_matrix(policy.aim_fourier, torch.double).to(raw.device).t()
    prob = lambda x, m: x.double().masked_fill(m == 0, -torch.inf).softmax(-1)
    btn = prob(raw[:, offset:offset+16], mask[:, 256:272])
    hold = prob(raw[:, offset+16:offset+21], mask[:, 272:])
    return (btn.unsqueeze(-1)*prob(blocks, mask[:, None, :256])).flatten(1), hold


def compare(stats, name, p, q):
    # Product of (buttons,aim) with independent hold. Triangle inequality gives joint upper bound.
    tv = sum((x-y).abs().sum(-1)/2 for x,y in zip(p,q))
    require(torch.isfinite(tv).all().item(), 'invalid probability')
    row = stats.setdefault(name, dict(rows=0, sum_tv_bound=0., max_tv_bound=0., mode_changes=0))
    row['rows'] += len(tv)
    row['sum_tv_bound'] += tv.sum().item()
    row['max_tv_bound'] = max(row['max_tv_bound'], tv.max().item())
    row['mode_changes'] += int(torch.stack([x.argmax(-1)!=y.argmax(-1) for x,y in zip(p,q)]).any(0).sum())


def guard():
    b.train.guard()
    for path in (OUT, b.OUT, b.SOURCE/'panel', A/'defense01/gate', k.OUT, k.tx.OUT):
        require(not (path/'PAUSE').exists(), 'paused')


def probe(a, rival, seed, cap):
    stats = {}
    variants = {}
    act, sample = gpu.FastV4Actor.act, gpu._sample_categorical

    @torch.inference_mode()
    def check(actor, obs, mask, state, **kwargs):
        guard()
        policy = actor.policy
        if actor not in variants:
            views = transposed(actor)
            head = copy(actor)
            head.w_actor_t = views.w_actor_t
            dbl = gpu.policy_v4.PolicyV4(policy.flat.double(), policy.hidden, policy.num_layers,
                                         policy.aim_fourier, policy.aim_ar, **policy.shape)
            variants[actor] = [views, head, dbl, state.clone(), state.double()]
        views, head, dbl, carry, carry64 = variants[actor]
        out = stats.setdefault(str(actor.path.relative_to(b.ROOT)), {})
        require(len(obs)==248 and not actor.use_bf16 and tuple(kwargs['temperature'])==(1.,)*3, 'settings')
        raw, hidden = policy.step_raw(obs, state)
        recur, variants[actor][3] = policy.step_raw(obs, carry)
        high, variants[actor][4] = dbl.step_raw(obs.double(), carry64)
        for tag, variant in [('fast',actor),('head',head),('views',views)]:
            calls = []
            tap = Tap(variant.w_actor_t)

            def trace(logits, allowed, temp, gen):
                calls.append((logits, allowed))
                if tag == 'fast':
                    return sample(logits, allowed, temp, gen)
                return actions[:, (1,2,0)[len(calls)-1]].long()

            with patch.object(gpu,'_sample_categorical',trace), patch.object(variant,'w_actor_t',tap):
                taken, updated = act(variant,obs,mask,state,**kwargs)
            buttons, hold, aim = calls
            actual, allowed = [torch.cat(x,1) for x in zip(aim,buttons,hold)]
            require(torch.equal(allowed, mask!=0), 'mask')
            if tag == 'fast':
                actions, new = taken, updated
                expected, _ = policy.game_logits(raw, buttons=actions[:,1])
                fast = torch.cat((tap.raw[:,:policy.width],raw[:,-1:]),1)
                decoded, _ = policy.game_logits(fast, buttons=actions[:,1])
                tally(out, 'decoder_only', actual, decoded)
                for key, sl in [('aim',slice(256)),('buttons',slice(256,272)),('hold',slice(272,277))]:
                    tally(out,key,actual[:,sl],expected[:,sl])
                if 'first_miss' not in out:
                    bad = (~torch.isclose(actual,expected,atol=2e-4,rtol=2e-5)).nonzero()
                    if len(bad):
                        out['first_miss'] = dict(call=out.get('calls',0), failures=len(bad),
                            first=bad[0].tolist(), max_abs=(actual-expected).abs().max().item())
                p = law(policy,fast,mask)
                for name, other in [('step',raw),('recurrent',recur),('double_recurrent',high)]:
                    compare(out,name,p,law(policy,other,mask))
                tally(out,'recurrent_state',new.transpose(0,1),variants[actor][3].transpose(0,1))
            require(torch.equal(taken, actions), 'action replay')
            tally(out,tag+'_decoded',actual,expected)
            tally(out,tag+'_hidden',updated.transpose(0,1),hidden.transpose(0,1))
            tally(out,tag+'_raw',tap.raw[:,:policy.width],raw[:,:policy.width])
        out['calls'] = out.get('calls',0)+1
        return actions,new

    opts = dict(b.h.settings('random',seed),pairs=124,n_slots=248,max_ticks=cap,device='cuda')
    with patch.object(gpu.FastV4Actor,'act',check):
        result = gpu.evaluate_matchup(str(a), str(rival), **opts)
    require(result['delay_a']==result['delay_b']==0 and len(stats)==2,'bad fixture')
    return dict(seed=seed, cap=cap, stats=stats)


def main():
    require(len(sys.argv)==2 and sys.argv[1]=='--gpu' and __debug__,'explicit diagnostic only')
    signal.alarm(300)
    with (A/'research-gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight()
        guard()
        require(b.gate.checksum(b.freeze())=='956b7aafe73c643cd491423b3b0030dcb07a84ad2f94c603f1454f2084303771','B01 drift')
        require(not any(key.startswith('BOPL') for key in os.environ),'overrides')
        start,_,seed = next(b.candidates())
        runs = [(start,b.m.BASE,seed,256), (k.p.endpoint('r12881',0),k.RIVALS['70b'],493000000,512),
                (k.p.endpoint('r13137',0),k.RIVALS['s2'],493001000,512),
                (b.m.BASE,k.tx.RIVALS['k2'],493002000,512)]
        def hashes():
            return {str(p.relative_to(b.ROOT)):digest(p) for p in [Path(__file__).resolve(),Path(sys.modules['history_gap.parity'].__file__),
                    Path(gpu.__file__),Path(gpu.policy_v4.__file__),*(Path(b.ENV[key]) for key in ('BOPL_GPU_EVAL_LIB','BOPL_RL_GAME')),
                    *(f for pair in runs for path in pair[:2] for f in [path,path.with_suffix('.bin.json')])]}
        before = hashes()
        OUT.mkdir(mode=0o700)
        os.environ.update(dict(b.ENV,BOPL_RL_LOG_DIR=str(OUT/'logs')))
        torch.set_float32_matmul_precision('highest')
        require(torch.cuda.device_count()==1 and not torch.backends.cuda.matmul.allow_tf32,'precision/device')
        reports = []
        for pair in runs:
            preflight(allow_self=True)
            reports.append(probe(*pair))
        guard()
        require(hashes()==before, 'input drift')
        with (OUT/'report.json').open('xb') as f:
            f.write(canonical(dict(inputs=before,torch=torch.__version__,device=torch.cuda.get_device_name(),runs=reports)))
        print(digest(OUT/'report.json'))


if __name__=='__main__':
    main()

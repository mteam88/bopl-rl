"""Private R01 parity probe. No new fixtures, no search rollouts or saved outputs."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from menu import Menu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R01 = ROOT/'native/artifacts/rl/rank01/rank.so'

# Only in the temporary audit library: inspect (or replace for synthetic tests)
# actor rows from a private R01 handle. Never loaded by the inference path.
AUDIT = r'''
#include "bopl_search.h"
#include "menu.c"
void permutation(uint64_t key, int n, int *order) { shuffle(key,n,order); }
uint64_t snapshot(BoplSearch *s, int seat, float *row, int replace) {
    float *r=s->root_rows+seat*166;
    if (replace) {
        memcpy(r,row,166*sizeof(float));
        bopl_policy_eval_game_logits(s->policy,s->root_rows,NULL,s->root_logits);
    } else memcpy(row,r,166*sizeof(float));
    return s->rng;
}
void logp_ref(BoplSearch *s, int seat, int32_t (*actions)[3], float (*out)[3]) {
    const unsigned char *m=s->env->action_mask+seat*BOPL_LOGITS;
    for (int i=0; i<4; ++i) {
        int combos[BOPL_MAX_PLAYERS]={0}; combos[seat]=actions[i][1];
        float lp[BOPL_LOGITS];
        bopl_policy_eval_game_logits(s->policy,s->root_rows,combos,s->logits);
        const float *r=s->logits+seat*BOPL_DECODER;
        bopl_search_log_softmax(r,m,256,lp);
        bopl_search_log_softmax(r+256,m+256,16,lp+256);
        bopl_search_log_softmax(r+272,m+272,5,lp+272);
        out[i][0]=lp[actions[i][0]]; out[i][1]=lp[256+actions[i][1]]; out[i][2]=lp[272+actions[i][2]];
    }
}
'''


def setup(tmp):
    assert hashlib.sha256(R01.read_bytes()).hexdigest() == 'e99de62111b6ea5dd600cc2241bcfd09735240120898c93a9ea43728d94a3d3a'
    lib = Path(tmp)/'test.so'
    aim = Path(tmp)/'aim.o'
    subprocess.run(['cc','-std=gnu11','-O3','-march=native','-ffast-math','-DX01_AIM_ONLY',
                    '-fPIC','-Itrain','-c',str(HERE/'menu.c'),'-o',str(aim)],cwd=ROOT,check=True)
    subprocess.run(['cc','-std=c11','-O3','-Wall','-Wextra','-Werror','-Wno-unused-function',
                    '-fPIC','-shared','-Itrain','-Isim/abi',f'-I{HERE}','-x','c','-','-x','none',
                    str(aim),str(R01),'-lm','-Wl,-z,defs','-o',str(lib)], input=AUDIT, text=True, cwd=ROOT, check=True)
    audit = C.CDLL(str(lib))
    i32 = np.ctypeslib.ndpointer(np.int32, flags='C')
    f32 = np.ctypeslib.ndpointer(np.float32, flags='C')
    audit.permutation.argtypes = [C.c_uint64,C.c_int,i32]
    audit.permutation.restype = None
    audit.snapshot.argtypes = [C.c_void_p,C.c_int,f32,C.c_int]
    audit.snapshot.restype = C.c_uint64
    audit.logp_ref.argtypes = [C.c_void_p,C.c_int,i32,f32]
    audit.logp_ref.restype = None
    return audit


def run(tmp):
    audit = setup(tmp)
    menu = Menu(audit)
    os.environ['BOPL_RESEARCH_LIBRARY'] = str(R01)
    os.environ['BOPL_RL_FORM_BODY'] = '1'
    os.environ['BOPL_QUIET_OVERFLOW'] = '1'
    for k in ('BOPL_RL_ABILITY_SPAWNS','BOPL4_ABLATE','BOPL_AGENT_SHADOW_SOURCE'):
        os.environ.pop(k, None)
    sys.path[:0] = [str(ROOT/x) for x in ('eval','league','native/tools','train/research/rank_next')]
    import games
    from environment import Environment
    from gate import Gate, decision_key
    from native_policy import load, writer_ablation
    from search_policy import Handle
    games.configure(tmp)
    pilot = json.loads((HERE.parent/'rank_retest/pilot.json').read_bytes())
    for path, digest in pilot['sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest
    p,_ = load(ROOT/'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin', library=str(R01))
    assert p.width == 165 and p.aim_fourier == 4 and p.aim_ar and writer_ablation(p) == 112
    rng = np.random.default_rng(9830)
    for i in range(4096):
        fields = [int(rng.integers(2**32)), int(rng.integers(2**24)), i%2]
        key = decision_key(*fields)
        n = 2+i//2%2
        order = np.arange(3,dtype=np.int32)
        audit.permutation(key,n,order)
        assert order[:n].tolist() == np.random.default_rng([*fields,104]).permutation(np.arange(n)).tolist()

    class Unranked(Gate):
        def _rank(self,side,menu,seed):
            return 0,[0.]*4  # exercise the real R01 menu, stop before any shadow step

    timings, errors = [], []
    real = synthetic = 0
    def compare(h, seat, row, raw, key):
        mask=h.env.mask[seat]
        _, _, _, expected = Unranked(h,'D').choose(seat,raw,key)
        before = (row.copy(),mask.copy(),raw.copy())
        start = time.thread_time_ns()
        choices, lp = menu.build(row, mask, raw, key)
        timings.append(time.thread_time_ns()-start)
        assert choices.tolist()==expected and len(set(map(tuple, choices)))==4, (key,choices,expected)
        assert all(np.array_equal(a,b) for a,b in zip(before,(row,mask,raw)))
        ref = np.empty_like(lp)
        audit.logp_ref(h.ptr,seat,choices,ref)
        errors.append(float(np.max(abs(ref-lp))))
        assert ref.tobytes()==lp.tobytes(), (key,ref,lp)
        row[-1] = np.nan  # value never inspected
        again = menu.build(row, mask, raw, key)
        assert all(np.array_equal(a,b) for a,b in zip(again,(choices,lp)))
        return choices

    for g in pilot['games'][:2]:
        fixture = dict(fixed=[2,4,14], pool=[], lineups=[g['lineup']], no_dup=False, mirror_share=0.)
        with Environment(seed=g['seed'], map_id=g['level'], delay=0, limit=10800, loadouts=fixture) as env:
            for seat in (0,1):
                env.set_layout(seat,4,ablate=112)
                env.set_actflags(seat,0)
            h=Handle(env,p,rollouts=4)
            try:
                h.configure(k=1,n=1,depth=6)
                state=(g['seed'] << 32) | 103
                h.reset(state)
                for i in range(64):
                    actions=np.empty((2,3), np.float32)
                    for seat in (0,1):
                        raw=h.act(seat)
                        row=np.empty(166,np.float32)
                        ref_state=audit.snapshot(h.ptr, seat, row, 0)
                        sample,state=menu.raw(row,env.mask[seat],state)
                        assert state==ref_state and sample.tolist()==raw.tolist()
                        compare(h,seat,row,raw,decision_key(g['seed'],i,seat))
                        actions[seat]=raw
                        real+=1
                    env.step(actions)
                    assert not env.ended
                # Synthetic masks/rows are confined to this disposable fixture.
                h.act(0)
                for i in range(128):
                    seat=i%2
                    key=decision_key(g['seed'],i+1000,seat)
                    mask=env.mask[seat]
                    mask[:]=1
                    row=rng.standard_normal(166).astype(np.float32)
                    case=i//2%8
                    if case==0: row[:]=0  # equal logits
                    if case==1: mask[256:]=0; mask[256+7]=mask[272]=1  # latch
                    if case==2: mask[256:272]=0; mask[256+8]=mask[256+5]=1  # only no-jump 3 or jump 2
                    if case==3: mask[256:272]=0; mask[256:258]=1  # no ability
                    if case==4: mask[272:]=0; mask[272+4]=1; mask[256]=0  # forced longest hold
                    if case==5: mask[:256]=0; mask[88]=1  # one aim
                    if case==6: mask[:]=0; mask[:32]=1; mask[256]=mask[272]=1; row[:9]=0; row[0]=1e10
                    if case==7: mask[256:272:2]=0; mask[1:256:2]=0; mask[273:277:2]=0
                    old=audit.snapshot(h.ptr,seat,row,1)
                    raw,state=menu.raw(row,mask,old)
                    assert raw.tolist()==h.act(seat).tolist()
                    assert state==audit.snapshot(h.ptr,seat,row,0)
                    choices=compare(h,seat,row,raw,key)
                    assert all(mask[a] and mask[b+256] and mask[t+272] for a,b,t in choices)
                    if case==6: assert choices.tolist()==[[a,0,0] for a in range(4)]  # tied float Gumbels
                    synthetic+=1
                assert h.counters()['rollouts']==0
            finally:
                h.close()
    row,mask=np.zeros(165,np.float32),np.ones(277,np.uint8)
    for bad in ([256,0,0],[0,0,-1],[0,15,5],[0,1,0]):
        mask[257]=0
        try: menu.build(row,mask,bad,0)
        except ValueError: pass
        else: raise AssertionError('illegal raw accepted')
    for bad in (np.zeros_like(mask), np.full_like(mask,2)):
        try: menu.raw(row,bad,0)
        except ValueError: pass
        else: raise AssertionError('invalid mask accepted')
    # Four direct entries would fill the menu, but R01 requires >=16 legal joint tuples.
    mask[:]=0
    mask[[0,256,258,260,264,272]]=1
    try: menu.build(row,mask,[0,0,0],0)
    except ValueError: pass
    else: raise AssertionError('accepted <16 joint actions')
    mask[:]=1
    mask[272]=0
    try: menu.build(row,mask,[0,2,1],0)
    except ValueError: pass
    else: raise AssertionError('accepted invalid shortest hold for idle intervention')
    print(dict(real=real, synthetic=synthetic, shuffle=4096, logp_max_abs=max(errors),
               menu_us_p50_p95_p99=np.quantile(np.asarray(timings)/1000,[.5,.95,.99]).tolist(),
               python_cpu_seconds=time.process_time()))


if __name__=='__main__':
    if not __debug__ or os.nice(0)<15 or os.getenv('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('run nice 15 CPU only with assertions')
    with TemporaryDirectory(prefix='x01-menu-') as tmp:
        run(tmp)

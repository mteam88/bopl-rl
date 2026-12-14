"""Post-training only. Replay fixed historical packets, never score a changed outcome."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from train.research.actor_drift import probe as f
from train.research.mac_runtime import clock as c
from train.research.rank_transfer.proxy import Proxy
import layout
import native_policy
import numpy as np

PARENT = c.ART/'zero_ab/base0_12201/checkpoints/policy-000000000.bin'
PATHS = dict(parent=PARENT, teacher=c.ART/'ks01/film/train/checkpoints/policy-073728000.bin',
             student=c.ART/'kc01/round10.bin')
LIB = c.ART/'menu00/x01.so'


def main():
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and c.digest(PARENT)==c.digest(c.MODEL)
    games = list(map(json.loads,c.JOURNAL.read_text().splitlines()))
    assert len(games)==14
    nets, heads = [], []
    for file in PATHS.values():
        model,meta = native_policy.load(file,library=LIB)
        assert meta['config']['learner_delay_ticks']==model.actflags==0
        assert model.v4_shape['ablate']==112
        nets.append(Proxy(model))
        heads.append(f.actor_matrix(model,layout))
    errors = dict(actor_row=0.,shim_parent_buttons_hold=0.,aim_openers=0.)
    # Keep recurrent histories separate. The normal actor_drift checks still run.
    old = f.decision
    shots, rows, both = {}, [], []
    def capture(a,nets,states,heads,errors,first):
        class Tap:
            def __init__(self,net):
                self.policy,self.net = net.policy,net
            def step(self,obs,state):
                output = self.net.step(obs,state)
                raw.append(output[0].astype(np.float64))
                return output
        raw = []
        out = old(a,[Tap(net) for net in nets],states,heads,errors,first)
        tick = (a.decisions-1)*4
        distributions = [f.distribution(x,a.mask) for x in raw]
        if kit in ((16,28,14),(4,37,26)):
            rows.append((kit,tick,[sum(f.compare(distributions[1],q)[2:4])
                                  for q in (distributions[0],distributions[2])]))
        slots = a.observation[layout.V4_SLOT_OFFSET:layout.V4_SLOT_OFFSET+54].reshape(3,18)
        if kit==(16,28,14) and (slots[:,17]==kit).all() and slots[1:,7].all():
            # Input support, without assuming which ability a chord activates.
            legal = np.flatnonzero(a.mask[256:272])
            both.append([q[0][legal&12==8].sum() for q in distributions])
        if idx in (1,4) and tick==anchor:
            assert (slots[:,17]==kit).all()
            shots[idx] = dict(tick=tick,edit=edit,kit=kit,buttons=int(a.decision[1]),
                              ready=slots[:,6:8].astype(int).tolist(),policies={})
            for name,dist in zip(PATHS,distributions):
                mass = np.zeros(16)
                mass[a.mask[256:272].astype(bool)] = dist[0]
                buttons = np.arange(16)
                shots[idx]['policies'][name] = dict(slot2=float(mass[buttons&4!=0].sum()),
                    slot3_without_2=float(mass[buttons&12==8].sum()),original=float(mass[a.decision[1]]),
                    edited_chord=float(mass[11]) if idx==1 else None)
        return out
    for g in games:
        assert not any((p/'PAUSE').exists() for p in (ROOT,c.ART,c.ART/'kc01',c.JOURNAL.parent))
        idx = g['round']
        kit = tuple(g['players'][1]['abilities'])
        if idx in (1,4):
            _,x = c.decode(c.JOURNAL.parent/Path(g['replay']).name)
            _,y = c.decode(c.JOURNAL.parent/f'film/branch{idx}.rep')
            n = min(len(x),len(y))
            diff = x['buttons'][:n]^y['buttons'][:n]
            edit = int(np.flatnonzero(diff.any(1))[0])-g['warmup_ticks']
            assert np.array_equal(diff[edit+240],[0,4] if idx==1 else [8,0])
            anchor = edit//4*4
        with patch.object(f,'decision',capture):
            f.replay(c,g,PARENT,nets,heads,errors)
    assert all(net.calls==4144 for net in nets)
    result = {}
    for kit in sorted({k for k,_,_ in rows}):
        for early in (True,False):
            x = [kl for k,t,kl in rows if k==kit and (t<576)==early]
            result[f'{kit} {"opening" if early else "later"}'] = dict(
                n=len(x),parent_student_kl=np.mean(x,axis=0).tolist())
    deps = [*PATHS.values(),c.JOURNAL,c.SIMS['q32'],LIB,c.AGENT,Path(f.__file__),Path(__file__),
            *(c.JOURNAL.parent/f'film/branch{idx}.rep' for idx in (1,4))]
    support = {name:dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                         below_1pct=int((x<.01).sum()),max=float(x.max()))
               for name,x in zip(PATHS,np.array(both).T,strict=True)}
    return dict(platform_without_beam_when_both_ready=support,sha={str(x.relative_to(ROOT)):c.digest(x) for x in deps},shots=shots,
                forced_kl=result,errors=errors)


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))

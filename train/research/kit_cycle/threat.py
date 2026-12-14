"""KB02. A single four-tick button release at the first film-like threat."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import branch as b
from branch import A, h, r, gpu, need, torch, digest

OUT = A/'kb02'
BASE = 618000000
MODELS = [A/'kc03/round12.bin', b.p.BASE]
N = 4
HERE = Path(__file__).resolve().parent


def settings(i):
    return dict(h.settings('random',BASE+1000*i),pairs=124,n_slots=248,swap_kits=False,
                a_kits=[r.FILM[0]],b_kits=[r.COUNTER[0]])


def spec():
    need(h.sha(MODELS[0])=='192837f59a47a76ceca54a09d534e56d943fec42669dfd5729c34d0594b0f62c','student')
    return dict(models=[h.identify(v) for v in MODELS], upstream=r.inputs(),
                sources={f.name:h.sha(f) for f in (Path(__file__),HERE/'THREAT.md',Path(b.__file__))},
                tasks=[settings(i) for i in range(N)],env=r.environment(OUT))


def trigger(obs,mask,act):
    j = gpu.layout.V4_SLOT_OFFSET
    sl = obs[:,j+18:j+36]
    j = gpu.layout.V4_ENTITY_OFFSET
    e = obs[:,j:j+48*48].reshape(-1,48,48)
    near = ((e[:,:,2]==1)&(e[:,:,8]==1)&(e[:,:,18]==1)&(e[:,:,21]==10/32)&
            (e[:,:,26]==0)&(e[:,:,47]==0)&(e[:,:,33]<=7/64)).any(1)
    return (near & (sl[:,1]==1)&(sl[:,17]==28)&(sl[:,8]==1)&
            ((act[:,1].long()&4)!=0)&(act[:,2]==0)&(mask[:,256]!=0))


class Release(b.Trace):
    def act(self,obs,mask,state,**kwargs):
        act,carry = self.actor.act(obs,mask,state,**kwargs)
        root = torch.zeros_like(self.used)
        if self.edit is not None:
            root = ~self.used & trigger(obs,mask,act)
            self.used |= root
        self.trace.append(torch.cat([act,root[:,None]],1).short())
        if self.edit:
            act[:,1] = act[:,1].masked_fill(root,0)
        return act,carry


original_verify = b.verify


def verify(plan):
    report = original_verify(plan)
    summary = report['summary']
    need(set(summary)=={'all','counter','random'},'strata')
    # Both halves now play the same kit. Retain only the all-start comparison.
    group = summary['all']
    group['release'] = group.pop('platform')
    report['summary'] = group
    return report


def main():
    plan = spec()
    pin = digest(plan)
    with patch.multiple(b,OUT=OUT,MODELS=MODELS,BASE=BASE,Trace=Release,spec=spec,verify=verify):
        if sys.argv[1:]==['check']:
            print(pin)
        elif sys.argv[1:]==['launch',pin]:
            b.launch(plan)
        else:
            need(sys.argv[1:]==['verify',pin,h.sha(OUT/'complete.json')],'seal')
            report = verify(plan)
            need(report==h.read(OUT/'complete.json'),'report')
            print(json.dumps(report['summary']))


if __name__=='__main__':
    main()

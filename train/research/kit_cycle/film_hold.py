"""Measure support for releasing Beam at the recorded fork, prior to observing the hit."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'consolidate'))
import film as f
from film import c,np,layout,native_policy,Proxy

A = c.ART
PATHS = dict(base=f.PARENT,ordinary=A/'ks02/ordinary/train/checkpoints/policy-058982400.bin',
             prior=A/'kc03/round12.bin',g=A/'br01/broad_27579/train/checkpoints/policy-491520000.bin',
             broad=A/'kc05/broad.bin',blend=A/'kc05/blend.bin',new=A/'kc05/round18.bin')


def hold():
    assert not os.getenv('CUDA_VISIBLE_DEVICES') and not any((d/'PAUSE').exists() for d in (A,A/'kc05',c.ROOT,HERE))
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    g, = (x for x in map(json.loads,c.JOURNAL.read_text().splitlines()) if x['round']==1)
    nets = []
    for path in PATHS.values():
        policy,meta = native_policy.load(path,library=f.LIB)
        assert not policy.actflags and policy.v4_shape['ablate']==112
        assert c.digest(path)==meta['weights_sha256']
        nets.append(Proxy(policy))
    results = {}
    def collect(a,nets,states,heads,errors,first):
        obs = a.observation.copy()
        obs[4764:4812] = 0
        tick = (a.decisions-1)*4
        raw = {}
        for i,(key,net) in enumerate(zip(PATHS,nets,strict=True)):
            z,states[i],_,_ = net.step(obs,states[i])
            if not i:
                assert np.max(abs(z[144:165]-a.logits[256:277]))<1e-3
            if tick in (2172,2216,2220,2224,2232):
                assert a.mask[256:272].all()
                probs = f.f.distribution(z.astype(float),a.mask)[0]
                raw[key] = dict(release=float(probs[0]),beam_off=float(probs[np.arange(16)&4==0].sum()))
        if raw:
            k = layout.V4_ENTITY_OFFSET
            entities = obs[k:k+2304].reshape(48,48)
            box, = [e for e in entities if e[2] and e[8] and e[18] and e[21]==10/32 and not e[26] and not e[47]]
            j = layout.V4_SLOT_OFFSET
            results[tick] = dict(buttons=a.decision[1],beam_active=bool(obs[j+18+8]),
                                 distance=float(box[33]*64),choices=raw)
        return 0,0
    with patch.object(f.f,'decision',collect):
        f.f.replay(c,g,f.PARENT,nets,[],{})
    assert len(results)==5 and all(net.calls==g['decisions'] for net in nets)
    return dict(replay=g['replay_sha256'],weights={k:c.digest(v) for k,v in PATHS.items()},ticks=results)


if __name__=='__main__':
    print(json.dumps(hold(),indent=2))

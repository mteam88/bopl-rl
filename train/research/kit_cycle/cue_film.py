"""Apply the KB03 input probes to the original recorded fork with the same history."""
import json
import os
from unittest.mock import patch

import numpy as np

import cues as q


def main():
    q.need(__debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and
           not any(k.startswith('BOPL') for k in os.environ),'cpu')
    q.ready()
    nets,ids = q.actors()
    import film_hold as film
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    game, = (x for x in map(json.loads,film.c.JOURNAL.read_text().splitlines()) if x['round']==1)
    ref = q.h.read(q.HERE/'film_hold.json')
    q.need(ref['replay']==game['replay_sha256'],'film')
    prefix = []
    def capture(agent,*args):
        if (agent.decisions-1)*4<=2220:
            x = agent.observation.copy()
            x[q.L.V4_PRIVILEGED_OFFSET:q.L.V4_OBS_GEO_OFFSET] = 0
            prefix.append(x)
            if agent.decisions==556:
                q.need(agent.mask[256:272].all() and x[q.L.V4_SLOT_OFFSET+18+8]==1 and
                       agent.decision[1]==15,'fork')
        return 0,0
    with patch.object(film.f.f,'decision',capture):
        film.f.f.replay(film.c,game,film.f.PARENT,[],[],{})
    q.need(len(prefix)==556,'history')
    policies = {k:q.analyze(v,prefix,np.ones(16,dtype=bool),None) for k,v in nets.items()}
    for name,key in [('kc03','prior'),('founder','g')]:
        old = ref['ticks']['2220']['choices'][key]['beam_off']
        np.testing.assert_allclose(policies[name]['root'],old,rtol=1e-10,atol=0)
    return dict(replay=game['replay_sha256'],tick=2220,models=ids,
                previous=int(prefix[-1][q.PREV[3:7]] @ np.array([1,2,4,8])),policies=policies)


if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))

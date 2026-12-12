"""SC01. Private same-action forks on the two SF01 tapes, no policy updates."""
from collections import Counter
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from train.research.slot_fit import replay
from train.research.delta_fork import fork_step

BITS = (2, 4, 8)


def choices(code, ready, mask):
    jump, pressed = code & 1, code & 14
    assert pressed and mask[code] and mask[jump]
    singles = {bit: bit | jump for bit in BITS if mask[bit | jump]}
    maximal = sum(singles) | jump
    covered = pressed & sum(b for b, ok in zip(BITS, ready) if ok)
    x = covered or pressed
    priority = (x & -x) | jump
    assert mask[maximal] and priority in singles.values()
    return singles, maximal, priority


def metrics(code, ready, mask, activate):
    singles, maximal, priority = choices(code, ready, mask)
    actual = activate(code)
    none = activate(code & 1)
    full = activate(maximal)
    first = activate(priority)
    candidates = {b: activate(c) for b, c in singles.items()}
    chord = (code & 14).bit_count() > 1
    single = sum(actual) == 1
    match = actual in candidates.values()
    out = dict(requests=1, active=any(actual), single=single, multiple=sum(actual)>1,
               no_request_active=any(none), maximal_active=any(full),
               maximal_changed=full!=actual, priority_changed=first!=actual,
               any_single_creates=not any(actual) and any(map(any,candidates.values())),
               priority_creates=not any(actual) and any(first), maximal_creates=not any(actual) and any(full))
    if chord:
        out.update(chords=1, active_chords=any(actual), multi_chords=sum(actual)>1,
                   no_match_active=any(actual) and not match,
                   no_match_single=single and not match,
                   no_match_inactive=not any(actual) and not match,
                   priority_miss_active=any(actual) and first!=actual,
                   priority_loses_all=any(actual) and not any(first),
                   priority_miss_single=single and first!=actual)
    options = [b for b, v in candidates.items() if sum(v)==1 and v[BITS.index(b)]==1]
    if single and not any(none) and len(options)>=2:
        out['choice']=1
        slot = BITS[actual.index(1)]
        if slot in options:
            out.update(comparable=1, skipped_lower=slot>min(options),
                       skipped_lower_unpressed=slot>min(options) and not (code & min(options)),
                       maximal_same=full==actual, maximal_lowest=full==candidates[min(options)])
    return {k:int(v) for k,v in out.items()}


def equal(a,b,where):
    assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes()==b.tobytes(), where


def collect(sample,seed,dest,expected):
    import layout
    totals = Counter()
    groups = {k:Counter() for k in ('all','early','later','seat1','seat2')}
    reward_cols = [sample.FIELDS.index('reward_'+k) for k in ('outcome','kills','deaths')]

    class Matched(sample.Environment):
        def step(self,actions):
            i = totals['joint_steps']
            tick = self.state.header.episode_ticks
            overflow = self.observation_overflow
            pay = lambda: np.array([r['pay'][0] for r in self.style_tallies()])
            before = pay()
            raw = fork_step(self,actions)
            for seat in range(2):
                code = int(actions[seat,1])
                mask = self.mask[seat,256:272]
                if mask.sum()==1:
                    totals['locked']+=1
                elif not code & 14:
                    totals['no_request']+=1
                    totals['no_request_active']+=int(raw.telemetry[seat,:3].any())
                else:
                    j = layout.V4_SLOT_OFFSET
                    own = self.rows[seat,j:j+54].reshape(3,18)
                    ready = (own[:,1]==1)&(own[:,7]==1)
                    cache = {code: raw}
                    def activate(button):
                        if button not in cache:
                            alt = actions.copy()
                            alt[seat,1] = button
                            cache[button] = fork_step(self,alt)
                            totals['alternates']+=1
                        v = cache[button].telemetry[seat,:3]
                        assert (v>=0).all() and np.array_equal(v,v.astype(int))
                        return tuple(map(int,v))
                    result = metrics(code,ready,mask,activate)
                    for name in ('all','early' if tick<600 else 'later',f'seat{seat+1}'):
                        groups[name].update(result)
            super().step(actions)
            bonus = pay()-before
            for name, main in dict(rows=self.rows,mask=self.mask,telemetry=self.telemetry,
                                  bonus=bonus,rewards=self.telemetry[:,reward_cols].sum(1)+bonus).items():
                equal(getattr(raw,name),main,(seed,i,name))
            assert (raw.done,raw.timeout,raw.ticks,raw.overflow)==(self.ended,bool(self.state.header.flags&2),
                self.state.header.episode_ticks-tick,self.observation_overflow-overflow), (seed,i,'clock')
            totals.update(joint_steps=1,terminal=int(raw.done),timeout=int(raw.timeout),
                          short=int(raw.ticks<4),overflow=raw.overflow)
    with patch.object(sample,'Environment',Matched):
        assert replay.trace(sample,seed,dest)==expected
    assert groups['early']+groups['later']==groups['all']==groups['seat1']+groups['seat2']
    assert 2*replay.N==2*totals['joint_steps']==totals['no_request']+totals['locked']+groups['all']['requests']
    return dict(parity=totals,groups=groups)


def main(lib,dest):
    replay.guard()
    assert not any(k.startswith('BOPL') for k in os.environ)
    assert replay.sha(lib)=='794a37904365e5e6677f856d40cf6c6e436874c6d964930abbf94ee593fa2166'
    assert replay.sha(HERE/'PROTOCOL.md')=='44adb7f7981a14ae1fc4564948738ae856cc61457706ed83593d30b58011789b'
    sf = HERE.parent/'slot_fit/report.json'
    assert replay.sha(sf)=='a17c61ab80d7c5e439f4ebcade7a1587823936b56181a304779a3b174b3786c4'
    receipt = json.loads(sf.read_bytes())['receipt']
    files = [HERE/'PROTOCOL.md',HERE/'check.py',sf,*(HERE.parent/'delta_fork'/k for k in ('fork.c','__init__.py','build.sh'))]
    def inputs():
        assert replay.pins()==receipt['inputs'] and all(replay.sha(ROOT/k)==h for k,h in receipt['sources'].items())
        return {'private':replay.sha(lib), **{str(p.relative_to(ROOT)):replay.sha(p) for p in files}}
    src = inputs()
    dest.mkdir()
    os.environ['BOPL_RESEARCH_LIBRARY']=str(lib)
    from train.research.learn_audit import sample
    sample.configure(dest/'logs',replay.A/'libbopl_sim.so')
    out = {k:collect(sample,k,dest,receipt['labels'][str(k)]) for k in replay.TAPS}
    replay.guard()
    assert src==inputs()
    print(json.dumps(dict(sources=src,tapes=out),sort_keys=True,indent=2))


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_CPU,(600,600))
    main(*(Path(x).resolve() for x in sys.argv[1:]))

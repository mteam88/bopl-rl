"""Level 122 diagnostic only. Predict motion from authored data, compare neutral starts."""
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import resource
import measure as m
from intervene import FIELDS, c, platform, TemporaryDirectory, C, f

Q, DT = 2**32, 71_582_788
AXES = 'xy'


def xy(obj):
    return tuple(obj[k] for k in AXES)


def underflow(dx, dy):
    return (dx or dy) != 0 and (dx*dx >> 32) + (dy*dy >> 32) == 0


def catalogue(maps):
    assert [level['level'] for level in maps] == list(range(124))
    orbits, tiny = 0, []
    for level in maps:
        for p in level['platforms']:
            o = p.get('orbit')
            if o and o['path']:
                orbits += 1
                delta = [o['path'][0][k]-p['position'][k] for k in AXES]
                if underflow(*delta):
                    tiny.append(dict(level=level['level'], hierarchy=p['hierarchy'], offset=delta,
                                     first_update=(o['delay']+DT-1)//DT))
    return dict(orbits=orbits, underflow=tiny)


def trace(meta, sim, start):
    with c.ReplayWorld(meta,'/dev/null',game=sim,warmup_ticks=0,limit=11040,check_identity=False) as w:
        assert Path(w.game).resolve() == sim.resolve()
        trajectory = []
        for tick in range(241):
            assert not w.ended and w.state.header.tick == tick
            if tick >= start:
                e, = [p for p in w.state.entities[:w.state.header.entity_count] if p.hierarchy == 136]
                assert (e.id, e.kind, e.layer) == (14, 2, 11) and e.flags & 1
                trajectory.append(tuple(getattr(e,k) for k in FIELDS))
            if tick < 240:
                w.step([(0,0),(0,0)])
        return trajectory


def isolated(p, start, preserve):
    # Float-only 2D point body. No local sim code; no contacts, gravity or drag.
    # Toggle just the zero-length branch on the rounded inputs to normalization.
    o, b = p['orbit'], p['body']
    assert b['air_drag'] == Q and b['gravity_scale'] == 0 and b['mass'] == o['mass']
    path = [tuple(x/Q for x in xy(pt)) for pt in o['path']]
    pos, vel = [x/Q for x in xy(p['position'])], [0.,0.]
    target, saved, out = 0, [], []
    home, spring = pos.copy(), p['animate_velocity']
    dt, inv_mass = DT/Q, Q/b['mass']
    for t in range(start,241):
        out.append(tuple(round(x*Q) for x in pos+vel))
        if t == 240:
            break
        current, prev = path[target], path[target-1]
        delta = [a-x for a,x in zip(current,pos)]
        norm = sqrt(sum(v*v for v in delta))
        if preserve and underflow(*(round(v*Q) for v in delta)):
            saved.append(t)
        elif norm:
            delta = [v/norm for v in delta]
        if sum((a-b0)*(x-a) for a,b0,x in zip(current,prev,pos)) > 0:
            target = (target+1) % len(path)
        for j in range(2):
            acc = (home[j]-pos[j])*(spring['speed']/Q) - vel[j]*(spring['mu']/Q)
            force = (acc*dt/inv_mass)*60 + delta[j]*(o['force']/Q)
            home[j] = pos[j]
            vel[j] += dt*force*inv_mass
            pos[j] += dt*vel[j]
    return out,saved


def crossing(track, start, path):
    # First positive dot of the exported position vs the first waypoint plane.
    current, previous = map(xy, [path[0],path[-1]])
    return next(t for t,r in enumerate(track,start) if
                sum((a-b)*(x-a) for a,b,x in zip(current,previous,r)) > 0)


def action_test(rows, motion):
    # Substitute the independent point-body model, not any fields of the q32 wire.
    flips = restored = 0
    total_gap = max_entity_gap = 0.
    with TemporaryDirectory() as tmp:
        path,digest = f.zero(c.MODEL, Path(tmp))
        with c.Agent(path, players=2, player=1) as a:
            assert a.is_policy and a.id == 'policy:'+digest
            a.lib.bopl_agent_set_map.argtypes = [C.c_void_p,C.c_uint32]
            a.lib.bopl_agent_set_map.restype = None
            for row in rows:
                m.guard()
                meta,x = c.decode(m.ARCH/Path(row['replay']).name)
                m.validate(row,meta,x)
                q,t = [m.wire(meta,c.SIMS[k])[0] for k in ('q32','training')]
                patched = bytearray(t)
                e = platform(patched)
                for field,value in zip(FIELDS,motion,strict=True):
                    setattr(e,field,value)
                left,right,test,control = [m.first(a,row['seed'],122,w) for w in (q,t,bytes(patched),t)]
                m.duplicate(right,control)
                gap = m.compare(left,test)
                assert not gap['mask_fields'] and left[3][1:] == right[3][1:] == test[3][1:]
                flips += left[3] != right[3]
                restored += left[3] != right[3] and left[3] == test[3]
                total_gap += gap['aim_shared_uniform_gap']
                max_entity_gap = max(max_entity_gap,gap['entities_obs_max'])
                assert not gap['decision']
    return dict(original_flips=flips,restored=restored,matching_q32=len(rows),
                aim_gap_sum_vs_q32=total_gap, max_entity_gap_vs_q32=max_entity_gap)


def main():
    resource.setrlimit(resource.RLIMIT_CPU,(105,105))
    path = m.ROOT/'native/data/rollout.json'
    data = path.read_bytes()
    maps = json.loads(data)['maps']
    p, = [p for p in maps[122]['platforms'] if p['hierarchy']==136]
    o = p['orbit']
    start = (o['delay']+DT-1)//DT
    assert start == 181 and xy(o['path'][0]) == (p['position']['x']-16384,p['position']['y'])
    rows = [r for r in m.prefix() if r['map']==122]
    assert len(rows) == len({r['replay_sha256'] for r in rows}) == 5
    tracks = {}
    for r in rows:
        m.guard()
        meta, x = c.decode(m.ARCH/Path(r['replay']).name)
        m.validate(r,meta,x)
        for name, sim in c.SIMS.items():
            tr = trace(meta,sim,start)
            assert tr == tracks.setdefault(name,tr) and tr[0] == (*xy(p['position']),0,0)
    assert set(tracks)=={'q32','training'}
    def mul(a,b):
        return a*b >> 32
    qvx = mul(mul(DT,mul(-16384,o['force'])), Q*Q//p['body']['mass'])
    assert tracks['q32'][1][2] == qvx
    def describe(tr):
        return dict(first_velocity=tr[1][2:], crossing=crossing(tr,start,o['path']),
                    motion240=tr[-1], trajectory_sha256=sha256(json.dumps(tr).encode()).hexdigest())
    actual = {k:describe(tr) for k,tr in tracks.items()}
    models = {}
    for key, preserve in [('float',False),('float_with_tiny_branch',True)]:
        tr,saved = isolated(p,start,preserve)
        def errors(ref):
            return [max(abs(x[j]-y[j]) for x,y in zip(tr,ref,strict=True)) for j in range(4)]
        models[key] = dict(**describe(tr), preserved_at=saved, max_raw_error={k:errors(v) for k,v in tracks.items()})
    assert actual['training']['first_velocity'] == models['float']['first_velocity']
    assert models['float']['max_raw_error']['training'] == [0]*4
    branch = models['float_with_tiny_branch']
    assert max(branch['max_raw_error']['q32']) < 40 and branch['crossing'] == actual['q32']['crossing']
    actions = action_test(rows, branch['motion240'])
    assert m.FROZEN==m.pins() and path.read_bytes()==data
    m.guard()
    print(json.dumps(dict(catalogue=catalogue(maps), actions=actions, actual=actual, model=models, start=start,
              hierarchy=p['hierarchy'], starts=len(rows), fields=FIELDS, q32_predicted_vx=qvx,
              rollout_sha256=sha256(data).hexdigest(), script=c.digest(Path(__file__)),
              sims={k:c.digest(v) for k,v in c.SIMS.items()}, prefix=m.PREFIX), indent=2,sort_keys=True))


if __name__=='__main__':
    main()

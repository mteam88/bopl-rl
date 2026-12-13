"""First-decision diagnostic. No step after warmup, no previous or new outcomes."""
from collections import Counter
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT/'native/artifacts/rl'
ARCH = ART/'human_reps/mac_human'
PINFILE = HERE.parent/'form_screen/pins.json'
PREFIX = 'cca6dc1bae67ed62389bbb156fc18b904ffb967c383610946398a8d25d18ae2b'
HEADS = {'aim': slice(0,256), 'buttons': slice(256,272), 'hold': slice(272,277)}


def guard():
    assert os.sched_getaffinity(0) == {7} and os.nice(0) == 19 and len(os.listdir('/proc/self/task')) == 1
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and time.process_time() < 100
    assert all(os.environ[key+'_NUM_THREADS'] == '1' for key in ('OPENBLAS','OMP','MKL','RAYON','NUMEXPR'))
    for folder in (ROOT, HERE, HERE.parent, ROOT/'train', ART, ARCH, ARCH.parent,
                   *(ART/k for k in ('horizon01','teacher_screen01','defense01','response01','single01',
                                     'mirror01','mirror01/panel','mature_duel01','tactical01','archive_q32'))):
        assert not (folder/'PAUSE').exists(), f'paused: {folder}'


def pins():
    data = PINFILE.read_bytes()
    assert sha256(data).hexdigest() == 'cf87a39225c0b04eac1f94fdd2fbfa329ce42a8b77474ead47c913520e9362fc'
    files = {k:v for k,v in json.loads(data).items() if 'v5_h512_s2/' not in k and not k.endswith('.md')}
    files.update({'native/artifacts/rl/libbopl_sim.so':'26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a',
                  'eval/telemetry.py':'0ff8fccef18a25bbd67ca2226f9574423c3f86ee1dcb5c4d787cf2a58e30321d',
                  'eval/evaluation_protocol.py':'d6421115136b9d206315fa89d154601a16746283c5e1cbd1027780d54e0ed4b7'})
    for name, digest in files.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    files[str(Path(__file__).resolve().relative_to(ROOT))] = sha256(Path(__file__).read_bytes()).hexdigest()
    return files


if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError('Use python -B, without -O')
guard()
assert not any(k.startswith('BOPL') for k in os.environ)
FROZEN = pins()
sys.path.insert(0, str(HERE.parent/'form_screen'))
import screen as f
from screen import c, layout, np
from probe import draws, sample
os.environ['BOPL_RL_FORM_BODY'] = '0'
assert [layout.V4_PRIVILEGED_OFFSET,layout.V4_OBS_GEO_OFFSET,layout.V4_OBS_TOTAL] == [4764,4812,4836]
assert all(str(p.relative_to(ROOT)) in FROZEN for p in (c.MODEL,c.SIDECAR,c.RESEARCH,c.AGENT,*c.SIMS.values()))


def prefix():
    with (ARCH/'games.jsonl').open('rb') as src:
        lines = [next(src) for _ in range(559)]
    assert sha256(b''.join(lines)).hexdigest() == PREFIX
    return [r for r in map(json.loads, lines) if len(r['players']) == 2]


def validate(r, m, x):
    assert not r['failed'] and r['agent_index'] == 1 and r['warmup_ticks'] == 240 and r['ticks'] > 0
    assert 0 < r['seed'] < 2**32 and m['mode'] == 0 and m['stocks'] in (0,2)
    for k, key in [('sha256','replay_sha256'),('catalog','catalog_hash'),('source','source_hash'),
                   ('level','map'),('mode','game_mode'),('stocks','stocks'),('ticks','level_ticks')]:
        assert m[k] == r[key]
    assert m['ticks'] == r['ticks'] + 240 == len(x) and x.shape == (len(x),2)
    assert not any(x[:240][k].any() for k in ('angle','buttons','delay'))
    assert len(m['players']) == len(r['players']) == 2 and m['players'][0]['team'] != m['players'][1]['team']
    for i,(p,q) in enumerate(zip(m['players'],r['players'])):
        assert q['agent'] is (i==1) and not q['keyboard'] and len(q['abilities']) == 3
        assert all(p[k] == q[k] for k in ('id','abilities','keyboard','team'))


def wire(m, sim):
    assert os.environ['BOPL_RL_FORM_BODY'] == os.environ['BOPL_RL_ABILITY_SPAWNS'] == '0'
    with c.ReplayWorld(m,'/dev/null',game=sim,warmup_ticks=240,limit=f.LIMIT,check_identity=False) as w:
        s = w.state
        h = s.header
        assert Path(w.game).resolve() == sim.resolve() and (h.tick,h.warmup_ticks,h.episode_ticks) == (240,240,0)
        assert h.player_count == h.slime_count == 2 and not h.flags & 11
        assert not any(e.flags & (3 << 24) for e in s.entities[:h.entity_count])
        assert {r.owner:list(r.abilities) for r in s.slimes[:2]} == {p['id']:p['abilities'] for p in m['players']}
        result = c.state_bytes(s)
        xy = [v for p in s.players[:2] for v in (p.x,p.y)]
    # Independently step all 240 verified neutral inputs. Compare after normalising
    # only the two clock fields on a disposable copy. Feed only the native reset wire.
    with c.ReplayWorld(m,'/dev/null',game=sim,warmup_ticks=0,limit=f.LIMIT+240,check_identity=False) as w:
        for i in range(240):
            assert not w.ended and w.state.header.episode_ticks == i
            w.step([(0,0),(0,0)])
        raw = bytearray(c.state_bytes(w.state))
        check = type(w.state.header).from_buffer(raw)
        assert (check.tick,check.warmup_ticks,check.episode_ticks) == (240,0,240)
        check.warmup_ticks, check.episode_ticks = 240,0
        assert raw == result, 'manual warmup mismatch'
    return result, xy


def first(a, seed, level, data):
    a.lib.bopl_agent_set_map(a.handle,level)
    a.reset(seed)
    assert a.decisions == 0 and a.observation_delay == 0 and a.lib.bopl_agent_repeat(a.handle) == 4
    status, packet = a.tick(data)
    assert status == 0 and a.decisions == 1 and a.decision[:2] == packet
    assert a.observation.shape == (4836,) and a.observation[2] == 0
    assert np.isfinite(a.observation).all() and np.isfinite(a.logits[:277]).all()
    assert a.mask.shape == (277,) and np.isin(a.mask,[0,1]).all()
    assert all(a.mask[sl][i] for sl,i in zip(HEADS.values(),a.decision))
    # Independent reconstruction of the buttons -> conditional aim -> hold draws.
    assert sample(a,draws(seed*7+1),packet) is None
    return a.observation.copy(),a.mask.copy(),a.logits[:277].copy(),a.decision


def duplicate(a, b):
    assert a[3] == b[3] and all(v.tobytes() == w.tobytes() for v,w in zip(a[:3],b[:3]))


def probabilities(x, mask):
    valid = mask.astype(bool)
    assert valid.any()
    v = np.zeros(len(x), dtype=np.float64)
    v[valid] = np.exp((x[valid]-x[valid].max()).astype(np.float64))
    return v / v.sum()


def shared_draw_gap(p, q):
    # Continuous common-uniform coupling of the categorical inverse CDFs, not TV.
    # Sum each p interval's portion outside its same-label q interval.
    a, b = np.cumsum(p), np.cumsum(q)
    a /= a[-1]
    b /= b[-1]
    l, r = np.r_[0.,a[:-1]], np.r_[0.,b[:-1]]
    overlap = np.maximum(0., np.minimum(a,b) - np.maximum(l,r))
    return float(np.maximum(0., (a-l) - overlap).sum())


def compare(a,b):
    obs, mask, logits, decision = a
    other, altmask, altlogits, altdecision = b
    diff = np.abs(obs.astype(float)-other)
    actor = np.r_[diff[:4764],diff[4812:]]
    result = dict(actor_max=float(actor.max()),actor_fields=int(np.count_nonzero(actor)),
                  critic_fields=int(np.count_nonzero(diff[4764:4812])),mask_fields=int(np.count_nonzero(mask != altmask)),
                  packet=decision[:2] != altdecision[:2], decision=decision != altdecision)
    offsets = [0, layout.V4_TERRAIN_OFFSET, layout.V4_RAY_OFFSET, layout.V4_PLAYER_OFFSET,
               layout.V4_SLOT_OFFSET, layout.V4_ENTITY_OFFSET, layout.V4_SLIME_OFFSET,
               layout.V4_PRIVILEGED_OFFSET, layout.V4_OBS_GEO_OFFSET, layout.V4_OBS_TOTAL]
    names = ['body_and_context','terrain','rays','players','slots','entities','slimes','privileged','geometry']
    for name,lo,hi in zip(names, offsets, offsets[1:]):
        result[name+'_obs_max'] = float(diff[lo:hi].max())
        result[name+'_over_1e-3'] = result[name+'_obs_max'] > .001
    if result['entities_over_1e-3']:
        # A lower bound on the best possible maximum error after row permutation:
        # each q32 entity may choose its nearest f64 row, even reusing that row.
        x,y = (row[layout.V4_ENTITY_OFFSET:layout.V4_SLIME_OFFSET].reshape(
            layout.V4_ENTITIES, layout.V4_ENTITY_FEATURES) for row in (obs,other))
        distances = np.abs(x[:,None,:].astype(float)-y[None,:,:]).max(axis=2)
        result['entity_permutation_floor'] = float(distances.min(axis=1).max())
    if decision[0] != altdecision[0]:
        result['aim_neutral_flip'] = not (decision[0] and altdecision[0])
        if not result['aim_neutral_flip']:
            distance = abs(decision[0]-altdecision[0])
            result['aim_flip_degrees'] = min(distance,255-distance) * 360. / 255
    for i,(name,sl) in enumerate(HEADS.items()):
        result[name+'_draw'] = decision[i] != altdecision[i]
        if i == 0 and decision[1] != altdecision[1]:
            continue  # autoregressive aim is not comparable across two different sampled button combos
        result[name+'_max'] = float(np.abs(logits[sl].astype(float)-altlogits[sl]).max())
        p,q = probabilities(logits[sl],mask[sl]), probabilities(altlogits[sl],altmask[sl])
        result[name+'_tv'] = float(np.abs(p-q).sum()/2)
        result[name+'_shared_uniform_gap'] = shared_draw_gap(p,q)
    return result


def summarize(pairs):
    totals = {}
    for k in sorted(set().union(*pairs)):
        values = [r[k] for r in pairs if k in r]
        totals[k] = dict(n=len(values),changed=sum(bool(v) for v in values))
        if type(values[0]) is not bool:
            totals[k].update(max=max(values), median=float(np.median(values)))
        if k == 'entity_permutation_floor':
            totals[k]['min'] = min(values)
        if k.endswith('_shared_uniform_gap'):
            totals[k]['mean'] = float(np.mean(values))
    return totals


def main():
    resource.setrlimit(resource.RLIMIT_CPU,(105,105))
    rows = prefix()
    assert len(rows) == len(set(r['replay_sha256'] for r in rows)) == 393
    assert json.loads(c.SIDECAR.read_text())['aim_ar'] == 1
    pairs = []
    worlds = set()
    with TemporaryDirectory() as tmp:
        path,digest = f.zero(c.MODEL,Path(tmp))
        d0 = c.digest(Path(str(path)+'.json'))
        with c.Agent(path, players=2, player=1) as a:
            assert a.is_policy and a.id == 'policy:'+digest and a.warmup_ticks == 240 and a.max_episode_ticks == 10800
            a.lib.bopl_agent_set_map.argtypes = [C.c_void_p,C.c_uint32]
            a.lib.bopl_agent_set_map.restype = None
            for r in rows:
                guard()
                m,x = c.decode(ARCH/Path(r['replay']).name)
                validate(r,m,x)
                q, pos = wire(m,c.SIMS['q32'])
                t, alt = wire(m,c.SIMS['training'])
                left,right,control = [first(a,r['seed'],m['level'],data) for data in (q,t,q)]
                duplicate(left, control)
                worlds.add((m['level'],m['seed']))
                pairs.append(dict(compare(left,right),wire=q!=t,xy_max_raw=max(abs(y-z) for y,z in zip(pos,alt))))
    guard()
    assert FROZEN == pins() and prefix() == rows
    flips = [r for r,p in zip(rows,pairs) if p['decision']]
    decisions_changed = dict(maps=len(set(r['map'] for r in flips)), sampler_seeds=len(set(r['seed'] for r in flips)),
                             stocks=Counter(r['stocks'] for r in flips))
    large = [(r,p) for r,p in zip(rows,pairs) if p['entities_over_1e-3']]
    levels = sorted({r['map'] for r,_ in large})
    large_entities = dict(n=len(large), levels=levels, duels_on_these_levels=sum(r['map'] in levels for r in rows),
                          decisions_changed=sum(p['decision'] for _,p in large),
                          aim_shared_uniform_gap_sum=sum(p['aim_shared_uniform_gap'] for _,p in large
                                                         if 'aim_shared_uniform_gap' in p))
    print(json.dumps(dict(prefix_sha256=PREFIX, inputs=FROZEN, d0_sidecar_sha256=d0, duels=len(rows),
                          maps=len(set(r['map'] for r in rows)), sampler_seeds=len(set(r['seed'] for r in rows)),
                          stocks=Counter(r['stocks'] for r in rows), map_world_seed_pairs=len(worlds),
                          decisions_changed=decisions_changed, exact_q32_controls=len(pairs),
                          large_entities=large_entities, metrics=summarize(pairs)),
                     indent=2,sort_keys=True,allow_nan=False))


if __name__ == '__main__':
    main()

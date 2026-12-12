"""Reset-only audit. Reads schedule definitions and simulation libraries, never results/actors."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / 'native/artifacts/rl'
sys.path[:0] = [str(HERE.parent / d) for d in ('horizon','rank_next','transfer_panel')]
os.environ.update(CUDA_VISIBLE_DEVICES='', BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1',
                  BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_QUIET_OVERFLOW='1',
                  BOPL_RESEARCH_LIBRARY=str(A/'libbopl_research.so'))
import panel as h
import schedule as r
import fixture as t
import numpy as np
import environment as ne
import evaluation_protocol as ep
import layout as L

mix = ep.loadout_kits(h.KITS)
authored = {tuple(sorted(k)) for k in mix}
external = {tuple(sorted(k)) for k in t.KITS}
pool = ep.loadout_pool('all')
assert pool == h.gpu.POOL_ANY3 and len(authored)==len(mix)==21
raw = json.loads((ROOT/'native/data/rollout.json').read_text())
assert [x['level'] for x in raw['maps']]==list(range(124))
assert [x['id'] for x in raw['abilities']]==list(range(39))


def xs(x):
    x ^= (x << 13) & 0xffffffff
    x ^= x >> 17
    return x ^ ((x << 5) & 0xffffffff)


def resolve(world, level, keys):
    # Rust Random::new warms up once, fix_range(0,1) consumes two states per ground.
    x = xs(world or 1)
    for _ in range(2*len(raw['maps'][level]['platforms'])):
        x = xs(x)
    out = list(keys)
    for base in (0,3):
        for j in range(base,base+3):
            if out[j] != 1:
                continue
            out[j] = 2 + ((x*37)>>32)
            x = xs(x)
        if list(keys[base:base+3]) == [1,1,1] and not any(raw['abilities'][a]['offensive'] for a in out[base:base+3]):
            out[base+2] = 2 + ((x*37)>>32)
            x = xs(x)
    return out


def check_native(env, seed, level, keys):
    env.configure_loadouts(dict(fixed=[2,4,14], pool=[], lineups=[keys], no_dup=False, mirror_share=0.))
    env.reset(seed,level)
    assert sum(env.loadouts,[])==keys
    st=env.state
    assert st.header.episode_ticks==0 and st.header.slime_count==2
    by_owner = {st.slimes[i].owner:list(st.slimes[i].abilities) for i in range(2)}
    actual = by_owner[1]+by_owner[2]
    assert actual == resolve(xs(seed),level,keys), (seed,level,keys,actual,resolve(xs(seed),level,keys))
    for p in range(2):
        slots=env.obs_row(p)[L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(-1,L.V4_SLOT_FEATURES)
        for mine in (0,1):
            use=slots[(slots[:,0]==1)&(slots[:,1]==mine)]
            ids=use[use[:,3].argsort(),L.V4_SLOT_ABILITY_ID].tolist()
            assert ids==by_owner[1+(p if mine else 1-p)], (ids,by_owner)
    return actual


def fixtures(env):
    stats={}
    def add(key, seed, level, kits, follow):
        co=stats.setdefault(key,Counter())
        co['pairs']+=1
        actual = kits
        if 1 in kits:
            co['pairs_with_tile']+=1
            co['tiles']+=kits.count(1)
            co['both_have_tile']+=1 in kits[:3] and 1 in kits[3:]
            actual=check_native(env,seed,level,kits)
            if follow:
                back=check_native(env,seed,level,kits[3:]+kits[:3])
                co['changed_on_swap']+=actual!=back[3:]+back[:3]
        co['same_order']+=actual[:3]==actual[3:]
        co['same_multiset']+=sorted(actual[:3])==sorted(actual[3:])
        co['pairs_with_partial']+=bool({12,15}.intersection(actual))
        co['time_stop']+=actual.count(12)
        co['revival']+=actual.count(15)
        co['duplicate_triples']+=sum(len(set(k))<3 for k in (actual[:3],actual[3:]))
        co['authored_triples']+=sum(tuple(sorted(k)) in authored for k in (actual[:3],actual[3:]))
    hf=json.loads((h.HERE/'frozen.json').read_text())
    assert sha256((A/'libbopl_sim.so').read_bytes()).hexdigest()==hf['inputs']['native/artifacts/rl/libbopl_sim.so']
    assert sha256((A/'libbopl_sim.so').read_bytes()).digest()==sha256((ROOT/'native/target/release/libbopl_sim.so').read_bytes()).digest()
    for s,o,track,b in h.cells():
        rows=h.schedule(h.settings(track,b))
        assert sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()==hf['schedules'][f'{s}_{o}_{track}_{b}']
        for f,rev in zip(rows[::2],rows[1::2],strict=True):
            assert f['kits']==rev['kits']
            add('H01_'+track,f['seed'],f['map'],f['kits'],False)
    for f in r.fixtures():
        add('R01_'+f['track'],f['seed'],f['level'],f['mine']+f['theirs'],True)
    tf=json.loads((t.HERE/'frozen.json').read_text())
    digest=sha256()
    for name,opp,kw in t.blocks(tf['opponents']):
        rows,_=t.schedule(kw)
        digest.update(json.dumps([name,opp,kw,rows],separators=(',',':'),sort_keys=True).encode()+b'\n')
        for f,rev in zip(rows[::2],rows[1::2],strict=True):
            assert f['kits'][3:]+f['kits'][:3]==rev['kits'] and 1 not in f['kits']
            add('T01_'+('specialist_kit' if name.split('/')[1] in t.SPECIAL else 'external'),f['seed'],f['map'],f['kits'],True)
    assert digest.hexdigest()==tf['schedule_sha256']
    for i in range(124):
        check_native(env,83203000+i,i,[1]*6)
    return stats


def train(tmp):
    binary=tmp/'draw'
    subprocess.run(['cc','-O2','-Itrain','-Isim/abi',str(HERE/'draw.c'),'-o',str(binary),'-lm'],check=True,cwd=ROOT)
    n=1024
    def draw(seed,share):
        data=[len(h.TRAIN), *sorted(h.TRAIN), len(pool), *pool, len(mix), *sum(mix,[]), seed,n,share]
        out=subprocess.check_output([str(binary)],input=' '.join(map(str,data)).encode())
        return np.frombuffer(out,dtype=np.uint32).reshape(128,n,10)
    a,b=(draw(s,0.) for s in h.SEEDS)
    assert np.array_equal(a[:,:,[0,1,4,5,6,7,8,9]],b[np.arange(128)^15][:,:,[0,1,4,5,6,7,8,9]])
    rows=a.reshape(-1,10)
    keys=rows[:,4:].copy()
    has_tile=(keys==1).any(axis=1)
    for i in np.where(has_tile)[0]:
        keys[i]=resolve(int(rows[i,0]),int(rows[i,1]),keys[i].tolist())
    kits=keys.reshape(-1,3)
    x,y=keys[:,:3],keys[:,3:]
    authored_pairs=np.array([tuple(sorted(k)) in authored for k in kits.tolist()]).reshape(-1,2)
    return dict(draws_per_stream=n, streams=128, matched_base_resets=len(rows),
                pairs_with_tile=int(has_tile.sum()), pairs_with_partial=int(np.isin(keys,[12,15]).any(axis=1).sum()),
                authored_triples=int(authored_pairs.sum()),
                exactly_one_authored_pair=int((authored_pairs.sum(axis=1)==1).sum()),
                external_triples=sum(tuple(sorted(k)) in external for k in kits.tolist()),
                same_order=int((x==y).all(axis=1).sum()), same_multiset=int((np.sort(x)==np.sort(y)).all(axis=1).sum()),
                fixed_script_share_pins={str(w):int(draw(h.SEEDS[0],w)[:,:,2].sum()) for w in (.25,.90)})


if __name__=='__main__':
    if not __debug__: raise SystemExit('Run with asserts')
    with TemporaryDirectory(dir=HERE) as tmp:
        os.environ['TMPDIR']=tmp
        ne.configure(tmp,A/'libbopl_sim.so')
        with ne.Environment(seed=83202000,delay=0,limit=10800) as env:
            for p in range(2):env.set_layout(p,4,ablate=112)
            result=fixtures(env)
        print(json.dumps(dict(schedule=result,controlled_base_draws=train(Path(tmp)),
                              binding_sha256=sha256((A/'libbopl_research.so').read_bytes()).hexdigest(),
                              numpy=np.__version__,
                              map_spawners=sum(bool(m['ability_spawners']) for m in raw['maps']),
                              sim_sha256=sha256((A/'libbopl_sim.so').read_bytes()).hexdigest(),
                              extra_all_random_resets=124),indent=2))

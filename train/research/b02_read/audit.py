"""B02 independent CPU ledger verification. No runner, numpy, evaluator or scorer imports."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
import json
from math import sqrt
from pathlib import Path
import random
from statistics import NormalDist
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from defense_audit.audit import ROOT, RL, canonical, digest, permutation, record, require, unique

PIN = 'e24f2db015aecd74f7f9d5ed77d6e54944bbbb4e7d298921b95c6dbe7b9b9024'
SCHEDULE = '6640f1180dd5015528921430a10c63c0b04c41ccfa2feff1ab1880607d88f554'
BASE = RL/'v5_h512_142b/v5-142b-ema.bin'
BASE_ID = ['b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e',
           'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f']
SEEDS, CELLS = (12631, 12632), ('iid', 'same')
ARMS = ('legacy', 'direct', 'long', 'directlong')
STEPS = {'mid':491520000, 'final':983040000}
Z = NormalDist().inv_cdf(1-.05/24)


def checkpoint(arm, seed, rung):
    return RL/f'horizon01/{arm}_{seed}/checkpoints/policy-{rung//3*4:09}-ema.bin'


def verify_actors(plan):
    ids = plan['proof']['models']
    expected = {str(BASE): BASE_ID}
    pilots = {}
    for i,(arm, seed, rung) in enumerate(product(ARMS, SEEDS, STEPS.values())):
        path = checkpoint(arm, seed, rung)
        side = Path(str(path)+'.json').read_bytes()
        meta = json.loads(side)
        c = meta['config']
        env = c['native']['env']
        identity = [digest(path.read_bytes()),digest(side)]
        expected[str(path)] = identity
        require(meta['weights_sha256']==identity[0] and c['weights']=='ema' and meta['precision']=='float32'
                and meta['step']==rung//3*4 and meta['learner_steps']==rung and c['seed']==seed
                and c['native']['train']['gamma']==(.9995 if 'long' in arm else .995)
                and env['learner_delay']==c['learner_delay_ticks']==c['observation_delay_ticks']==0
                and env['action_repeat']==4 and meta['v4_shape']['ablate']==112, 'actor metadata')
        for src in (c,env):
            require([bool(src.get(k)) for k in ('single_slot_only','no_idle_hold','renewable_hold')]
                    == ['direct' in arm, False, 'direct' in arm], 'action flags')
        n = plan['parity'][str(path)]['steps_per_seat']
        require(type(n) is int and 2<=n<=64, 'pilot length')
        pilots[str(path)] = dict(gate='strided-fp32-exact-v1', a=identity, b=BASE_ID, device='cuda',
                                 steps_per_seat=n, rows=496*n, max_abs=0., seed=193000000+i*1000)
    require([digest(f.read_bytes()) for f in (BASE,Path(str(BASE)+'.json'))]==BASE_ID, 'parent drift')
    require(ids==expected and len({v[0] for v in ids.values()})==17, 'roster drift')
    require(canonical(pilots)==canonical(plan['parity']), 'preflight drift')


def schedule():
    mix = [list(map(int, s.split(','))) for line in (ROOT/'native/data/lineups-human-mix.txt').read_text().splitlines()
           if (s:=line.split('#')[0].strip())]
    concrete = sorted(set(range(2,39))-{12,15})
    h, labels, blocks = sha256(), [], {}
    for i, (seed,cell) in enumerate(product(SEEDS,CELLS)):
        rng = random.Random(f'B01:{seed}:{cell}')  # inherited scenario seeds, not a result path
        if cell=='iid':
            deals = [[rng.choices(concrete,k=3) for _ in range(2)] for m in range(124)]
        else:
            deals = [rng.sample(sorted(set(permutations(mix[m%21]))),2) for m in range(124*(i//2),124*(i//2+1))]
            rng.shuffle(deals)
        for block in (0,1):
            scene = dict(seed=seed,cell=cell,block=block)
            base = 192000000+1000*(2*i+block)
            order = permutation(base^0x5a5a5a5a,124)
            x,y = ([list(deals[m][b]) for m in order] for b in (block,1-block))
            opts = dict(pairs=124,seed_base=base,maps=list(range(124)),swap_kits=False,n_threads=10,n_slots=248,
                        delay_a=0,delay_b=0,temp_a=[1.]*3,temp_b=[1.]*3,use_bf16=False,max_ticks=10800,a_kits=x,b_kits=y)
            rows = [dict(pair=p,seed=base+p,map=m,side=s,a_kit=x[p],kits=(y[p]+x[p] if s else x[p]+y[p]))
                    for p,m in enumerate(order) for s in (0,1)]
            for flags in (0,5):
                h.update(canonical([scene,opts,13*base+1,17*base+2,flags,rows]))
                for r in rows:
                    s = r['side']
                    h.update(struct.pack('<III7B6xBBxii',r['seed'],r['map'],10800,s,*r['kits'],flags*(1-s),flags*s,112,112))
            for arm,rung in product(ARMS,STEPS.values()):
                label = dict(scene,arm=arm,rung=rung)
                name = f'{seed}_{cell}_{block}_{arm}_{rung}'
                actor = checkpoint(arm,seed,rung)
                labels.append([name,label,str(actor.relative_to(ROOT)),5 if 'direct' in arm else 0,
                               str(BASE.relative_to(ROOT)),BASE_ID])
                blocks[name] = (label,actor,base,rows)
    require(h.hexdigest()==SCHEDULE and len(blocks)==64,'scenario fingerprint')
    return dict(schedule_sha256=SCHEDULE,games=15872,batch_sha256=digest(canonical(labels))),blocks


def read_batch(data,label,actor,base,tasks,stream,groups):
    rows = [json.loads(line,object_pairs_hook=unique) for line in data.splitlines()]
    require(len(rows)==248,'block size')
    arm,seed,cell,rung = (label[k] for k in ('arm','seed','cell','rung'))
    counts = Counter()
    for row,t in zip(rows,tasks,strict=True):
        want = dict(t,seed_base=base,a=str(actor.resolve()),b=str(BASE.resolve()))
        require(canonical({k:row[k] for k in want})==canonical(want),'wrong task or actor')
        if 'direct' in arm:
            require(canonical([row['behavior'][k] for k in ('latched_a','chords_a','hold_gt0_a')])==b'[0,0,0]\n', 'direct leak')
        end,kind,ticks = row['outcome'],row['draw_kind'],row['ticks']
        require(type(ticks) is int and 1<=ticks<=10800 and (kind=='timeout')==(ticks==10800)
                and ((end=='draw' and kind in ('both-dead','neither-won','timeout')) or
                     (end in ('a','b') and kind is None)), 'terminal')
        counts[end]+=1
        m,s = t['map'],t['side']
        y = t['kits'][:3] if s else t['kits'][3:]
        fid = digest(canonical([m,t['seed'],t['a_kit'],y]))
        sign = {'a':1,'b':-1,'draw':0}[end]
        stream.update(canonical(dict(label,map=m,seat=s,fixture=fid,score=(sign+1)/2,ticks=ticks,
                                     sudden_death=ticks>=6960,timeout=ticks==10800)))
        for key in ('total',seed,cell,(seed,cell),('seat',s),('map',m)):
            groups[arm,key,rung].append((sign,ticks))
    return dict(sha256=digest(data),games=248,pairs=124,delay_a=0,delay_b=0,
                wins=counts['a'],losses=counts['b'],draws=counts['draw'])


def tally(rows):
    n = len(rows)
    counts = Counter(s for s,_ in rows)
    score = .5+sum(s for s,_ in rows)/(2*n)
    early = .5+sum(s for s,t in rows if t<6960)/(2*n)
    return dict(games=n,wins=counts[1],losses=counts[-1],draws=counts[0],score=score,gap=score-.5,
                late_as_draw=early,late_as_draw_gap=early-.5,late=sum(t>=6960 for _,t in rows),
                timeouts=sum(t==10800 for _,t in rows),mean_ticks=sum(t for _,t in rows)/n)


def interval(values):
    # Integer half-points / 32: two seeds x two cells x two assignments x two seats per map.
    mu = sum(values)/124
    sd = sqrt(sum((x-mu)**2 for x in values)/123)
    radius = Z*sd/sqrt(124)
    return dict(delta=mu,map_sd=sd,simultaneous_ci=[mu-radius,mu+radius])


def trajectory(groups,arm):
    def pair(key):
        mid,final = (tally(groups[arm,key,r]) for r in STEPS.values())
        return dict(mid=mid,final=final,growth=final['score']-mid['score'],
                    late_as_draw_growth=final['late_as_draw']-mid['late_as_draw'])
    def gaps(rung):
        legs = [groups[arm,('map',m),rung] for m in range(124)]
        require(all(len(g)==16 for g in legs),'map imbalance')
        return [sum(s for s,_ in g)/32 for g in legs]
    mid,final = map(gaps,STEPS.values())
    return dict(**pair('total'),intervals=dict(mid_gap=interval(mid),final_gap=interval(final),
                growth=interval([b-a for a,b in zip(mid,final)])),
                by_seed={str(k):dict(**pair(k),by_cell={c:pair((k,c)) for c in CELLS}) for k in SEEDS},
                by_seat={str(k):pair(('seat',k)) for k in (0,1)},by_cell={c:pair(c) for c in CELLS})


def compare(actual,expected,where='summary'):
    require(type(actual) is type(expected),where+': type')
    if isinstance(expected,dict):
        require(actual.keys()==expected.keys(),where+': fields')
        for k in expected:
            compare(actual[k],expected[k],where+'.'+k)
    elif isinstance(expected,list):
        for a,b in zip(actual,expected,strict=True):
            compare(a,b,where)
    else:
        require(abs(actual-expected)<1e-14 if isinstance(actual,float) else actual==expected,where+': mismatch')


def audit(folder,pin):
    require(pin==PIN,'wrong external pin')
    require((folder/'summary.json').is_file(),'B02 not closed')
    summary,plan,receipt = [record(folder/(f+'.json')) for f in ('summary','plan','receipt')]
    spec = plan['spec']
    require(plan['pin']==digest(canonical(spec))==PIN and spec['protocol']=='B02','spec drift')
    panel,blocks = schedule()
    require(panel==spec['panel'],'schedule or labels')
    for namespace in ('inputs','amendment'):
        for path,sha in spec[namespace].items():
            require(digest((ROOT/path).read_bytes())==sha, 'source drift: '+path)
    verify_actors(plan)
    require({p.stem for p in folder.glob('*.jsonl')}==set(blocks),'ledger files')
    groups,stream = defaultdict(list),sha256()
    found = {k:read_batch((folder/(k+'.jsonl')).read_bytes(),*v,stream,groups) for k,v in blocks.items()}
    require(canonical(receipt)==canonical(dict(allocation=digest(canonical(plan)),blocks=found)), 'receipt mismatch')
    report = dict(protocol='B02',games=15872,learner_steps=STEPS,clusters=124,unit='map',bonferroni_z=Z,
                  arms={arm:trajectory(groups,arm) for arm in ARMS},pin=PIN,
                  scored_sha256=stream.hexdigest(),receipt=digest(canonical(receipt)))
    compare(summary,report)
    return dict(pin=PIN,summary_sha256=digest(canonical(summary)),receipt_sha256=report['receipt'],
                scored_sha256=stream.hexdigest(),**panel,worlds=992,maps=124,
                arms={k:{s:v for s,v in r.items() if not s.startswith('by_')} for k,r in report['arms'].items()})


if __name__=='__main__':
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--closed',required=True)
    print(json.dumps(audit(RL/'bridge02',ap.parse_args().closed),sort_keys=True,indent=2,allow_nan=False))

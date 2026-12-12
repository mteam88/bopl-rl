"""D01 stage 1 only. Independent, read-only reconstruction after summary close."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[3]
RL = ROOT/'native/artifacts/rl'
PIN = '9eb47b28ea869d55d18961ae81c08de4ef3515f27954ad220827469222b1289c'
RESPONSE = '6ec71125479362a4cd84f1b22ac1ddb37da0f4c94dd01408a2c44cf734c4a910'
SEEDS = (12881, 13137)
ARMS = ('r12881', 'r13137', 'base')
KITS = [[9,20,2], [20,6,2], [9,37,2], [20,11,2]]
POOL = [v for v in range(2,39) if v not in (12,15)]
CAUSES = {'self','opponent','environment','other'}
METRICS = ('score','late_as_draw','late_rate','timeout_rate')
MAPS = 124


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def canonical(x):
    return (json.dumps(x, sort_keys=True, separators=(',',':'), allow_nan=False)+'\n').encode()


def digest(data):
    return sha256(data).hexdigest()


def record(path):
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(raw == canonical(obj), f'noncanonical {path}')
    return obj


def pcg_words(seed):
    # Single uint32 SeedSequence, PCG64, low half first. See rank_transfer/menu.c.
    u32, u64, u128 = (2**b-1 for b in (32,64,128))
    def fold(x):
        x &= u32
        return x ^ (x >> 16)
    def mix(x, factor=0x931e8875):
        nonlocal salt
        x ^= salt
        salt = (salt*factor) & u32
        return fold(x*salt)
    salt = 0x43b0d7e5
    pool = list(map(mix, [seed,0,0,0]))
    for i in range(4):
        for j in range(4):
            if i != j:
                pool[j] = fold(0xca01f9dd*pool[j] - 0x4973f715*mix(pool[i]))
    salt = 0x8b51f9dd
    buf = [mix(x,0x58f38ded) for x in pool*2]
    a,b,c,d = [lo+(hi<<32) for lo,hi in zip(buf[::2],buf[1::2])]
    inc = ((c<<65)+(d<<1)+1) & u128
    mul = (2549297995355413924<<64) + 4865540595714422341
    state = (((a<<64)+b+inc)*mul+inc) & u128
    while True:
        state = (state*mul+inc) & u128
        x = (state ^ (state>>64)) & u64
        rot = state>>122
        x = ((x>>rot) | (x<<(64-rot))) & u64
        yield x & u32
        yield x >> 32


def permutation(seed, n):
    words = pcg_words(seed)
    order = list(range(n))
    for i in range(n-1,0,-1):
        j = i+1
        while j > i:
            j = next(words) & ((1<<i.bit_length())-1)
        order[i],order[j] = order[j],order[i]
    return order


def schedule(training):
    blocked = [set(training) for _ in KITS]
    for block in range(16):
        base = 472000000 + 1000*block
        rng = random.Random(f'D01:{base}')
        used = blocked[block%4]
        worlds = []
        for map_id in permutation(base ^ 0x5a5a5a5a, MAPS):
            while True:
                defender = rng.choices(POOL,k=3)
                key = tuple(sorted(defender))
                if key not in used:
                    used.add(key)
                    break
            worlds.append((map_id,defender))
        yield block,base,worlds


def checkpoint(path, identity):
    side = Path(str(path)+'.json').read_bytes()
    require(digest(path.read_bytes()) == identity['sha256'] and digest(side) == identity['metadata_sha256'],
            f'checkpoint mismatch {path}')
    meta = json.loads(side)
    require(meta['weights_sha256'] == identity['sha256'] and meta['precision']=='float32', 'metadata drift')
    return meta


def provenance(rl, models):
    plan = record(rl/'defense01/plan.json')
    spec = plan['spec']
    require(plan['pin'] == digest(canonical(spec)) == PIN and spec['responses']==RESPONSE, 'wrong D01 pin')
    response = record(rl/'response01/plan.json')
    require(digest(canonical(response)) == RESPONSE, 'wrong response pin')
    require(set(models)==set(ARMS) and len({m['sha256'] for m in models.values()})==3, 'wrong actors')
    base = models['base']
    require(base['path']=='native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin'
            and {k:base[k] for k in ('sha256','metadata_sha256')}==response['parent'], 'parent identity')
    paths = {'base':rl/'v5_h512_142b/v5-142b-ema.bin'}
    checkpoint(paths['base'],base)
    training = set()
    for seed in SEEDS:
        arm = f'r{seed}'
        folder = rl/f'response01/close-brawl_{seed}'
        rows = (folder/'lineups.txt').read_bytes()
        require(digest(rows)==response['trials'][str(seed)]['lineups_sha256'], 'training lineups drift')
        for row in rows.splitlines():
            ids = list(map(int,row.split(b',')))
            require(len(ids)==6 and ids[:3] in KITS, 'training kit')
            training.add(tuple(sorted(ids[3:])))
        rec = record(folder/'receipt.json')
        path = paths[arm] = folder/'train/checkpoints/policy-491520000.bin'
        require(rec['seed']==seed and rec['family']=='close-brawl' and rec['pin']==RESPONSE
                and rec['initial']['sha256']==base['sha256'] and rec['path']==str(path)
                and rec['physical_steps']==491520000 and rec['learner_steps']==245760000, 'response receipt')
        require(models[arm]==dict(path=str(path),receipt=digest(canonical(rec)),**rec['endpoint']), 'endpoint')
        meta = checkpoint(path,rec['endpoint'])
        cfg = meta['config']
        require(meta['step']==491520000 and meta['learner_steps']==245760000 and cfg['seed']==seed
                and cfg['learner_delay_ticks']==cfg['observation_delay_ticks']==0, 'wrong endpoint controls')
    require(len(training)==512, 'training overlap')
    return paths,training


def unique(pairs):
    result = dict(pairs)
    require(len(result)==len(pairs), 'duplicate JSON key')
    return result


def batch(raw, receipt, block, base, worlds, arm, paths):
    kit = KITS[block%4]
    rows = [json.loads(line,object_pairs_hook=unique) for line in raw.splitlines()]
    n = len(worlds)
    require(len(rows)==2*n, 'incomplete batch')
    counts = Counter(r['outcome'] for r in rows)
    expected = dict(games=2*n,pairs=n,delay_a=0,delay_b=0,wins=counts['a'],losses=counts['b'],
                    draws=counts['draw'],sha256=digest(raw))
    require(canonical(receipt)==canonical(expected), f'block receipt {arm}/{block}')
    for i,r in enumerate(rows):
        pair,seat = divmod(i,2)
        m,defender = worlds[pair]
        task = dict(a=str(paths[arm].resolve()),b=str(paths['base'].resolve()),pair=pair,side=seat,
                    map=m,seed=base+pair,seed_base=base,a_kit=kit,kits=defender+kit if seat else kit+defender)
        require(canonical({k:r[k] for k in task})==canonical(task),f'task {arm}/{block}/{i}')
        t,outcome,kind = r['ticks'],r['outcome'],r['draw_kind']
        require(type(t) is int and 0<t<=10800 and outcome in ('a','b','draw')
                and (kind=='timeout')==(t==10800)
                and (kind in ('timeout','both-dead','neither-won') if outcome=='draw' else kind is None),
                f'invalid result {arm}/{block}/{i}')
        require(len(r['deaths'])==2 and all(
            set(d)==CAUSES|{'code'} and all(type(d[k]) is int and 0<=d[k]<2**32 for k in CAUSES)
            and (d['code'] is None or type(d['code']) is int and 0<=d['code']<2**32)
            for d in r['deaths']), 'death counts')
        points = {'a':2,'draw':1,'b':0}[outcome]
        fid = digest(canonical([m,base+pair,kit,defender]))
        item = dict(panel='gate',seed=0,opp=0,arm=arm,map=m,block=block,seat=seat,fixture=fid,
                    score=points/2,ticks=t,timeout=t==10800,sudden_death=t>=6960)
        tally = Counter(games=1,ticks=t,wins=int(points==2),draws=int(points==1),losses=int(points==0),
                        score=points,late_as_draw=1 if t>=6960 else points,
                        late_rate=2*int(t>=6960),timeout_rate=2*int(t==10800))
        yield item,tally,{k:r['deaths'][0][k] for k in CAUSES}


def rates(counts):
    n = counts['games']
    return dict(games=n,wins=counts['wins'],draws=counts['draws'],losses=counts['losses'],
                late=counts['late_rate']//2,timeouts=counts['timeout_rate']//2,mean_ticks=counts['ticks']/n,
                **{k:counts[k]/(2*n) for k in METRICS})


def contrasts(cells):
    # Paired even for late/timeout: one integer numerator per map, NOT per responder or game.
    out = {}
    for key in METRICS:
        nums = []
        for m in range(MAPS):
            a,b,c = (cells[arm,m] for arm in ARMS)
            require(a['games']==b['games']==c['games']==32, 'unbalanced map')
            nums.append(a[key]+b[key]-2*c[key])
        delta = sum(nums)/(128*MAPS)
        sd = statistics.stdev(nums)/128
        margin = 1.6573363970486297*sd/math.sqrt(MAPS)
        out[key] = dict(delta=delta,sd=sd,lower95=delta-margin,upper95=delta+margin,
                        paired_deltas=[v/128 for v in nums])
    return out


def gates(comp, totals):
    return dict(lift_3pp=comp['score']['delta']>=.03,positive_lower=comp['score']['lower95']>0,
                both_positive=all(totals[a]['score']>totals['base']['score'] for a in ARMS[:2]),
                late_as_draw_positive=comp['late_as_draw']['delta']>0)


def describe(group):
    counts = {a:rates(group[a]) for a in ARMS}
    effects = {a:{k:counts[a][k]-counts['base'][k] for k in METRICS} for a in ARMS[:2]}
    effects['pooled'] = {k:statistics.mean(v[k] for v in effects.values()) for k in METRICS}
    return dict(arms=counts,minus_base=effects)


def compare(expected,actual,field='summary'):
    require(type(expected) is type(actual),f'{field} type')
    if isinstance(expected,dict):
        require(expected.keys()==actual.keys(),f'{field} keys')
        for k in expected:
            compare(expected[k],actual[k],f'{field}/{k}')
    elif isinstance(expected,list):
        require(len(expected)==len(actual),f'{field} length')
        for i,(x,y) in enumerate(zip(expected,actual)):
            compare(x,y,f'{field}/{i}')
    elif isinstance(expected,float):
        require(math.isclose(expected,actual,abs_tol=1e-14,rel_tol=0),f'{field} value')
    else:
        require(expected==actual,f'{field} mismatch')


def audit(rl):
    folder = rl/'defense01/gate'
    summary = record(folder/'summary.json')  # mandatory close marker before any other read
    require(summary['pin']==PIN and summary['mode']=='gate' and summary['games']==11904, 'not closed D01')
    receipt = record(folder/'receipt.json')
    models = receipt['models']
    paths,training = provenance(rl,models)
    names = {f'gate_0_0_{i}_{a}' for i in range(16) for a in ARMS}
    require(set(receipt)=={'pin','models','blocks'} and receipt['pin']==PIN and set(receipt['blocks'])==names
            and {p.stem for p in folder.glob('*.jsonl')}==names, 'receipt or file inventory')
    stream = sha256()
    totals,cells,deaths = (defaultdict(Counter) for _ in range(3))
    kits = [defaultdict(Counter) for _ in KITS]
    seats = [defaultdict(Counter) for _ in range(2)]
    for block,base,worlds in schedule(training):
        for arm in ARMS:
            name = f'gate_0_0_{block}_{arm}'
            raw = (folder/f'{name}.jsonl').read_bytes()
            for item,count,causes in batch(raw,receipt['blocks'][name],block,base,worlds,arm,paths):
                stream.update(canonical(item))
                totals[arm].update(count)
                cells[arm,item['map']].update(count)
                kits[block%4][arm].update(count)
                seats[item['seat']][arm].update(count)
                deaths['gate/'+arm].update(causes,games=1)
    panels = {a:dict(rates(c),opponents={'0':rates(c)}) for a,c in totals.items()}
    comp = contrasts(cells)
    checks = gates(comp,totals)
    expected = dict(protocol='D01',mode='gate',pin=PIN,models=models,games=11904,unit='map',
                    unit_order=list(range(MAPS)),panels=dict(gate=panels),checks=checks,advance=all(checks.values()),
                    contrasts=dict(responders_minus_base=comp),scored_sha256=stream.hexdigest(),
                    deaths={k:dict(v) for k,v in deaths.items()})
    compare(expected,summary)
    return dict(pin=PIN,summary_sha256=digest(canonical(summary)),receipt_sha256=digest(canonical(receipt)),
                scored_sha256=stream.hexdigest(),games=11904,maps=MAPS,checks=checks,advance=all(checks.values()),
                paired_by_map={k:{f:v for f,v in d.items() if f!='paired_deltas'} for k,d in comp.items()},
                overall=describe(totals),by_ordered_kit=[dict(kit=k,**describe(g)) for k,g in zip(KITS,kits)],
                by_seat=[dict(seat=i,**describe(g)) for i,g in enumerate(seats)])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--closed',choices=[PIN],required=True,help='explicitly supply the frozen stage-1 pin')
    parser.parse_args()
    print(json.dumps(audit(RL),indent=2,sort_keys=True,allow_nan=False))

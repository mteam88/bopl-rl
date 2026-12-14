"""Independent KC10 CPU reconstruction. Only closed panels, no simulator or model imports."""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

import check_kq02 as c
from check_kc09 import BRAWL, RIVALS, task, check_parity, compare


ROOT = c.ROOT/'kc10'
BASE = 631000000
FAMILIES = ('roll','bow','other','brawl','rotated')
ACTORS = ('founder','ordinary','joint','mixed','kc05','blend','student','oldblend','jointblend')
CANDIDATES = ('mixed',)
ROTATED = [kit[1:]+kit[:1] for kit in BRAWL]
COUNT = 720
SEAL = '184ab4d3eb20e64826fff37f210cdfb8240ccad4aedea3bd1fde40f743f0ff20'
TRAIN = 'cdf148aa0710583555be65299c1bed7ce88b9591bb574ef30b16e8054f57b04d'
PRIOR = '783add8d34787b38bb103dbd538f9dbaa0a19f68e06022007d36ac9220341941'


def exclusions():
    """KS05 draws 192 additional distinct non-counter defender multisets."""
    blocked = c.exclusions()
    rng = random.Random('KS05:defenders')
    target = len(blocked)+192
    while len(blocked)<target:
        blocked.add(tuple(sorted(rng.choices(c.POOL,k=3))))
    return blocked


def fixtures():
    blocked = exclusions()
    target = {tuple(sorted(x)) for x in BRAWL+[kit for kit,_ in c.KITS.values()]}
    for family in FAMILIES:
        # Rotations use the original Brawl world, including the same random draws.
        i = FAMILIES.index('brawl' if family=='rotated' else family)
        partition = np.random.default_rng(BASE+100000+i).permutation(124).reshape(4,31)
        for block in range((4,4,16,8)[i]):
            rival = RIVALS[block%2]
            seed = BASE+1000*(20*i+block)
            gen = np.random.default_rng(seed)
            maps = np.random.default_rng(seed^0x5a5a5a5a).permutation(124).tolist()

            def sample(excluded):
                while True:
                    triple = gen.choice(c.POOL,3).tolist()
                    if tuple(sorted(triple)) not in excluded:
                        return triple

            if family in c.KITS:
                fixed = set(partition[block])
                right = [c.KITS[family][1] if m in fixed else sample(blocked) for m in maps]
                orders = [[list(x)]*124 for x in c.ORDERS[family]]
            elif family=='other':
                a,b = zip(*[(sample(target),sample(blocked)) for _ in maps],strict=True)
                orders,right = [a],list(b)
            else:
                kits = BRAWL if family=='brawl' else ROTATED
                orders = [[kits[(m+block//2)%4] for m in maps]]
                right = [sample(blocked) for _ in maps]
            for order,left in enumerate(orders):
                rows = [dict(seed_base=seed,pair=j,seed=seed+j,map=maps[j],side=side,
                             a_kit=a,kits=b+a if side else a+b)
                        for j,(a,b) in enumerate(zip(left,right,strict=True)) for side in (0,1)]
                for actor in ACTORS:
                    yield f'{family}_{block}_{order}_{actor}',family,actor,rival,rows


def control(paths,key,arm):
    """Recreate a raw little-endian float32 average and its expected sidecar."""
    path = c.ROOT/'kc10-controls'/(key+'.bin')
    founder,donor = [np.fromfile(paths[k],dtype='<f4') for k in ('founder',arm)]
    assert founder.shape==donor.shape
    midpoint = (founder+donor)*np.float32(.5)
    assert np.isfinite(midpoint).all() and path.read_bytes()==midpoint.tobytes()
    sidecar = Path(str(path)+'.json')
    meta = c.load(Path(paths['oldblend']+'.json'))
    meta['weights_sha256'] = c.sha(path)
    meta['config'].update(algorithm=f'KC10 founder and {arm}',study=SEAL)
    assert c.canonical(c.load(sidecar))==c.canonical(meta)
    return str(path),[meta['weights_sha256'],c.sha(sidecar)]


def actors(previous):
    paths,ids = {},{}
    for name in ('founder','student','oldblend','kc05',*RIVALS):
        old = 'blend' if name=='oldblend' else name
        paths[name],ids[name] = previous['paths'][old],previous['models'][old]
    root = c.ROOT/'ks05'
    assert c.sha(root/'complete.json')==SEAL
    receipt = c.load(root/'complete.json')
    assert c.sha(root/'plan.json')==receipt['allocation']
    allocation = c.load(root/'plan.json')
    assert sha256(c.canonical(allocation['spec'])+b'\n').hexdigest()==allocation['pin']==TRAIN
    table = allocation['spec']['tables']['joint']
    assert c.exclusions() | {tuple(sorted(row[3:])) for row in table} == exclusions()
    for name in ('ordinary','joint','mixed'):
        evidence = root/name/'receipt.json'
        assert c.sha(evidence)==receipt['records'][name]
        rec = c.load(evidence)
        assert rec['pin']==TRAIN and rec['initial']['sha256']==ids['founder'][0]
        assert rec['seed']==134927 and rec['updates']==10000 and rec['learner_steps']==245760000
        paths[name] = str(root/name/'train/checkpoints/policy-491520000.bin')
        assert paths[name]==rec['path']
        ids[name] = [rec['endpoint'][k] for k in ('sha256','metadata_sha256')]
    for name,path in paths.items():
        assert ids[name]==[c.sha(Path(path+s)) for s in ('','.json')]
        assert c.load(Path(path+'.json'))['weights_sha256']==ids[name][0]
    for key,arm in [('blend','mixed'),('jointblend','joint')]:
        paths[key],ids[key] = control(paths,key,arm)
    assert len({w for w,m in ids.values()})==11
    return paths,ids


def validate_plan(plan,pin):
    assert __debug__ and sha256(c.canonical(plan)).hexdigest()==pin
    assert plan['study']=='KC10' and plan['kc']==TRAIN and plan['ks']==SEAL
    previous = c.load(c.ROOT/'kc09/plan.json')
    assert sha256(c.canonical(previous)).hexdigest()==plan['kc09']==PRIOR
    assert plan['numpy']==np.__version__ and plan['torch']==previous['torch']
    assert plan['env']==dict(previous['env'],BOPL_RL_LOG_DIR=str(ROOT/'logs'))
    for group in ('files','inputs'):
        assert previous[group].items()<=plan[group].items()
        assert all(c.sha(c.HERE.parents[2]/k)==v for k,v in plan[group].items())
    assert actors(previous)==(plan['paths'],plan['models'])
    assert plan['pilots']==[[name,'founder',BASE+500000+i*1000] for i,name in enumerate((*ACTORS,*RIVALS))]
    assert len(plan['tasks'])==COUNT
    for fx,item in zip(fixtures(),plan['tasks'],strict=True):
        assert c.canonical(task(*fx))==c.canonical(item),fx[0]


def batches(plan,receipt):
    assert len(receipt['games'])==COUNT
    assert {f.stem for f in ROOT.glob('*.jsonl')}==set(receipt['games'])
    for name,family,actor,rival,scheduled in fixtures():
        raw = (ROOT/(name+'.jsonl')).read_bytes()
        stats = receipt['games'][name]
        rows = c.validate(raw,scheduled,plan['paths'][actor],plan['paths'][rival],stats)
        for row,want in zip(rows,scheduled,strict=True):
            assert c.canonical({k:row[k] for k in want})==c.canonical(want)
            behavior = row['behavior']
            assert all(type(behavior[k]) is int and behavior[k]>=0
                       for k in ('decisions','free_a','latched_a','free_b','latched_b'))
        yield family,actor,rival,rows


def clear(groups,label,ref):
    mean,width = groups[label]['mixed']['minus_pp'][ref]
    return (mean>=3 and mean>width and
            min(groups[label+'/'+v]['mixed']['minus_pp'][ref][0] for v in RIVALS)>0)


def eligible(groups):
    def delta(label,ref):
        return groups[label]['mixed']['minus_pp'][ref][0]
    return (clear(groups,'brawl','joint') and
            all(clear(groups,'overall',ref) for ref in ('blend','kc05','ordinary')) and
            min(delta('overall',p) for p in ('joint','student'))>0 and
            min(delta(f,'founder') for f in c.KITS)>=0 and
            min(delta(f,p) for f in ('other','brawl') for p in ('ordinary','founder'))>=-2)


def reconstruct(stream):
    """Rejoin by seated start, independent of batch order. Always cluster by map."""
    played = {name:{} for name in ACTORS}
    subsets = {}
    for family,actor,rival,rows in stream:
        games = played[actor]
        for x in rows:
            side = x['side']
            k = x['map'],x['seed'],side,rival,tuple(x['kits'])
            assert k not in games
            games[k] = x['ticks'],{'a':2,'draw':1,'b':0}[x['outcome']]
            if actor!='founder':
                continue
            groups = [family,f'{family}/{rival}',f'{family}/seat{side}']
            if family in c.KITS:
                order = c.ORDERS[family].index(tuple(x['a_kit']))
                enemy = x['kits'][:3] if side else x['kits'][3:]
                groups += [f'{family}/order{order}',f'{family}/{rival}/order{order}',
                           family+('/counter' if enemy==c.KITS[family][1] else '/random')]
            if family in ('brawl','rotated'):
                kits = BRAWL if family=='brawl' else ROTATED
                groups.append(f"{family}/kit{kits.index(x['a_kit'])}")
            else:
                groups += ['overall','overall/'+rival]
            for label in groups:
                subsets.setdefault(label,[]).append((k,family))
    keys = played['founder'].keys()
    assert len(keys)==19840 and all(bucket.keys()==keys for bucket in played.values())
    report = {}
    for label,entries in subsets.items():
        # 48,48,32 games per map. Weights 2,2,3 give equal mass and allow exact sums.
        overall = label.split('/')[0]=='overall'
        ids = np.array([k[0] for k,f in entries])
        w = np.array([3 if f=='other' else 2 for k,f in entries]) if overall else np.ones(len(ids),int)
        counts = np.bincount(ids,weights=w)
        assert len(counts)==124 and min(counts)==max(counts)>0
        mass = int(w.sum())
        by_map = {}
        cell = report[label] = {}
        for name,games in played.items():
            t,y = np.array([games[k] for k,f in entries]).T
            early,late = t<=600,t>=6960
            row = cell[name] = dict(games=len(t),timeouts=int(sum(t==10800)))
            for value,field in enumerate(('losses','draws','wins')):
                mask = y==value
                row[field] = int(mask.sum())
                row['early_'+field] = int((mask & early).sum())
                row['late_'+field] = int((mask & late).sum())
            by_map[name] = {}
            for field,data in [('score',y),('late_as_draw',np.where(late,1,y))]:
                row[field] = float(w@data)/(2*mass)
                by_map[name][field] = np.bincount(ids,weights=w*data)
        for actor in CANDIDATES:
            for score,contrast in [('score','minus_pp'),('late_as_draw','late_minus_pp')]:
                results = cell[actor][contrast] = {}
                for ref in ACTORS:
                    d = by_map[actor][score]-by_map[ref][score]
                    results[ref] = [50*float(d.sum())/mass,float(98*np.std(d/counts,ddof=1)/124**.5)]
    assert len(report)==76
    result = dict(groups=report,primary=clear(report,'brawl','joint'),passed=dict(mixed=eligible(report)))
    for output,field in [('macro','minus_pp'),('late_macro','late_minus_pp')]:
        result[output] = {v:{a:report['overall' if v=='both' else 'overall/'+v][a][field]
                             for a in CANDIDATES} for v in ('both',*RIVALS)}
    return result


def verify(pin,receipt_hash):
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert c.sha(ROOT/'receipt.json')==receipt_hash and (ROOT/'score.json').is_file()
    plan,receipt = c.load(ROOT/'plan.json'),c.load(ROOT/'receipt.json')
    validate_plan(plan,pin)
    assert receipt['pin']==pin
    check_parity(plan,receipt)
    result = reconstruct(batches(plan,receipt))
    score = c.load(ROOT/'score.json')
    failures = score.pop('failures')
    assert failures.keys()==result['passed'].keys()
    assert all(type(v) is list and bool(v)!=result['passed'][k] for k,v in failures.items())
    compare(score,result)
    assert c.sha(ROOT/'receipt.json')==receipt_hash and c.load(ROOT/'plan.json')==plan
    return dict(pin=pin,receipt=receipt_hash,primary=result['primary'],passed=result['passed'],macro=result['macro'])


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

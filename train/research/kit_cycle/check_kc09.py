"""Independent KC09 CPU reconstruction. No simulator or model imports."""
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np

import check_kq02 as c


ROOT = c.ROOT/'kc09'
BASE = 627000000
FAMILIES = ('roll','bow','other','brawl')
ACTORS = ('founder','ordinary','joint','tilted','kc05','blend','student')
CANDIDATES = ('student','joint')
RIVALS = ('dc','k2')
BRAWL = [[9,20,2],[20,6,2],[9,37,2],[20,11,2]]
COUNT = 504
KS04 = 'e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50'
KC05 = '3462ae09c0d132bd8df39d18b2045a4d48545ec8d1de1ed795fd3d8fbc889853'
KQ03 = 'd0af1dc1402097beb8e545810bbf5a483d506027215305552e14aedfbd2ad061'
TRAIN = 'ccc7b4e72ae34f00d49a0679397cca90f08c742e0c8119eb38717f46a0cc74b0'
FIXED = {
    'dc': ('dc01/broad_13137/train/checkpoints/policy-491520000.bin',
           'ca5032428f2deac48f4f4e62ad3636eabf2f25edf3e669a232e165ea7ca87bec',
           '59ef263d2f1b0a6ab098f5d689df386fc27d025be45cf03e1106bd41999b27fa'),
    'k2': ('benchmarks/k2-s912/policy-1333395456.bin',
           'd3b370521c71b05e566c6ee9f53140ad33e33399bf6a8618783523756cbe6110',
           'c66ed35644616b34101a2e5457639e817d58f07f9f426f021a6b48444ad175e3'),
}


def fixtures():
    blocked = c.exclusions()
    target = {tuple(sorted(x)) for x in BRAWL+[kit for kit,_ in c.KITS.values()]}
    for i,family in enumerate(FAMILIES):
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
                orders = [[BRAWL[(m+block//2)%4] for m in maps]]
                right = [sample(blocked) for _ in maps]
            for order,left in enumerate(orders):
                rows = [dict(seed_base=seed,pair=j,seed=seed+j,map=maps[j],side=side,
                             a_kit=a,kits=b+a if side else a+b)
                        for j,(a,b) in enumerate(zip(left,right,strict=True)) for side in (0,1)]
                for actor in ACTORS:
                    yield f'{family}_{block}_{order}_{actor}',family,actor,rival,rows


def task(name,family,actor,rival,rows):
    entry = c.task(name,family,actor,rival,rows)
    if rival=='k2':
        packed = sha256()
        for row in rows:
            writers = (16,112) if row['side'] else (112,16)
            packed.update(struct.pack('<III7B9xii',row['seed'],row['map'],10800,row['side'],
                                      *row['kits'],*writers))
        entry[-1] = packed.hexdigest()
    return entry


def actors(seal):
    paths,ids = c.actor_ids(KS04)
    paths = {k:paths[k] for k in c.REFS}
    ids = {k:ids[k] for k in c.REFS}
    for key,(path,w,m) in FIXED.items():
        paths[key],ids[key] = str(c.ROOT/path),[w,m]
    for folder,expected,key in [('kc05',KC05,'kc05'),('kc08',seal,'student')]:
        path = c.ROOT/folder
        assert c.sha(path/'complete.json')==expected
        rec = c.load(path/'complete.json')
        assert len(rec['rounds'])==18
        paths[key],ids[key] = str(path/'round18.bin'),rec['rounds'][-1]['weights']
        if key=='student':
            assert rec['pin']==TRAIN
            paths['blend'],ids['blend'] = str(path/'blend.bin'),rec['blend']
    assert len({w for w,m in ids.values()})==9
    for key,path in paths.items():
        assert ids[key]==[c.sha(Path(path+s)) for s in ('','.json')]
        assert c.load(Path(path+'.json'))['weights_sha256']==ids[key][0]
    return paths,ids


def validate_plan(plan,pin):
    assert __debug__ and sha256(c.canonical(plan)).hexdigest()==pin
    assert plan['study']=='KC09' and plan['kc']==TRAIN and plan['kq03']==KQ03
    assert plan['kc05']==KC05 and plan['numpy']==np.__version__
    assert plan['env']['BOPL_RL_LOG_DIR']==str(ROOT/'logs')
    for group in ('files','inputs'):
        assert plan[group] and all(c.sha(c.HERE.parents[2]/k)==v for k,v in plan[group].items())
    assert actors(plan['ks'])==(plan['paths'],plan['models'])
    assert plan['pilots']==[[name,'founder',BASE+500000+i*1000] for i,name in enumerate((*ACTORS,*RIVALS))]
    assert len(plan['tasks'])==COUNT
    for fx,item in zip(fixtures(),plan['tasks'],strict=True):
        assert c.canonical(task(*fx))==c.canonical(item),fx[0]


def check_parity(plan,receipt):
    for (a,b,seed),item in zip(plan['pilots'],receipt['parity'],strict=True):
        n = item['steps_per_seat']
        assert type(n) is int and 2<=n<=64
        assert item==dict(a=plan['models'][a],b=plan['models'][b],seed=seed,device='cuda',
                          gate='strided-fp32-exact-v1',steps_per_seat=n,rows=496*n,max_abs=0.)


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


def eligible(groups,key):
    """Independent inequalities. Zero on a target is allowed, a rival tie is not."""
    primary = ('blend','kc05','ordinary')
    def delta(label,ref):
        return groups[label][key]['minus_pp'][ref][0]
    for ref in primary:
        mean,width = groups['overall'][key]['minus_pp'][ref]
        if not (mean>=3 and mean>width and min(delta('overall/'+v,ref) for v in RIVALS)>0):
            return False
    compare_to = ('tilted','joint') if key=='student' else ('tilted',)
    return (min(delta('overall',p) for p in compare_to)>0 and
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
            if family=='brawl':
                groups.append(f"brawl/kit{BRAWL.index(x['a_kit'])}")
            if family!='brawl':
                groups += ['overall','overall/'+rival]
            for label in groups:
                subsets.setdefault(label,[]).append((k,family))
    keys = played['founder'].keys()
    assert len(keys)==17856 and all(bucket.keys()==keys for bucket in played.values())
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
    result = dict(groups=report,passed={k:eligible(report,k) for k in CANDIDATES})
    for output,field in [('macro','minus_pp'),('late_macro','late_minus_pp')]:
        result[output] = {v:{a:report['overall' if v=='both' else 'overall/'+v][a][field]
                             for a in CANDIDATES} for v in ('both',*RIVALS)}
    return result


def compare(actual,expected):
    if isinstance(expected,dict):
        assert isinstance(actual,dict) and actual.keys()==expected.keys()
        for k,want in expected.items():
            compare(actual[k],want)
    elif isinstance(expected,list):
        assert type(actual) is list and len(actual)==len(expected)
        for x,y in zip(actual,expected,strict=True):
            compare(x,y)
    elif type(expected) is float:
        assert type(actual) in (float,int) and abs(actual-expected)<1e-10
    else:
        assert type(actual) is type(expected) and actual==expected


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
    return dict(pin=pin,receipt=receipt_hash,passed=result['passed'],macro=result['macro'])


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    print(json.dumps(verify(*sys.argv[1:]),indent=2,allow_nan=False))

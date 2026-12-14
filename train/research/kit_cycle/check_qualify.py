"""KQ01 independent CPU reconstruction. Only run against a sealed complete panel."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]/'native/artifacts/rl'
D = ROOT/'kq01'
T = '9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f'
P = '1b0b340e77afd8478181bc7573c139e73f33770a7b22f23481427f08846706e9'
KITS = {'roll': ([16,28,14], [3,2,10]), 'bow': ([4,37,26], [4,2,30])}
REFS = ('founder','joint','ordinary')
POOL = [x for x in range(2,39) if x not in (12,15)]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def exclusions():
    root = ROOT/'ks03'
    assert sha(root/'complete.json') == T
    assert sha(root/'plan.json') == json.loads((root/'complete.json').read_bytes())['allocation']
    rows = json.loads((root/'plan.json').read_bytes())['spec']['tables']['joint']
    return {tuple(sorted(row[3:])) for row in rows}


def fixtures(excluded):
    targets = {tuple(sorted(kit)) for kit,_ in KITS.values()}
    for index,family in enumerate((*KITS,'other')):
        for block in range(6):
            base = 622000000 + 1000*(6*index+block)
            maps = np.random.default_rng(base ^ 0x5a5a5a5a).permutation(124)
            rng = np.random.default_rng(base)

            def draw(banned):
                while True:
                    x = rng.choice(POOL,3).tolist()
                    if tuple(sorted(x)) not in banned:
                        return x

            rows = []
            for j,m in enumerate(maps.tolist()):
                if family in KITS:
                    kit,counter = KITS[family]
                    a = list(tuple(permutations(kit))[(m+block)%6])
                    b = counter if j<31 else draw(excluded)
                else:
                    a,b = draw(targets),draw(excluded)
                for side in (0,1):
                    rows.append(dict(seed_base=base,pair=j,seed=base+j,side=side,map=m,
                                     a_kit=a,kits=b+a if side else a+b))
            for model in (*REFS,family) if family in KITS else REFS:
                yield f'{family}_{block}_{model}',family,model,'founder' if block<3 else 'k2',rows


def validate(raw,scheduled,a,b,receipt):
    rows = list(map(json.loads,raw.splitlines()))
    for row,want in zip(rows,scheduled,strict=True):
        assert all(row[k]==v for k,v in dict(want,a=a,b=b).items())
        ticks = row['ticks']
        assert type(ticks) is int and 1<=ticks<=10800
        assert (ticks==10800)==(row['draw_kind']=='timeout')
        if row['outcome']=='draw':
            assert row['draw_kind'] in ('both-dead','neither-won','timeout')
        else:
            assert row['outcome'] in ('a','b') and row['draw_kind'] is None
        bot = row['behavior']
        for seat in 'ab':
            assert (ticks+3)//4==bot['decisions']==bot['free_'+seat]+bot['latched_'+seat]
    n = Counter(x['outcome'] for x in rows)
    assert receipt==dict(games=248,pairs=124,delay_a=0,delay_b=0,wins=n['a'],losses=n['b'],
                         draws=n['draw'],sha256=sha256(raw).hexdigest())
    return rows


def paired(ids,d):
    # Center at the game-weighted estimate before combining residuals within maps.
    # Some subgroups have no games on a given map, and others have several pairs.
    m = len(set(ids))
    residual = np.bincount(ids,weights=d-d.mean())
    return [d.mean(),1.96*np.linalg.norm(residual)*np.sqrt(m/(m-1))/len(d)]


def reconstruct(batches):
    # Use scenario identifiers, irrespective of batch or raw-row order.
    cells = defaultdict(lambda:defaultdict(dict))
    for family,model,rival,rows in batches:
        for row in rows:
            labels = [family,f'{family}/{rival}']
            if family in KITS:
                label = 'counter' if row['pair']<31 else 'random'
                labels.extend(('combined',f'{family}/{label}',family+'/'+str(row['a_kit'])))
            for group in labels:
                bucket = cells[group]['specialist' if model in KITS else model]
                key = row['seed'],row['side'],row['map'],tuple(row['kits']),rival
                assert key not in bucket
                bucket[key] = row
    result = {}
    for label,pilots in cells.items():
        keys = list(pilots['founder'])
        ids = [k[2] for k in keys]
        assert all(x.keys()==pilots['founder'].keys() for x in pilots.values())
        values = {p:np.array([{'a':100,'draw':50,'b':0}[x[k]['outcome']] for k in keys])
                  for p,x in pilots.items()}
        result[label] = group = {}
        for pilot,z in values.items():
            ticks = np.array([pilots[pilot][k]['ticks'] for k in keys])
            group[pilot] = dict(games=len(z),wins=int(sum(z==100)),draws=int(sum(z==50)),
                                losses=int(sum(z==0)),late=int(sum(ticks>=6960)),
                                timeouts=int(sum(ticks==10800)),score=float(z.sum()/(100*len(z))),
                                late_as_draw=float(np.where(ticks>=6960,50,z).sum()/(100*len(z))),
                                minus_pp={p:paired(ids,z-values[p]) for p in REFS})
    return result


def compare(report,expected):
    assert report.keys()==expected.keys()
    for group,players in expected.items():
        assert players.keys()==report[group].keys()
        for player,data in players.items():
            actual = report[group][player]
            assert actual.keys()==data.keys()
            for key in data.keys()-{'minus_pp'}:
                assert actual[key]==data[key]
            assert actual['minus_pp'].keys()==data['minus_pp'].keys()
            for ref in REFS:
                np.testing.assert_allclose(actual['minus_pp'][ref],data['minus_pp'][ref],atol=1e-10,rtol=0)


def nominate(report,family):
    # QUALIFY.md. Negative orders and late losses require a separate review.
    def delta(group,pilot,ref='founder'):
        return report[group][pilot]['minus_pp'][ref]
    pilot = 'specialist' if delta(family,'specialist','joint')[0]>0 else 'joint'
    mean,half = delta(family,pilot)
    if (mean>half and delta(family,pilot,'ordinary')[0]>0 and
            all(delta(family+'/'+label,pilot)[0]>0 for label in ('founder','k2','random'))):
        return pilot
    return None


def main(seal):
    assert __debug__ and sha(D/'receipt.json')==seal
    receipt = json.loads((D/'receipt.json').read_bytes())
    plan = json.loads((D/'plan.json').read_bytes())
    assert sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==receipt['pin']==P
    assert plan['ks']==T and set(plan['models'])==set(plan['paths'])=={*REFS,*KITS,'k2'}
    for key,path in plan['paths'].items():
        assert plan['models'][key]==[sha(Path(path+s)) for s in ('','.json')]
    assert len(receipt['parity'])==6 and {x[0] for x in plan['pilots']}==set(plan['models'])
    for (a,b,seed),item in zip(plan['pilots'],receipt['parity'],strict=True):
        steps = item['steps_per_seat']
        assert 2<=steps<=64 and item==dict(gate='strided-fp32-exact-v1',device='cuda',
            a=plan['models'][a],b=plan['models'][b],seed=seed,steps_per_seat=steps,rows=496*steps,max_abs=0.)
    assert len(receipt['games'])==66 and set(receipt['games'])=={p.stem for p in D.glob('*.jsonl')}
    batches = []
    for name,family,pilot,rival,rows in fixtures(exclusions()):
        raw = (D/(name+'.jsonl')).read_bytes()
        actual = validate(raw,rows,plan['paths'][pilot],plan['paths'][rival],receipt['games'][name])
        batches.append((family,pilot,rival,actual))
    assert len(batches)==66
    report = reconstruct(batches)
    compare(json.loads((D/'score.json').read_bytes()),report)
    print('Verified 16,368 assignments, clocks and outcomes, all cells and paired differences.')
    print('Review nominations', {f:nominate(report,f) for f in KITS})


if __name__=='__main__':
    main(sys.argv[1])

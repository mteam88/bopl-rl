"""Independent combo reconstruction. Invoke with the external complete.json seal and optional --mirrors."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import isclose,sqrt
import os
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'native/artifacts/rl/km01'
PIN = '55f9ec441c4e8ab776e7c5bef66470a37fb286ad55f243ba4a59b29cab8d38bf'
PLAN = 'e8e16f6badf413ce509e7282fa6fa32ab80dcc60c6c352e6bcc5578f1fc5ee63'
MIRROR_PIN = '5e53fcf710e02d873e0b3903d4c8d266236551be1cbd91724310cfe0e0a9359a'
MIRROR_PLAN = '3e818195b5028e61021fbb2bea30966709b0cd75081acdbde99cf4c9b3ace22f'
ROLES = ('student','ordinary')
RIVALS = ('dc','k2')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def collect(plan,receipts,kits,*,mirrors=False):
    folder = OUT.with_name('km02') if mirrors else OUT
    start = 630000000 if mirrors else 629000000
    played = defaultdict(dict)
    for worker,(name,key,rival,kw,task_hash) in enumerate(plan['tasks']):
        assert key==ROLES[worker%2] and rival==RIVALS[worker//2] and name==key+'_'+rival
        base = start+1000*(worker//2)
        assert kw['seed_base']==base and kw['pairs']==256 and kw['n_slots']==64
        assert kw['delay_a']==kw['delay_b']==0 and kw['max_ticks']==10800 and not kw['use_bf16']
        path = folder/(name+'.json')
        assert sha(path)==receipts[name]
        receipt = load(path)
        assert receipt['pin']==(MIRROR_PIN if mirrors else PIN)
        p = receipt['parity']
        n = p['steps_per_seat']
        assert 2<=n<=64 and p==dict(gate='strided-fp32-exact-v1',a=plan['models'][key],
            b=plan['models'][rival],steps_per_seat=n,rows=n*496,device='cpu',max_abs=0.,
            seed=start+500000+1000*worker)
        order = np.random.default_rng(base+100000).permutation(256).tolist()
        maps = np.random.default_rng(base^0x5a5a5a5a).permutation(124).tolist()
        raw = (folder/(name+'.jsonl')).read_bytes()
        lines = raw.splitlines()
        assert len(lines)==512
        native = sha256()
        outcomes = Counter()
        for index,line in enumerate(lines):
            row = json.loads(line)
            pair,seat = divmod(index,2)
            i,j = divmod(order[pair],16)
            x,y = kits[i],kits[i if mirrors else j]  # j indexes repetitions in KM02
            assert kw['a_kits'][pair]==x and kw['b_kits'][pair]==y
            level = maps[pair%124]
            assert (row['pair'],row['side'],row['map'],row['seed'],row['seed_base'])==(
                pair,seat,level,base+pair,base)
            assert row['a_kit']==x and row['kits']==(x+y if seat==0 else y+x)
            assert row['a']==plan['paths'][key] and row['b']==plan['paths'][rival]
            masks = [112,16 if rival=='k2' else 112]
            if seat:
                masks.reverse()
            native.update(struct.pack('<III7B9xii',base+pair,level,10800,seat,*row['kits'],*masks))
            t = row['ticks']
            assert 0<t<=10800 and (t+3)//4==row['behavior']['decisions']
            assert (row['draw_kind']=='timeout')==(t==10800)
            assert (row['outcome']=='draw')==(row['draw_kind'] is not None)
            points = {'a':2,'draw':1,'b':0}[row['outcome']]
            outcomes[points] += 1
            fixture = (rival,i,j,seat)
            assert fixture not in played[key]
            played[key][fixture] = (level,points,t)
        assert native.hexdigest()==task_hash
        assert receipt['record']==dict(sha256=sha256(raw).hexdigest(),games=512,pairs=256,delay_a=0,
                                       delay_b=0,wins=outcomes[2],losses=outcomes[0],draws=outcomes[1])
    assert played.keys()==set(ROLES) and played['student'].keys()==played['ordinary'].keys()
    assert len(played['student'])==1024
    return played


def estimate(played,fixtures):
    n = len(fixtures)
    groups = defaultdict(list)
    summary = dict(n=n)
    for k in fixtures:
        s,b = [played[who][k] for who in ROLES]
        assert s[0]==b[0]
        groups[s[0]].append((s,b))
    m = len(groups)
    summary['maps'] = m
    def point(row,late):
        return 1 if late and row[2]>=6960 else row[1]
    for key in ROLES:
        rows = [played[key][k] for k in fixtures]
        counts = Counter(x[1] for x in rows)
        summary[key] = dict(wld=[counts[i] for i in (2,0,1)],score=50*sum(x[1] for x in rows)/n,
                            late=sum(x[2]>=6960 for x in rows),timeouts=sum(x[2]==10800 for x in rows),
                            late_as_draw=50*sum(point(x,True) for x in rows)/n)
    for late,name in enumerate(('delta_pp','late_delta_pp')):
        totals = [(len(rows),sum(point(a,late)-point(b,late) for a,b in rows)) for rows in groups.values()]
        d = sum(z for _,z in totals)
        ss = sum((n*z-count*d)**2 for count,z in totals)
        summary[name] = [50*d/n,98*sqrt(ss*m/(m-1))/n**2]
    return summary


def compare(want,got):
    if isinstance(want,dict):
        assert want.keys()==got.keys()
        for name,v in want.items():
            compare(v,got[name])
    elif isinstance(want,list):
        for x,y in zip(want,got,strict=True):
            compare(x,y)
    elif isinstance(want,float):
        assert isclose(want,got,rel_tol=0,abs_tol=1e-10)
    else:
        assert want==got


def verify(seal,*,mirrors=False):
    folder = OUT.with_name('km02') if mirrors else OUT
    pin,plan_hash = (MIRROR_PIN,MIRROR_PLAN) if mirrors else (PIN,PLAN)
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    close = folder/'complete.json'
    assert sha(close)==seal and sha(folder/'plan.json')==plan_hash
    plan = load(folder/'plan.json')
    assert plan['study']==('KM02' if mirrors else 'KM01')
    if mirrors:
        assert sha(OUT/'complete.json')==plan['km01']=='e5cfded4c303d58a3eaf8d27780bcf52469e1e5dc680b532186f7617734a3334'
        assert sha(OUT/'plan.json')==PLAN
        discovery = load(OUT/'plan.json')
        for k in ('paths','models','kits','inputs'):
            assert plan[k]==discovery[k]
    receipt = load(close)
    assert sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==receipt['pin']==pin
    assert len(plan['tasks'])==len(receipt['receipts'])==4
    assert sha(folder/'score.json')==receipt['score']
    for group in ('sources','inputs'):
        assert all(sha(ROOT/f)==h for f,h in plan[group].items())
    for key,path in plan['paths'].items():
        assert [sha(Path(path+s)) for s in ('','.json')]==plan['models'][key]
    lines = (ROOT/'native/data/lineups-matthew.txt').read_text().splitlines()
    kits = [list(map(int,s.split()[0].split(','))) for s in lines if s and s[0].isdigit()]
    assert kits==plan['kits'] and len(kits)==16
    games = collect(plan,receipt['receipts'],kits,mirrors=mirrors)
    def cell(select):
        return estimate(games,[x for x in games['student'] if select(*x)])
    report = dict(all=cell(lambda *x:True),
                  focus=cell(lambda b,i,j,s:kits[i] in ([2,2,20],[2,26,3],[26,14,7])),
                  rivals={r:cell(lambda b,i,j,s:b==r) for r in RIVALS},
                  combos=[dict(kit=k,**cell(lambda b,i,j,s:kits[i]==k)) for k in kits])
    if mirrors:
        d,half = report['all']['delta_pp']
        report['deficit_repeated'] = d < -half and max(v['delta_pp'][0] for v in report['rivals'].values())<0
    else:
        report['mirrors'] = cell(lambda b,i,j,s:i==j)
    compare(report,load(folder/'score.json'))
    assert sha(close)==seal and sha(folder/'score.json')==receipt['score']
    return dict(seal=seal,score=receipt['score'],games=2048,overall=report['all'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    assert sys.argv[2:] in ([],['--mirrors'])
    print(json.dumps(verify(sys.argv[1],mirrors=len(sys.argv)==3),indent=2))

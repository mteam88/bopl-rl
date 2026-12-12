"""FE01: privileged first-vs-repeated intervention, T01 training maps only."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import sys
import tempfile
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tactical'))
import rescue as t
import score_t01 as score

np, x = t.np, t.x
pin, digest = x.x.pin, x.x.digest
OUT = t.ART/'first_effect01'
ARCHIVE = {'inputs.json': 'efbb88f2a558e5ccb8c02bde374ee943cae9b643fd463f5388b57485adef870d',
           'games.jsonl': '6dbcb11657af7d4dc2095c4f796312dd08194fc778b405d2641df4fec10f7a8d',
           'receipt.json': 'fb99d45232a0741b113bf76dcbeb26ba21bb2765b459f6ade830b9bf3c289c87'}
MAPS = np.random.default_rng(82481031).permutation(124).tolist()[:80]
CAP, SEED, DRAWS = 3600, 82641139, 20000


def guard():
    assert os.sched_getaffinity(0)=={6} and os.nice(0)==19 and len(os.listdir('/proc/self/task'))==1
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['BOPL_RL_FORM_BODY']=='0'
    assert all(os.environ[k+'_NUM_THREADS']=='1' for k in ('OPENBLAS','OMP','MKL','RAYON','NUMEXPR'))
    assert t.environment.selected_game().resolve()==t.Q32.resolve() and not OUT.is_symlink()
    for d in (t.ROOT, HERE.parent.parent, HERE.parent, HERE, t.HERE, t.OUT, OUT, t.ART,
              *(t.ART/k for k in ('menu00','horizon01','teacher_screen01','defense01','response01',
                                 'single01','mirror01','mirror01/panel','mature_duel01'))):
        assert not (d/'PAUSE').exists(), d
    assert shutil.disk_usage(t.ART).free > 28*2**30
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20


def plan(lib):
    parent = t.plan(lib)
    assert pin(parent)==ARCHIVE['inputs.json'], 'T01 build/input drift'
    code = {p.name:digest(p) for p in HERE.iterdir() if p.suffix in ('.py','.sh','.md')}
    return dict(archive=ARCHIVE, maps=MAPS, code=code, cpu=CAP, bootstrap=[SEED,DRAWS]), parent['fixtures']


def changes(r):
    return [v for v in r['losses'] if v[2]]


def paths(g):
    """Map each distinct missing continuation to the arms that require it."""
    a,b = changes(g['T']), changes(g['U'])
    assert bool(a)==bool(b)
    if not a:
        return []
    assert a[0][:2]==b[0][:2]
    if a[0]==b[0]:
        assert (len(a)>1)==(len(b)>1)
        if len(a)>1:
            assert a[1][:2]==b[1][:2]
            return ['TU']
        return []
    return [k for k in 'TU' if len(changes(g[k]))>1]


def archive(fs):
    # Check the entire sealed byte stream, then decode only training-map lines.
    for name in ('receipt.json','inputs.json'):
        assert digest(t.OUT/name)==ARCHIVE[name]
    raw = (t.OUT/'games.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==ARCHIVE['games.jsonl']
    lines = raw.splitlines()
    assert len(lines)==2*len(fs)==1984
    rows, controls = {}, {}
    for i,line in enumerate(lines):
        f,side = fs[i//2],i%2
        if f['level'] not in MAPS:
            continue
        g = json.loads(line)
        score.validate_group(g,f,side)
        rows[i] = g
        for arm in 'TU':
            n = len(changes(g[arm]))
            if n<=1:
                controls.setdefault((f['track'],side,arm,n),i)
    assert len(controls)==16 and len(rows)==1280
    assert Counter((fs[i//2]['level'],fs[i//2]['track'],i%2) for i in rows)=={
        (m,k,s):4 for m in MAPS for k in ('generalist','stress') for s in (0,1)}
    assert sum('T' in p for g in rows.values() for p in paths(g))==298
    assert sum(len(paths(g)) for g in rows.values())==381
    return rows, {(i,a) for (_,_,a,_),i in controls.items()}


def once():
    used = False
    def choose(scores,arm,draw):
        nonlocal used
        if used:
            return 0
        j = score.pick(scores,arm,draw)
        used = bool(j)
        return j
    return choose


def play(bundle,f,side,arm,first=False):
    # Use the pinned T01 loop, observe the reacting opponent before each step.
    game, step = x.game, x.step
    other = x.Proxy(bundle[0][f['opponent']]).outputs()
    rng = x.stream(f,side,1)
    roots = []
    @contextmanager
    def watch(*args):
        nonlocal rival
        with game(*args) as live:
            rival = live[1]
            yield live
    rival = None
    def audit(env,actions,history):
        nonlocal rng
        if len(roots)%64==0:
            guard()
        assert not x.LIB.x01_snapshot(rival.ptr,1-side,*other)
        expected,rng = bundle[2].raw(other[0],env.mask[1-side],rng)
        assert np.array_equal(expected,actions[1-side]) and np.isfinite(other[1]).all()
        h = hashlib.sha256(rng.to_bytes(8,'little'))
        for v in (env.rows,env.mask,other[0],other[1]):
            h.update(np.ascontiguousarray(v))
        roots.append(h.digest())
        step(env,actions,history)
    with patch.object(x,'game',watch), patch.object(x,'step',audit), patch.object(t,'pick',once() if first else score.pick):
        r,trace,_ = t.play(bundle,f,side,arm)
    assert len(roots)==len(trace)==r['decisions'] and trace[-1][5].hex()==r['history']
    assert [i for i,v in enumerate(trace) if v[0]!=v[4]]==[n for n,_,_ in changes(r)]
    return r,[(*v,root) for v,root in zip(trace,roots)]


def proof(f,side,orig,raw,n):
    """Identical through both actors' advances; first different execution exactly n."""
    assert 0<=n<min(len(orig),len(raw)) and orig[:n]==raw[:n]
    a,b = orig[n],raw[n]
    assert a[:4]==b[:4] and a[6]==b[6] and a[4]!=b[4]==b[0]
    h = hashlib.sha256(pin([f,side,n]).encode())
    for i,(sample,rng,state,rival,chosen,history,root) in enumerate(orig[:n+1]):
        h.update(sample+rng.to_bytes(8,'little')+state+rival+root)
        if i<n:
            h.update(chosen+history)
    return h.hexdigest()


def validate_first(r,arm,f,side):
    # T01's validator expects unlimited picks. Validate the same logged roots
    # against its schema, and separately enforce the one-commit restriction.
    tape = score.tape(f['policy'],side)
    projected = [[n,s,score.pick(s,arm,tape[n])] for n,s,_ in r['losses']]
    score.validate(dict(r,losses=projected),arm,f,side)
    assert changes(r)==[v for v in projected if v[2]][:1]


def compare(g,arm,r):
    first,second = changes(g[arm])[:2]
    n = second[0]
    assert changes(r)==[first] and r['decisions']>n
    expected = [v for v in g[arm]['losses'] if v[0]<n]+[[n,second[1],0]]
    assert [v for v in r['losses'] if v[0]<=n]==expected


def collect(bundle,f,side,g,control):
    todo = paths(g)
    arms = ''.join(todo)+control
    if not arms:
        return None
    def reproduce(a):
        r,tr = play(bundle,f,side,a)
        assert r==g[a], 'archived leg did not reproduce'
        return tr
    raw = reproduce('R')
    traces = {a:reproduce(a) for a in arms}
    root = None
    for a,tr in traces.items():
        if not changes(g[a]):
            assert tr==raw
            continue
        n = changes(g[a])[0][0]
        h = proof(f,side,tr,raw,n)
        assert root in (None,h)
        root = h
    for a in control:
        r,tr = play(bundle,f,side,a,True)
        assert r==g[a] and tr==traces[a]
    missing = {}
    for p in todo:
        r,tr = play(bundle,f,side,p[0],True)
        hashes = set()
        for a in p:
            first,second = changes(g[a])[:2]
            assert proof(f,side,tr,raw,first[0])==root
            hashes.add(proof(f,side,traces[a],tr,second[0]))
        assert len(hashes)==1
        missing[p] = dict(row=r,second=hashes.pop())
    return dict(root=root,control=control,missing=missing)


def expand(f,side,g,control,item):
    todo = paths(g)
    if not todo and not control:
        assert item is None
        return dict(g,T1=g['T'],U1=g['U'])
    assert set(item)=={'root','control','missing'} and item['control']==control
    assert set(item['missing'])==set(todo)
    if changes(g['T']):
        assert re.fullmatch('[0-9a-f]{64}',item['root'])
    else:
        assert item['root'] is None
    result = dict(g,T1=g['T'],U1=g['U'])
    for p,v in item['missing'].items():
        assert set(v)=={'row','second'} and re.fullmatch('[0-9a-f]{64}',v['second'])
        for a in p:
            validate_first(v['row'],a,f,side)
            compare(g,a,v['row'])
            result[a+'1'] = v['row']
    return result


def smoke(bundle):
    t.smoke(bundle)
    # Extra off-schedule closures exercise actual first-only branching, not scores.
    for j in range(12):
        f = dict(seed=t.BASE-741-j, policy=8325237+j, level=MAPS[j], mine=[4,2,14],
                 theirs=x.x.s.KITS['close-brawl'][0], opponent='close-brawl')
        side = j%2
        g = {a:play(bundle,f,side,a)[0] for a in t.ARMS}
        score.validate_group(g,f,side)
        if paths(g):
            control = ''.join(a for a in 'TU' if len(changes(g[a]))<=1)
            expand(f,side,g,control,collect(bundle,f,side,g,control))
            print('off-panel prefix and continuation checks passed')
            return
    raise AssertionError('no repeated-switch smoke case')


def analyze(fs,rows):
    """All paired contrasts are integer half-points until final division."""
    assert len(rows)==1280
    ids = list(rows)
    levels = np.array([MAPS.index(fs[i//2]['level']) for i in ids])
    counts = np.random.default_rng(SEED).multinomial(80,[1/80]*80,size=DRAWS)
    report,metrics = {},{}
    for arm in ('R','T','T1','U','U1'):
        legs = [rows[i][arm] for i in ids]
        pts = np.array([int(2*score.points(r)) for r in legs])
        ticks = np.array([r['ticks'] for r in legs])
        sd = np.array([bool(r['sd']) for r in legs])
        late = ticks>=6960
        timeout = ticks==10800
        metrics[arm] = np.stack((pts,np.where(late,1,pts),np.where(sd,1,pts),2*timeout),axis=1)
        report[arm] = dict(wld=[int(sum(pts==v)) for v in (2,0,1)],score=float(pts.mean()/2),
                           ticks=float(ticks.mean()),timeout=int(sum(timeout)),sd=int(sum(sd)),late=int(sum(late)),
                           overflow_games=sum(r['overflow']>0 for r in legs),switches=sum(len(changes(r)) for r in legs))
    diffs = {a+'-'+b:metrics[a]-metrics[b] for a,b in [('T','R'),('T1','R'),('T','T1'),('U','R'),
                                                        ('U1','R'),('U','U1'),('T','U'),('T1','U1')]}
    diffs['repeat_ranking'] = diffs['T-T1']-diffs['U-U1']
    diffs['first_minus_repeat_lift'] = diffs['T1-R']-diffs['T-T1']
    diffs['first_minus_repeat_ranking'] = diffs['T1-U1']-diffs['repeat_ranking']
    for a in 'TU':
        assert np.array_equal(diffs[a+'-R'],diffs[a+'1-R']+diffs[a+'-'+a+'1'])
    assert np.array_equal(diffs['T-U'],diffs['T1-U1']+diffs['repeat_ranking'])
    effects = {}
    for k,d in diffs.items():
        assert np.all(np.bincount(levels)==16)
        totals = np.zeros((80,4),dtype=np.int64)
        np.add.at(totals,levels,d)
        ci = np.quantile(counts@totals/(2*len(ids)),[.025,.975],axis=0)
        e = {label:dict(delta=float(d[:,j].mean()/2),ci95=ci[:,j].tolist())
             for j,label in enumerate(('score','late_draw','sd_draw','timeout'))}
        for split in ('generalist','stress',0,1):
            mask = [i%2==split if type(split) is int else fs[i//2]['track']==split for i in ids]
            assert sum(mask)==640
            e[str(split)] = float(d[mask,0].mean()/2)
        effects[k] = e
    return dict(n=len(ids),arms=report,effects=effects,windows=windows(rows))


def windows(rows):
    tally = {a:dict(roots=0,raw=0,losses=0,averted=0,induced=0) for a in ('T','T1','U','U1')}
    for g in rows.values():
        if not changes(g['T']):
            continue
        tick = 4*changes(g['T'])[0][0]
        def lost(r):
            assert tick<r['ticks']
            return r['ticks']<=tick+24 and score.points(r)==0
        raw = lost(g['R'])
        for a,d in tally.items():
            actual = lost(g[a])
            d['roots'] += 1
            d['raw'] += raw
            d['losses'] += actual
            d['averted'] += raw and not actual
            d['induced'] += actual and not raw
    return tally


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('lib',type=Path)
    parser.add_argument('mode',choices=('test','check','smoke','run','verify'))
    parser.add_argument('--pin')
    parser.add_argument('--seal')
    args = parser.parse_args()
    budget = CAP if args.mode=='run' else 240
    resource.setrlimit(resource.RLIMIT_CPU,(budget,budget))
    signal.alarm(2*budget)
    with tempfile.TemporaryDirectory() as tmp, open(__file__) as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        t.environment.configure(Path(tmp),t.Q32)
        t.guard = guard
        guard()
        if args.mode=='test':
            import unittest
            unittest.main(module='test_fe01',argv=['test_fe01','-v'])
        data,fs = plan(args.lib)
        if args.mode=='check':
            print(pin(data))
            return
        if args.mode!='smoke':
            assert args.pin==pin(data), 'need exact frozen FE01 pin'
        ledger, seal = OUT/'games.jsonl', OUT/'receipt.json'
        if args.mode=='verify':
            assert args.seal and digest(seal)==args.seal
            receipt = json.loads(seal.read_bytes())
            assert receipt['pin']==digest(OUT/'inputs.json')==args.pin and 0<receipt['cpu']<CAP
            raw = ledger.read_bytes()
            assert receipt['games']==hashlib.sha256(raw).hexdigest()
            rows,controls = archive(fs)
            for (i,g),line in zip(rows.items(),raw.splitlines(),strict=True):
                j,item = json.loads(line)
                assert j==i
                control = ''.join(a for a in 'TU' if (i,a) in controls)
                rows[i] = expand(fs[i//2],i%2,g,control,item)
            assert plan(args.lib)==(data,fs)
            guard()
            print(json.dumps(analyze(fs,rows),allow_nan=False,sort_keys=True,indent=2))
            return
        assert args.mode=='smoke' or not OUT.exists()
        models = {k:x.r01.load(p,library=str(t.LIB))[0] for k,p in x.x.s.MODELS.items()}
        for m in models.values():
            assert x.r01.writer_ablation(m)==112 and m.aim_ar and m.aim_fourier==4 and not m.actflags
        os.environ['BOPL_RL_FORM_BODY'] = '0'
        guard()
        bundle = models, x.Proxy(models['candidate']), x.Menu(x.LIB), t.Forecast(args.lib)
        smoke(bundle)
        if args.mode=='smoke':
            return
        rows,controls = archive(fs)
        OUT.mkdir()
        with patch.object(t,'OUT',OUT):
            t.save('inputs.json',data)
        with ledger.open('x') as w:
            for count,(i,g) in enumerate(rows.items(),1):
                f,side = fs[i//2],i%2
                control = ''.join(a for a in 'TU' if (i,a) in controls)
                item = collect(bundle,f,side,g,control)
                expand(f,side,g,control,item)
                print(json.dumps([i,item],allow_nan=False,separators=(',',':')),file=w)
                if count%128==0:
                    print('FE01',count,'/ 1280; CPU s',round(time.process_time(),2))
            w.flush()
            os.fsync(w.fileno())
        guard()
        assert plan(args.lib)==(data,fs) and digest(OUT/'inputs.json')==args.pin
        assert all(digest(t.OUT/k)==v for k,v in ARCHIVE.items())
        with patch.object(t,'OUT',OUT):
            t.save('receipt.json',dict(pin=args.pin,games=digest(ledger),cpu=time.process_time()))
        print('seal',digest(seal))


if __name__=='__main__':
    main()

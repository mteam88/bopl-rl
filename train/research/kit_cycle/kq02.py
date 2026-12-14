"""KQ02. Cross slot order within each map, seed, defender and rival."""
from collections import Counter, defaultdict
from itertools import permutations
import os
from pathlib import Path
from statistics import stdev
import sys
from unittest.mock import patch

import long_run as ks
import screen as s
from screen import A, digest, gate, gpu, h, need, p, r

HERE = Path(__file__).resolve().parent
OUT = A/'kq02'
TRAIN = '4b0da1f4e5e1bc5babaf5e578fb270a43507938a022d26719b6fe014b94ecbc9'
ALLOCATION = 'a52592d7a971ff89e2f3d13cffbae6d0832b64542dfa497d5212fe732ee88834'
SCHEDULE = 'c76ffdfc3bb652a1bd7a165e4d1d75a51c75695c22c7642734071e78b1a5a5ac'
BASE = 624000000
TARGETS = ('roll','bow')
SHARED = ('founder','ordinary','joint','tilted')
RIVALS = {
    'dc': ['591ea901d70bfb0120737d22cdd45093d7754329a025a390cba006b01bc0b7f8',
           'b7011cef9ce4b043cdc323db4225f2dd0553f3876fa1ed461e7409233a40f6c3'],
    'r2': ['73df1a5a270786d78d347422422810e4a14ba41f5f55d506e2a1c6587599c900',
           '9d08b4ba566df96ee0207ecf66298d34833f4467d2f075e47070e12345403e3f'],
}


def scenarios():
    excluded = {tuple(sorted(row[3:])) for row in ks.rows(dict(name='joint'))}
    learned = {tuple(sorted(x)) for x,_ in ks.o.k.FILM}
    for i,family in enumerate((*TARGETS,'other')):
        target = family in TARGETS
        pilots = SHARED+(family,) if target else SHARED
        if target:
            kit,counter = ks.o.k.FILM[i]
            strata = h.np.random.default_rng(BASE+100000+i).permutation(124).reshape(4,31)
        for block in range(4 if target else 8):
            seed = BASE+1000*(10*i+block)
            rival = tuple(RIVALS)[block%2]
            rng = h.np.random.default_rng(seed)

            def draw(banned):
                while True:
                    x = rng.choice(p.teacher.POOL,3).tolist()
                    if tuple(sorted(x)) not in banned:
                        return x

            kw = dict(h.settings('random',seed),pairs=124,n_slots=248,swap_kits=False)
            if target:
                maps = set(strata[block])
                right = [counter if row['map'] in maps else draw(excluded) for row in h.schedule(kw)[::2]]
                orders = [[list(order)]*124 for order in permutations(kit)]
            else:
                left,right = zip(*[(draw(learned),draw(excluded)) for _ in range(124)],strict=True)
                orders,right = [list(left)],list(right)
            for index,left in enumerate(orders):
                opts = dict(kw,a_kits=left,b_kits=right)
                for pilot in pilots:
                    yield f'{family}_{block}_{index}_{pilot}',family,pilot,rival,opts


def design():
    tasks = []
    for name,family,pilot,rival,kw in scenarios():
        def role(key):
            return dict(kind='model',ablate=s.BITS.get(key,112),actflags=0)
        _,table = gpu.build_schedule(pa=role(pilot),pb=role(rival),**{k:v for k,v in kw.items()
            if k not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,family,pilot,rival,kw,r.sha256(bytes(table)).hexdigest()])
    need(len(tasks)==len({x[0] for x in tasks})==272,'batch count')
    need(digest(tasks)==SCHEDULE,'schedule drift')
    return tasks


def paths(seal):
    root = ks.OUT
    need(h.sha(root/'complete.json')==seal,'training closure')
    done = h.read(root/'complete.json')
    need(done['allocation']==ALLOCATION==h.sha(root/'plan.json') and
         h.read(root/'plan.json')['pin']==TRAIN and set(done['records'])==set(ks.ARMS),'allocation')
    actors = dict(founder=ks.o.PARENT,dc=A/'dc01/broad_12881/train/checkpoints/policy-491520000.bin',
                  r2=h.OPP['r2'])
    need(h.identify(actors['founder'])==list(ks.o.IDENTITY.values()),'founder')
    for name,identity in RIVALS.items():
        need(h.identify(actors[name])==identity,'rival '+name)
    for name,updates in ks.ARMS.items():
        path = root/name/'receipt.json'
        need(h.sha(path)==done['records'][name],'training receipt')
        rec = h.read(path)
        endpoint = root/name/'train/checkpoints'/f'policy-{updates*49152:09d}.bin'
        need(rec['pin']==TRAIN and rec['seed']==ks.SEED and rec['updates']==updates and
             rec['learner_steps']==updates*24576 and rec['initial']['sha256']==ks.o.IDENTITY['sha256']
             and rec['path']==str(endpoint) and
             h.identify(endpoint)==[rec['endpoint'][k] for k in ('sha256','metadata_sha256')],'endpoint '+name)
        actors[name] = endpoint
    return actors


def freeze(seal,training):
    need(training==TRAIN,'training')
    models = paths(seal)
    files = [HERE/'KQ02.md',HERE/'LONG.md',Path(__file__),
             HERE/'check_kq02.py',HERE/'check_qualify.py',HERE/'kq02_effects.py',
             *(Path(m.__file__) for m in (ks,ks.o,ks.o.t,ks.o.k,s,s.b,s.m,p.rsp)),
             h.ROOT/'train/research/transfer_panel/fixture.py',
             *(h.ROOT/'eval'/f for f in ('map_catalogue.py','map_set.py','evaluation_protocol.py'))]
    identities = {k:h.identify(v) for k,v in models.items()}
    need(len({x[0] for x in identities.values()})==8,'duplicate actors')
    return dict(ks=seal,kc=training,tasks=design(),models=identities,paths={k:str(v) for k,v in models.items()},
                env=r.environment(OUT),inputs=r.inputs(),numpy=h.np.__version__,torch=str(r.torch.__version__),
                pilots=[[k,'founder',BASE+500000+i*1000] for i,k in enumerate(models)],
                files={str(f.resolve().relative_to(h.ROOT)):h.sha(f) for f in files})


def labels(family,rival,row):
    yield family
    yield f'{family}/{rival}'
    yield f"{family}/seat{row['side']}"
    if family in TARGETS:
        yield 'combined'
        kit,counter = ks.o.k.FILM[TARGETS.index(family)]
        order = tuple(permutations(kit)).index(tuple(row['a_kit']))
        yield f'{family}/order{order}'
        defender = row['kits'][:3] if row['side'] else row['kits'][3:]
        yield family+('/counter' if defender==counter else '/random')


def summaries(cell):
    # Every stratum includes the same number of games on every map. Preserve
    # all within-map dependence, including reuse of the world across orders.
    totals = {}
    by_map = {}
    anchor = cell['founder']
    for pilot,rows in cell.items():
        early,late = Counter(),Counter()
        points = [[] for _ in range(124)]
        recoded = [[] for _ in range(124)]
        for x,y in zip(rows,anchor,strict=True):
            need(all(x[k]==y[k] for k in ('seed','map','kits','side','b')),'unmatched start')
            value = p.teacher.POINTS[x['outcome']]
            if x['ticks']<=600:
                early[x['outcome']] += 1
            if x['ticks']>=6960:
                late[x['outcome']] += 1
            points[x['map']].append(value)
            recoded[x['map']].append(.5 if x['ticks']>=6960 else value)
        need({len(m) for m in points}=={len(rows)//124} and len(rows)>=124,'map imbalance')
        by_map[pilot] = [list(map(sum,v)) for v in (points,recoded)]
        totals[pilot] = dict(p.teacher.summarize(rows),early_wins=early['a'],early_losses=early['b'],
                             early_draws=early['draw'],late_wins=late['a'],late_losses=late['b'],
                             late_draws=late['draw'])
    for key,maps in by_map.items():
        for i,field in enumerate(('minus_pp','late_minus_pp')):
            diffs = totals[key][field] = {}
            for ref in SHARED:
                # Keep half-points exact through the sum. A tie must fail a strict gate.
                d = [x-y for x,y in zip(maps[i],by_map[ref][i],strict=True)]
                n = len(anchor)
                diffs[ref] = [100*sum(d)/n,196*stdev(d)*124**.5/n]
    return totals


def nominate(groups,family):
    # Ties go to joint, then tilted. Do not fall through to a lower scorer.
    candidates = ('joint','tilted','specialist')
    pilot = max(candidates,key=lambda k:groups[family][k]['score'])
    stats = groups[family][pilot]
    delta,half = stats['minus_pp']['founder']
    def vs_founder(label):
        return groups[family+'/'+label][pilot]['minus_pp']['founder'][0]
    if (delta>half and stats['minus_pp']['ordinary'][0]>=3 and
            min(vs_founder(k) for k in (*RIVALS,'seat0','seat1','random'))>0 and
            stats['late_minus_pp']['founder'][0]>0 and
            min(vs_founder(f'order{i}') for i in range(6))>=-5):
        return pilot
    return None


def score(batches):
    cells = defaultdict(lambda:defaultdict(list))
    for family,pilot,rival,rows in batches:
        for row in rows:
            for label in labels(family,rival,row):
                cells[label]['specialist' if pilot in TARGETS else pilot].append(row)
    groups = {label:summaries(cell) for label,cell in cells.items()}
    need(len(groups)==32 and groups['combined']['specialist']['games']==11904 and
         groups['other']['founder']['games']==1984,'panel coverage')
    for family in TARGETS:
        need(groups[family]['specialist']['games']==5952 and
             groups[family+'/counter']['specialist']['games']==1488,'family coverage')
    return dict(groups=groups,nominations={f:nominate(groups,f) for f in TARGETS})


def read(plan):
    need(plan==h.read(OUT/'plan.json')==freeze(plan['ks'],plan['kc']),'plan drift')
    receipt = h.read(OUT/'receipt.json')
    need(receipt['pin']==digest(plan),'pin')
    for (a,b,seed),item in zip(plan['pilots'],receipt['parity'],strict=True):
        gate.validate(item,plan['models'][a],plan['models'][b],seed)
    models = paths(plan['ks'])
    batches,hashes = [],{}
    for name,family,pilot,rival,kw in scenarios():
        raw = (OUT/(name+'.jsonl')).read_bytes()
        rows = p.validated(raw,models[pilot],models[rival],kw)
        for row in rows:
            behavior = row['behavior']
            n = (row['ticks']+3)//4
            need(all(type(behavior[k]) is int and behavior[k]>=0
                     for k in ('decisions','free_a','latched_a','free_b','latched_b'))
                 and n==behavior['decisions']==behavior['free_a']+behavior['latched_a']
                 ==behavior['free_b']+behavior['latched_b'],'clock')
        hashes[name] = p.teacher.receipt(raw,rows)
        batches.append((family,pilot,rival,rows))
    need(len(batches)==len(hashes)==272 and hashes==receipt['games'] and
         set(hashes)=={x.stem for x in OUT.glob('*.jsonl')},'batch set')
    return score(batches)


def launch(plan):
    guard = r.guard
    def checked(out):
        need(not (HERE/'PAUSE').exists(),'kit cycle paused')
        guard(out)
    with patch.object(r,'guard',checked),patch.multiple(
            s,OUT=OUT,paths=paths,scenarios=scenarios,freeze=freeze,read=read):
        need(s.launch.__globals__['read'] is read and s.freeze is freeze,'bindings')
        s.launch(plan)


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==A/'venv','python')
    need(not any(k.startswith('BOPL') for k in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','env')
    need(args and os.environ.get('CUDA_VISIBLE_DEVICES')==('0' if args[0]=='launch' else ''),'device')
    if args==['design']:
        print(digest(design()))
        return
    need(len(args)>=2 and args[0] in ('check','launch','verify'),'mode')
    plan = freeze(args[1],TRAIN)
    pin = digest(plan)
    if args==['check',plan['ks']]:
        for k,path in paths(plan['ks']).items():
            s.load(k,path,'cpu')
        print(pin)
    elif args==['launch',plan['ks'],pin]:
        launch(plan)
    else:
        need(len(args)==4 and args[:3]==['verify',plan['ks'],pin] and
             args[3]==h.sha(OUT/'receipt.json'),'seal')
        need(read(plan)==h.read(OUT/'score.json'),'score')
        need(args[3]==h.sha(OUT/'receipt.json'),'seal drift')
        print(h.sha(OUT/'score.json'))


if __name__=='__main__':
    main(sys.argv[1:])

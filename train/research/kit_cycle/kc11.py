"""KC11. Conditional teacher qualification and direct mixed-policy screen after KS06."""
from itertools import permutations
import os
from pathlib import Path
import sys
from unittest.mock import patch

import kc10 as prior
import kq02
from kc10 import h, r, p, gpu, gate, need, digest, A, s, HERE
import kc11_score as scoring

OUT = A/'kc11'
CONTROL = A/'kc11-controls'
BASE = 632000000
KS = A/'ks06'
TRAIN = '7ac46485c935109f9f47f3b0688b54b8331dcef857e9840ef79629653b3cc6c4'
ALLOCATION = '44ce740bb23b880abb5dae3d1ee36eb9abf3b22955d8ddeff07dbda35895d9be'
KC10 = '46216468be73505913f8a75c2c16757ecac95a77154e8c8bc24edc7974b3c792'
PILOTS = scoring.PILOTS
RIVALS = scoring.RIVALS
UPDATES = dict(mixed=20000,ordinary=20000,roll=10000,bow=10000)
BLENDS = dict(blend=('founder','mixed'),pair=('roll','bow'))
SCHEDULE = 'a243ace421c6c5dcb611990726d13ba5273df9a630fc71fddf249b411fd7099c'


def training(seal):
    need(len(seal)==64 and h.sha(KS/'complete.json')==seal,'KS06 seal')
    done = h.read(KS/'complete.json')
    need(h.sha(KS/'plan.json')==done['allocation']==ALLOCATION and
         done['records'].keys()==UPDATES.keys(),'allocation')
    plan = h.read(KS/'plan.json')
    spec = plan['spec']
    need(r.sha256(p.teacher.canonical(spec)+b'\n').hexdigest()==plan['pin']==TRAIN and
         spec['protocol']=='KS06','KS06 pin')
    return spec,done['records']


def scenarios():
    # Materialize KC10's base assignments before restoring its module globals.
    # That generator reads only closed KS05 tables and KS04 source.
    with patch.multiple(prior,BASE=BASE,PILOTS=('founder',),RIVALS=RIVALS,scoring=scoring):
        base = list(prior.scenarios())
    for name,family,_,rival,kw in base:
        _,block,j,_ = name.split('_')
        if family=='brawl':
            orders = enumerate(zip(*(permutations(x) for x in kw['a_kits']),strict=True))
        else:
            orders = [(j,kw['a_kits'])]
        for order,kits in orders:
            opts = dict(kw,a_kits=list(map(list,kits)))
            for pilot in PILOTS:
                yield f'{family}_{block}_{order}_{pilot}',family,pilot,rival,opts


def design():
    tasks = []
    for name,family,actor,rival,kw in scenarios():
        def role(key):
            return dict(kind='model',ablate=s.BITS.get(key,112),actflags=0)
        _,table = gpu.build_schedule(pa=role(actor),pb=role(rival),**{key:v for key,v in kw.items()
            if key not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,family,actor,rival,kw,r.sha256(bytes(table)).hexdigest()])
    need(len(tasks)==len({x[0] for x in tasks})==1120,'coverage')
    return tasks


def participants(seal):
    spec,records = training(seal)
    old = h.read(prior.OUT/'plan.json')
    need(digest(old)==KC10 and h.sha(prior.OUT/'receipt.json')==spec['proof']['kc10'] and
         h.sha(prior.OUT/'score.json')==spec['score'],'prior panel')
    models = dict(dc=A/'dc01/broad_12881/train/checkpoints/policy-491520000.bin',r2=h.OPP['r2'])
    for name in RIVALS:
        need(h.identify(models[name])==kq02.RIVALS[name],'rival')
    for key in ('founder','kc05','student','prior'):
        name = 'mixed' if key=='prior' else key
        models[key] = Path(old['paths'][name])
        need(h.identify(models[key])==old['models'][name],'prior identity')
    for key,updates in UPDATES.items():
        path = KS/key/'receipt.json'
        need(h.sha(path)==records[key],'receipt')
        rec = h.read(path)
        steps = updates*24576
        model = KS/key/f'train/checkpoints/policy-{2*steps}.bin'
        need(rec['path']==str(model) and rec['pin']==TRAIN and rec['learner_steps']==steps and
             rec['seed']==141619 and rec['updates']==updates and
             rec['initial']['sha256']==old['models']['founder'][0] and
             h.identify(model)==[rec['endpoint'][k] for k in ('sha256','metadata_sha256')],'endpoint')
        models[key] = model
    return old,models


def midpoint(models,pair):
    return prior.midpoint({'founder':models[pair[0]],'donor':models[pair[1]]},'donor')


def method(pair):
    return 'KC11 '+' and '.join(pair)


def controls(seal):
    # Only this CPU command writes derived controls. The panel rechecks both byte streams.
    _,models = participants(seal)
    ref = s.load('founder',models['founder'],'cpu')['actor'].policy
    CONTROL.mkdir(mode=0o700)
    for key,arm in BLENDS.items():
        flat = r.torch.from_numpy(midpoint(models,arm))
        policy = r.d.v4.PolicyV4(flat,512,1,4,1,**ref.shape)
        with patch.object(r,'load',lambda path:s.load(key,path,'cpu')):
            r.save(CONTROL/(key+'.bin'),policy,0,seal,method(arm))
    print({key:h.identify(path) for key,path in paths(seal).items() if key in BLENDS})


def paths(seal):
    _,models = participants(seal)
    for key,arm in BLENDS.items():
        path = CONTROL/(key+'.bin')
        need(midpoint(models,arm).tobytes()==path.read_bytes(),'midpoint')
        meta = h.read(path.with_suffix('.bin.json'))
        need(meta['config']['study']==seal and meta['config']['algorithm']==method(arm) and
             meta['learner_steps']==0 and meta['step']==0,'control')
        h.identify(path)
        models[key] = path
    return {k:models[k] for k in PILOTS+RIVALS}


def freeze(seal,training_pin):
    need(training_pin==TRAIN,'training pin')
    old,_ = participants(seal)
    tasks = design()
    need(digest(tasks)==SCHEDULE,'schedule drift')
    models = paths(seal)
    ids = {name:h.identify(v) for name,v in models.items()}
    need(len({x[0] for x in ids.values()})==12,'distinct actors')
    files = dict(old['files'])
    for name,sha in training(seal)[0]['sources'].items():
        need(files.setdefault(name,sha)==sha,'upstream disagreement')
    for name in ('KC11.md','kc11.py','kc11_score.py','check_kc11.py','check_kc11_fixtures.py',
                 'check_kc11_score.py','test_kc11.py','test_kc11_score.py','test_kc11_fixtures.py',
                 'test_check_kc11_score.py','kc11_slots.py','test_kc11_slots.py'):
        path = HERE/name
        files[str(path.relative_to(h.ROOT))] = h.sha(path)
    need(all(h.sha(h.ROOT/name)==sha for name,sha in files.items()) and
         old['inputs']==r.inputs(),'source drift')
    return dict(study='KC11',ks=seal,kc=training_pin,kc10=KC10,tasks=tasks,models=ids,
                paths={key:str(v) for key,v in models.items()},files=files,inputs=r.inputs(),
                env=r.environment(OUT),numpy=h.np.__version__,torch=str(r.torch.__version__),
                pilots=[[name,'founder',BASE+500000+1000*i] for i,name in enumerate(models)])


def read(plan):
    need(plan==h.read(OUT/'plan.json')==freeze(plan['ks'],plan['kc']),'plan drift')
    receipt = h.read(OUT/'receipt.json')
    need(receipt['pin']==digest(plan),'pin')
    for (a,b,seed),item in zip(plan['pilots'],receipt['parity'],strict=True):
        gate.validate(item,plan['models'][a],plan['models'][b],seed)
    models = paths(plan['ks'])
    hashes = {}
    def batches():
        for name,family,pilot,rival,kw in scenarios():
            raw = (OUT/(name+'.jsonl')).read_bytes()
            rows = p.validated(raw,models[pilot],models[rival],kw)
            for row in rows:
                v = row['behavior']
                need(all(type(v[key]) is int and v[key]>=0 for key in
                         ('decisions','free_a','latched_a','free_b','latched_b')) and
                     (row['ticks']+3)//4==v['decisions']==v['free_a']+v['latched_a']
                     ==v['free_b']+v['latched_b'],'clock')
            hashes[name] = p.teacher.receipt(raw,rows)
            yield family,pilot,rival,rows
    result = scoring.score(batches())
    need(len(hashes)==1120 and hashes==receipt['games'] and
         set(hashes)=={x.stem for x in OUT.glob('*.jsonl')},'batch set')
    return result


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
    need(not any(x.startswith('BOPL') for x in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','env')
    need(args and os.environ.get('CUDA_VISIBLE_DEVICES')==('0' if args[0]=='launch' else ''),'device')
    need(all(not (d/'PAUSE').exists() for d in (h.ROOT,h.ROOT/'train',HERE.parent,HERE,A,*A.glob('*/'))),'pause')
    if args==['design']:
        need(digest(design())==SCHEDULE,'assignment')
        print(SCHEDULE)
        return
    if len(args)==2 and args[0]=="controls":
        controls(args[1])
        return
    need(len(args)>=2 and args[0] in ('check','launch','verify'),'mode')
    seal = args[1]
    plan = freeze(args[1],TRAIN)
    pin = digest(plan)
    if args==['check',seal]:
        import check_kc11
        check_kc11.validate_plan(plan,pin,seal)
        for name,path in paths(seal).items():
            s.load(name,path,'cpu')
        print(pin)
    elif args==['launch',seal,pin]:
        launch(plan)
    else:
        need(len(args)==4 and args[:3]==['verify',seal,pin] and
             args[3]==h.sha(OUT/'receipt.json'),'seal')
        need(read(plan)==h.read(OUT/'score.json'),'score')
        need(args[3]==h.sha(OUT/'receipt.json'),'seal drift')
        print(h.sha(OUT/'score.json'))


if __name__=='__main__':
    main(sys.argv[1:])

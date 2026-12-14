"""KC10. Matched KS05 comparison including paired Brawl slot rotations."""
from itertools import permutations
import os
from pathlib import Path
import sys
from unittest.mock import patch

import kc09 as prior
from kc09 import h,r,p,gpu,gate,need,digest,A,s
import kc10_score as scoring

HERE = Path(__file__).resolve().parent
OUT = A/'kc10'
CONTROL = A/'kc10-controls'
BASE = 631000000
KS = A/'ks05'
TRAIN = 'cdf148aa0710583555be65299c1bed7ce88b9591bb574ef30b16e8054f57b04d'
T = '184ab4d3eb20e64826fff37f210cdfb8240ccad4aedea3bd1fde40f743f0ff20'
KC09 = '783add8d34787b38bb103dbd538f9dbaa0a19f68e06022007d36ac9220341941'
PILOTS = scoring.PILOTS
RIVALS = scoring.RIVALS
BLENDS = dict(blend='mixed',jointblend='joint')
SCHEDULE = "41debef01e7de4fcc9d066168904c5e28c5ef69ed11bf5bb052d6c0afbef0f56"


def training(seal):
    need(seal==T and h.sha(KS/'complete.json')==T,'closures')
    done = h.read(KS/'complete.json')
    need(h.sha(KS/'plan.json')==done['allocation'],'allocation')
    plan = h.read(KS/'plan.json')
    need(plan['pin']==TRAIN and plan['spec']['protocol']=='KS05','KS05 pin')
    return plan['spec'],done['records']


def scenarios():
    excluded = {tuple(sorted(x[3:])) for x in prior.k.kq.q.ks.rows(dict(name='joint'))}
    excluded.update(tuple(sorted(x[3:])) for x in training(T)[0]['tables']['joint'])
    special = {tuple(sorted(x)) for x in r.FILM+r.BRAWL}
    for family,blocks in scoring.BLOCKS.items():
        # Rotated Brawl is a within-world comparison. Recreate the original stream.
        i = prior.TRACKS.index('brawl' if family=='rotated' else family)
        strata = h.np.random.default_rng(BASE+100000+i).permutation(124).reshape(4,31)
        for block in range(blocks):
            seed = BASE+1000*(20*i+block)
            rng = h.np.random.default_rng(seed)
            def draw(banned):
                while True:
                    x = rng.choice(p.teacher.POOL,3).tolist()
                    if tuple(sorted(x)) not in banned:
                        return x
            kw = dict(h.settings('random',seed),pairs=124,n_slots=248,swap_kits=False)
            maps = [row['map'] for row in h.schedule(kw)[::2]]
            if i<2:
                right = [r.COUNTER[i] if m in strata[block] else draw(excluded) for m in maps]
                orders = [[list(order)]*124 for order in permutations(r.FILM[i])]
            else:
                left,right = [],[]
                for m in maps:
                    kit = draw(special) if i==2 else r.BRAWL[(m+block//2)%4]
                    left.append(kit[1:]+kit[:1] if family=='rotated' else kit)
                    right.append(draw(excluded))
                orders = [left]
            for j,left in enumerate(orders):
                opts = dict(kw,a_kits=left,b_kits=right)
                for actor in PILOTS:
                    yield f'{family}_{block}_{j}_{actor}',family,actor,RIVALS[block%2],opts


def design():
    tasks = []
    for name,family,actor,rival,kw in scenarios():
        def role(key):
            return dict(kind='model',ablate=s.BITS.get(key,112),actflags=0)
        _,table = gpu.build_schedule(pa=role(actor),pb=role(rival),**{key:v for key,v in kw.items()
            if key not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,family,actor,rival,kw,r.sha256(bytes(table)).hexdigest()])
    need(len(tasks)==len({x[0] for x in tasks})==720,'coverage')
    return tasks


def participants(seal):
    spec,records = training(seal)
    old = h.read(prior.OUT/'plan.json')
    need(digest(old)==KC09 and h.sha(prior.OUT/'receipt.json')==spec['proof']['kc09'] and
         h.sha(prior.OUT/'score.json')==spec['score'],'prior panel')
    models = {}
    for key in ('founder','kc05','student','oldblend',*RIVALS):
        name = 'blend' if key=='oldblend' else key
        models[key] = Path(old['paths'][name])
        need(h.identify(models[key])==old['models'][name],'prior identity')
    for key in ('joint','ordinary','mixed'):
        path = KS/key/'receipt.json'
        need(h.sha(path)==records[key],'receipt')
        rec = h.read(path)
        model = KS/key/'train/checkpoints/policy-491520000.bin'
        need(rec['path']==str(model) and rec['pin']==TRAIN and rec['learner_steps']==245760000
             and rec['initial']['sha256']==old['models']['founder'][0] and
             h.identify(model)==[rec['endpoint'][k] for k in ('sha256','metadata_sha256')],'endpoint')
        models[key] = model
    return old,models


def midpoint(models,arm):
    def weights(name):
        return h.np.fromfile(models[name],dtype='<f4')
    a,b = weights('founder'),weights(arm)
    need(a.shape==b.shape and a.size>0,'shape')
    result = (a+b)*h.np.float32(.5)
    need(h.np.isfinite(result).all(),'nonfinite')
    return result


def controls(seal):
    # Only this CPU command writes derived controls. The panel rechecks both byte streams.
    _,models = participants(seal)
    ref = s.load('founder',models['founder'],'cpu')['actor'].policy
    CONTROL.mkdir(mode=0o700)
    for key,arm in BLENDS.items():
        flat = r.torch.from_numpy(midpoint(models,arm))
        policy = r.d.v4.PolicyV4(flat,512,1,4,1,**ref.shape)
        with patch.object(r,'load',lambda path:s.load(key,path,'cpu')):
            r.save(CONTROL/(key+'.bin'),policy,0,seal,'KC10 founder and '+arm)
    print({key:h.identify(path) for key,path in paths(seal).items() if key in BLENDS})


def paths(seal):
    _,models = participants(seal)
    for key,arm in BLENDS.items():
        path = CONTROL/(key+'.bin')
        need(midpoint(models,arm).tobytes()==path.read_bytes(),'midpoint')
        meta = h.read(path.with_suffix('.bin.json'))
        need(meta['config']['study']==seal and meta['config']['algorithm']=='KC10 founder and '+arm and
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
    need(len(set(x[0] for x in ids.values()))==11,'distinct actors')
    files = dict(old['files'])
    for name,sha in training(seal)[0]['sources'].items():
        need(files.setdefault(name,sha)==sha,'upstream disagreement')
    for name in ('KC10.md','kc10.py','kc10_score.py','check_kc10.py','test_kc10.py',
                 'test_kc10_score.py','test_check_kc10.py','rehearsal_counts.py','order_counts.py'):
        path = HERE/name
        files[str(path.relative_to(h.ROOT))] = h.sha(path)
    need(all(h.sha(h.ROOT/name)==sha for name,sha in files.items()) and
         old['inputs']==r.inputs(),'source drift')
    return dict(study='KC10',ks=seal,kc=training_pin,kc09=KC09,tasks=tasks,models=ids,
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
    need(len(hashes)==720 and hashes==receipt['games'] and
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
    if args==['controls',T]:
        controls(T)
        return
    need(len(args)>=2 and args[0] in ('check','launch','verify'),'mode')
    plan = freeze(args[1],TRAIN)
    pin = digest(plan)
    if args==['check',T]:
        import check_kc10
        check_kc10.validate_plan(plan,pin)
        for name,path in paths(T).items():
            s.load(name,path,'cpu')
        print(pin)
    elif args==['launch',T,pin]:
        launch(plan)
    else:
        need(len(args)==4 and args[:3]==['verify',T,pin] and
             args[3]==h.sha(OUT/'receipt.json'),'seal')
        need(read(plan)==h.read(OUT/'score.json'),'score')
        need(args[3]==h.sha(OUT/'receipt.json'),'seal drift')
        print(h.sha(OUT/'score.json'))


if __name__=='__main__':
    main(sys.argv[1:])

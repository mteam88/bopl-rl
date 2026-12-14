"""KC09. Fresh paired comparison after KC08 closure and review."""
from itertools import permutations
import os
from pathlib import Path
import sys
from unittest.mock import patch

import kc08 as k
import anchor
import screen as s
from kc08 import h,r,p,gpu,gate,need,digest,A

HERE = Path(__file__).resolve().parent
OUT = A/'kc09'
BASE = 627000000
TRAIN = 'ccc7b4e72ae34f00d49a0679397cca90f08c742e0c8119eb38717f46a0cc74b0'
PANEL = 'd0af1dc1402097beb8e545810bbf5a483d506027215305552e14aedfbd2ad061'
KC05 = '3462ae09c0d132bd8df39d18b2045a4d48545ec8d1de1ed795fd3d8fbc889853'
PILOTS = ('founder','ordinary','joint','tilted','kc05','blend','student')
RIVALS = ('dc','k2')
TRACKS = ('roll','bow','other','brawl')
SCHEDULE = 'b152732c68be8c8fc39a16070ccbdecfdeba1a2a5520a704f9eafe0011ce1fbe'
RIVAL_IDS = {
    'dc':['ca5032428f2deac48f4f4e62ad3636eabf2f25edf3e669a232e165ea7ca87bec',
          '59ef263d2f1b0a6ab098f5d689df386fc27d025be45cf03e1106bd41999b27fa'],
    'k2':['d3b370521c71b05e566c6ee9f53140ad33e33399bf6a8618783523756cbe6110',
          'c66ed35644616b34101a2e5457639e817d58f07f9f426f021a6b48444ad175e3'],
}


def scenarios():
    excluded = {tuple(sorted(row[3:])) for row in k.kq.q.ks.rows(dict(name='joint'))}
    learned = {tuple(sorted(x)) for x in r.FILM+r.BRAWL}
    for i,family in enumerate(TRACKS):
        strata = h.np.random.default_rng(BASE+100000+i).permutation(124).reshape(4,31)
        for block in range((4,4,16,8)[i]):
            seed = BASE+1000*(20*i+block)
            rival = RIVALS[block%2]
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
                    left.append(draw(learned) if i==2 else r.BRAWL[(m+block//2)%4])
                    right.append(draw(excluded))
                orders = [left]
            for j,left in enumerate(orders):
                opts = dict(kw,a_kits=left,b_kits=right)
                for actor in PILOTS:
                    yield f'{family}_{block}_{j}_{actor}',family,actor,rival,opts


def design():
    tasks = []
    for name,family,actor,rival,kw in scenarios():
        def role(key):
            return dict(kind='model',ablate=s.BITS.get(key,112),actflags=0)
        _,table = gpu.build_schedule(pa=role(actor),pb=role(rival),**{key:v for key,v in kw.items()
            if key not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')})
        tasks.append([name,family,actor,rival,kw,r.sha256(bytes(table)).hexdigest()])
    need(len(tasks)==len({x[0] for x in tasks})==504,'coverage')
    return tasks


def paths(seal):
    need(h.sha(k.OUT/'complete.json')==seal and h.sha(anchor.OUT/'complete.json')==KC05,'closures')
    done = h.read(k.OUT/'complete.json')
    previous = h.read(anchor.OUT/'complete.json')
    old = k.kq.q.paths(k.kq.T)
    models = {key:old[key] for key in PILOTS[:4]}
    models.update(kc05=anchor.STUDENT,blend=k.OUT/'blend.bin',student=k.OUT/'round18.bin',
                  dc=A/'dc01/broad_13137/train/checkpoints/policy-491520000.bin',k2=h.OPP['k2'])
    need(done['pin']==TRAIN and len(done['rounds'])==18 and
         h.identify(models['student'])==done['rounds'][-1]['weights'] and
         h.identify(models['blend'])==done['blend'] and
         h.identify(models['kc05'])==previous['rounds'][-1]['weights'],'export')
    need({name:h.identify(models[name]) for name in RIVALS}==RIVAL_IDS,'rivals')
    return models


def freeze(seal,training):
    need(training==TRAIN and h.sha(k.kq.OUT/'receipt.json')==PANEL,'training pin')
    tasks = design()
    need(digest(tasks)==SCHEDULE,'schedule drift')
    models = paths(seal)
    ids = {name:h.identify(v) for name,v in models.items()}
    need(len(set(x[0] for x in ids.values()))==9 and tuple(models)==PILOTS+RIVALS,'actors')
    files = [HERE/name for name in ('kc09.py','KC09.md','kc09_score.py','check_kc09.py',
        'test_kc09.py','test_kc09_score.py','test_check_kc09.py','anchor.py')]
    prev = h.read(k.OUT/'plan.json')
    need(digest(prev)==TRAIN and prev['receipt']==PANEL and
         prev['routes']==dict(roll='joint',bow='joint',rehearsal='founder'),'donor')
    files.extend(HERE/name for name in prev['sources'])
    panel = h.read(k.kq.OUT/'plan.json')
    need(digest(panel)==k.PANEL,'prior panel')
    bound = dict(panel['files'],**{str(x.relative_to(h.ROOT)):h.sha(x) for x in files})
    need(all(h.sha(h.ROOT/name)==sha for name,sha in bound.items()) and
         all(h.sha(HERE/name)==sha for name,sha in prev['sources'].items()) and
         prev['inputs']==panel['inputs']==r.inputs(),'source drift')
    return dict(study='KC09',ks=seal,kc=training,kq03=PANEL,kc05=KC05,tasks=tasks,models=ids,
                paths={key:str(v) for key,v in models.items()},files=bound,inputs=r.inputs(),
                env=r.environment(OUT),numpy=h.np.__version__,torch=str(r.torch.__version__),
                pilots=[[name,'founder',BASE+500000+1000*i] for i,name in enumerate(models)])


def read(plan):
    import kc09_score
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
    result = kc09_score.score(list(batches()))
    need(len(hashes)==504 and hashes==receipt['games'] and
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
    if args==['design']:
        need(digest(design())==SCHEDULE,'assignment')
        print(SCHEDULE)
        return
    need(len(args)>=2 and args[0] in ('check','launch','verify'),'mode')
    plan = freeze(args[1],TRAIN)
    pin = digest(plan)
    if args==['check',plan['ks']]:
        import check_kc09
        check_kc09.validate_plan(plan,pin)
        k.verify(k.spec(PANEL),plan['ks'])
        anchor.verify(anchor.spec(),KC05)
        for name,path in paths(plan['ks']).items():
            s.load(name,path,'cpu')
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

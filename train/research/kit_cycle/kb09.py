"""KB09. Compare just Dash with the earliest competing ready request."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kb05 as branch
import kb08 as parent
import kb09_metrics as metrics
from kb08 import h, k, HERE, need, digest

OUT = k.A/'kb09'
PARENT = '7e89cf8966f963e4802f7c00b9e4f5ea6d3e81ef8af4775544f839f53c6adcf0'
SEAL = 'c61c13a3df7198e67bd0a3465aa557d43053576036fd8540a66b7adb738c6095'
COUNTS = [109,116,112,125,101,97,104,119,101,126,86,95]
FILES = ('KB09.md','kb09.py','kb09_metrics.py','test_kb09.py','check_kb09.py','test_check_kb09.py','kb05.py')


def plan():
    spec = parent.spec()
    need(digest(spec)==PARENT and h.read(parent.OUT/'plan.json')==spec,'KB08 plan')
    close = parent.OUT/'complete.json'
    need(h.sha(close)==SEAL,'KB08 seal')
    rec = h.read(close)
    need(rec['pin']==PARENT and h.sha(parent.OUT/'report.json')==rec['report'],'KB08 report')
    return dict(study='KB09',parent=PARENT,seal=SEAL,counts=COUNTS,
        files={str((HERE/f).relative_to(h.ROOT)):h.sha(HERE/f) for f in FILES},
        env=dict(k.r.environment(OUT),BOPL_GPU_EVAL_LIB=str(k.LIB)))


def roots(tape,kit):
    x = tape[:75]
    prior = np.zeros(x.shape[:2],bool)
    prior[1:] = np.maximum.accumulate(x[:-1,:,12:15].any(2),axis=0)
    eligible = ~prior & (x[:,:,6:9]==kit).all(2) & (x[:,:,2]==0) & (x[:,:,22]>0)
    active = ((x[:,:,1,None]&np.array([2,4,8]))!=0)&(x[:,:,9:12]==1)
    d = kit.index(2)
    eligible &= active[:,:,d]
    active[:,:,d] = False
    eligible &= active.any(2)
    alt = active.argmax(2)
    for bit in (2<<d,2<<alt):
        eligible &= ((x[:,:,22]>>((x[:,:,1]&1)|bit))&1)!=0
    idx = np.where(eligible.any(0),eligible.argmax(0),-1)
    slots = alt[idx,np.arange(len(idx))]
    bits = dict(dash=np.full(len(idx),2<<d,int),other=2<<slots)
    return idx,bits,np.where(idx>=0,np.array(kit)[slots],0)


class Choose(branch.Choose):
    def act(self,obs,mask,state,**kwargs):
        # KB05 handles one constant bit. Here the other choice can differ by lane.
        all_bits = self.bit
        self.bit = all_bits[self.indices==self.t]
        try:
            return super().act(obs,mask,state,**kwargs)
        finally:
            self.bit = all_bits


def compare(base,arm,idx,bits):
    branch.compare(base,arm,idx,bits[idx>=0])


def sources():
    hashes = h.read(parent.OUT/'complete.json')['batches']
    tasks = [row for row in parent.design() if row[1]=='mixed']
    for (name,_,rival,order,kw,encoded),count in zip(tasks,COUNTS,strict=True):
        k.guard()
        meta,table = k.native(kw,rival)
        need(k.r.sha256(bytes(table)).hexdigest()==encoded,'assignment')
        base = branch.read(parent.OUT/(name+'.npz'),hashes[name])
        kit = kw['a_kits'][0]
        idx,bits,alternative = roots(base['tape'],kit)
        need((idx>=0).sum()==count,'support')
        yield name,rival,order,kw,kit,base,idx,bits,alternative,meta


def records(hashes,lib=None):
    seen = set()
    for name,rival,order,kw,kit,base,idx,bits,alternative,meta in sources():
        arms = dict(base=base)
        for key,choice in bits.items():
            stem = name+'_'+key
            seen.add(stem)
            data = arms[key] = branch.read(OUT/(stem+'.npz'),hashes[stem])
            compare(base,data,idx,choice)
            if lib is not None:
                replay = k.play(lib,kw,rival,replay=data['tape'])
                need(all(np.array_equal(v,replay[field]) for field,v in data.items()),'native replay')
        for lane,m in enumerate(meta):
            yield dict(map=m['map'],side=m['side'],rival=rival,order=order,kit=kit,
                       root=int(idx[lane]),alternative=int(alternative[lane]),
                       **{key:branch.game(data,lane,kit) for key,data in arms.items()})
    need(len(seen)==24 and seen==set(hashes)=={f.stem for f in OUT.glob('*.npz')},'archives')


def actors():
    return {key:obj['actor'] for key,obj in k.actors(parent.spec()['paths']).items()}


def excluded(players):
    kw = dict(h.settings('random',635700000),pairs=124,n_slots=248,n_threads=1,swap_kits=False,
              a_kits=[[2,9,20]]*124,b_kits=[k.r.COUNTER[1]]*124)
    with TemporaryDirectory() as tmp:
        lib = k.library(Path(tmp))
        left,right = players['mixed'],players['dc']
        base = k.play(lib,kw,'dc',[left,right])
        idx,bits,alt = roots(base['tape'],kw['a_kits'][0])
        need((idx>=0).any(),'excluded support')
        data = [base]
        for choice in bits.values():
            actor = Choose(left,base['tape'],idx,choice)
            arm = k.play(lib,kw,'dc',[actor,right])
            compare(base,arm,idx,choice)
            data.append(arm)
        for arm in data:
            replay = k.play(lib,kw,'dc',replay=arm['tape'])
            need(all(np.array_equal(v,replay[field]) for field,v in arm.items()),'replay')
        print('excluded replays passed',int((idx>=0).sum()),int((alt==9).sum()),int((alt==20).sum()))


def launch(spec,pin):
    players = actors()
    k.guard()
    need(plan()==spec and digest(spec)==pin,'pin')
    OUT.mkdir(mode=0o700)
    h.save(OUT/'plan.json',spec)
    lib = k.library(OUT)
    hashes = {}
    for name,rival,_,kw,_,base,idx,bits,_,_ in sources():
        left,right = players['mixed'],players[rival]
        actual = k.play(lib,kw,rival,[left,right])
        need(all(np.array_equal(v,actual[field]) for field,v in base.items()),'base replay')
        for key,choice in bits.items():
            k.guard()
            need({n:v for n,v in os.environ.items() if n.startswith('BOPL')}==spec['env'],'env')
            actor = Choose(left,base['tape'],idx,choice)
            data = k.play(lib,kw,rival,[actor,right])
            compare(base,data,idx,choice)
            stem = name+'_'+key
            path = OUT/(stem+'.npz')
            with path.open('xb') as stream:
                np.savez(stream,**data)
            hashes[stem] = h.sha(path)
            print(stem,'complete',flush=True)
    result = metrics.score(records(hashes))
    need(spec==plan()==h.read(OUT/'plan.json'),'drift')
    h.save(OUT/'report.json',result)
    h.save(OUT/'complete.json',dict(pin=pin,batches=hashes,report=h.sha(OUT/'report.json')))


def main(args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd()==h.ROOT and Path(sys.prefix)==k.A/'venv','python')
    need(not any(x.startswith('BOPL') for x in os.environ) and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0','env')
    k.torch.set_float32_matmul_precision('highest')
    k.guard()
    spec = plan()
    pin = digest(spec)
    if args==['excluded']:
        excluded(actors())
    elif args==['check']:
        import check_kb08
        import check_kb09
        check_kb09.validate_plan(spec,pin)
        check_kb08.verify(PARENT,SEAL)
        actors()
        need(sum(int((row[6]>=0).sum()) for row in sources())==1291,'support')
        print(pin)
    elif args==['launch',pin]:
        launch(spec,pin)
    else:
        need(len(args)==3 and args[:2]==['verify',pin],'arguments')
        close = OUT/'complete.json'
        need(h.sha(close)==args[2] and h.read(OUT/'plan.json')==spec,'seal')
        done = h.read(close)
        need(done['pin']==pin and h.sha(OUT/'report.json')==done['report'],'report')
        with TemporaryDirectory() as tmp:
            result = metrics.score(records(done['batches'],k.library(Path(tmp))))
        need(result==h.read(OUT/'report.json') and h.sha(close)==args[2] and spec==plan(),'verification')
        print(done['report'])


if __name__=='__main__':
    main(sys.argv[1:])

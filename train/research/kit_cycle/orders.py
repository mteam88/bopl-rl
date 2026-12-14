"""KS03. Same deals in expectation for isolated and shared training."""
from collections import Counter
from itertools import permutations
import os
from pathlib import Path
import random
import signal
import sys
from unittest.mock import patch

import train_cycle as t
from train_cycle import (A,ROOT,HERE,br,k,engine,dc,audit,mx,rsp,design,digest,
                         require,read)

FILE = Path(__file__).resolve()
OUT = A/'ks03'
SEED = 121529
ARMS = dict(roll=1500,bow=1500,joint=3000,ordinary=3000)
PARENT = A/'br01/broad_27579/train/checkpoints/policy-491520000.bin'
IDENTITY = dict(sha256='a94f2e175e499111c58d8885290db774782f38d150fb833cdaaafbb019e3d9e5',
                metadata_sha256='180165ae969890ec7bc1bf2f91bdb53ca4ca07ecc4e497c8ead19d5ce719b41f')
PROOF = dict(br01='2278608c3112ef4d9105fa8120e5529b06892ac3dd993947c4aea74c5fd1a163')


def rows(job):
    rng = random.Random('KS03:opposing')
    broad = random.Random('KS03:ordinary')
    tables = [list(permutations(kit)) for kit,_ in k.FILM]
    result = []
    for j in range(128):
        other = k.FILM[(j//6+j)%2][1] if j<32 else rng.choices(rsp.IDS,k=3)
        roll,bow = [list(table[(j+3*i)%6]) for i,table in enumerate(tables)]
        for x in (roll,bow):
            assign = dict(roll=roll,bow=bow,joint=x,ordinary=broad.choices(rsp.IDS,k=3))
            result.append(assign[job['name']]+other)
    random.Random('KS03:order').shuffle(result)
    return result


def spec():
    ref = br.prior()
    require(digest(A/'br01/complete.json')==PROOF['br01'] and digest(PARENT)==IDENTITY['sha256']
            and digest(Path(str(PARENT)+'.json'))==IDENTITY['metadata_sha256'],'BR01 bootstrap')
    files = [Path(m.__file__).resolve() for m in (t,k,br,engine,dc,audit,mx,rsp)]
    files += [FILE,HERE/'ORDERS.md',rsp.BINDING,rsp.RECORD,rsp.STYLE]
    jobs = t.jobs(False)
    tables = {j['name']:rows(j) for j in jobs}
    def counted(name):
        return Counter(map(tuple,tables[name]))
    require(counted('roll')+counted('bow')==counted('joint')+counted('joint'),'joint exposure')
    require(len({tuple(tuple(x[3:]) for x in tab) for tab in tables.values()})==1,'defenders')
    return dict(protocol='KS03',trials=jobs,canary=[],environment=rsp.TRAIN_ENV,
                configs={j['name']:design.pin(t.config(j)) for j in jobs},
                tables=tables,br01=PROOF['br01'],sources={str(f.relative_to(ROOT)):digest(f) for f in files},
                proposal=dict(parent=IDENTITY,trials=ref['trials']))


def bind():
    return patch.multiple(
        t,ENGINE=FILE,OUT=OUT,PARENT=PARENT,IDENTITY=IDENTITY,SEED=SEED,ARMS=ARMS,rows=rows)


class Source:
    def __getattr__(self,name):
        return getattr(rsp,name)

    def pins(self):
        return dict(models={'142b':dict(IDENTITY,path=str(PARENT.relative_to(ROOT)))})


def worker():
    if sys.argv[1:]!=['resolve']:
        require(len(sys.argv)==5 and sys.argv[1]=='run' and sys.argv[2] in ARMS,'worker')
        require(os.path.samestat(os.fstat(int(sys.argv[4])),(A/'research-gpu.lock').stat()),'lock')
        alloc = mx.allocation(spec(),PROOF)
        require(alloc['pin']==sys.argv[3] and read(OUT/'plan.json')==alloc,'allocation')
        with (OUT/sys.argv[2]/'attempt').open('x') as f:
            f.write(alloc['pin'])
    with patch.multiple(engine,s=t,rsp=Source()):
        engine.main()


def main():
    require(__debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT and Path(sys.prefix)==A/'venv','python')
    with bind(),patch.object(t,'spec',spec):
        require(t.folder(False)==OUT and t.ENGINE==FILE and t.spec is spec,'binding')
        if sys.argv[1:2] in (['resolve'],['run']):
            return worker()
        require(not any(key.startswith('BOPL') for key in os.environ) and
                os.environ['NVIDIA_TF32_OVERRIDE']=='0','env')
        plan = t.freeze()
        pin = mx.checksum(plan)
        if sys.argv[1:]==['check']:
            print(pin)
            return
        def stop(sig,frame):
            raise SystemExit(128+sig)
        signal.signal(signal.SIGTERM,stop)
        with patch.multiple(dc,s=t,dependencies=lambda plan,short:PROOF),patch.object(audit,'s',t), \
                patch.object(engine,'s',t),patch.object(rsp,'preflight',t.ready):
            if sys.argv[1:]==['launch',pin]:
                dc.launch(plan,False)
            else:
                require(sys.argv[1:]==['verify',pin,digest(OUT/'complete.json')],'seal')
                records = dc.verify_group(plan,False,PROOF)
                require(digest(OUT/'complete.json')==sys.argv[3],'seal drift')
                for name,x in records.items():
                    print(name,x['learner_steps'],x['matches'],x['overflow'],x['endpoint'])


if __name__=='__main__':
    main()

"""KS05. Match pure two-kit, interleaved and ordinary learner budgets."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import random
from unittest.mock import patch

import orders as o
from orders import require, digest, A, HERE, ROOT, t, rsp

FILE = Path(__file__).resolve()
OUT = A/'ks05'
SEED = 134927
ARMS = dict(joint=10000,mixed=10000,ordinary=10000)
PROOF = dict(o.PROOF,ks04='e763bac2618933932c7c30cfbf70471d324e8a305040ab47381ca2afe6b93e50',
             kc09='32183354dd9481d4777f1c1cb4f1572dc6c8b30dce9d4737477c3a0b0f10cd7b')
SCORE = 'c183ff83d73b0746182960eb101d89c3a2397c7e14b03d77502581a51e89ce5c'
OLD = o.rows


def tables():
    opponent = random.Random('KS05:defenders')
    broad = random.Random('KS05:ordinary')
    brawl = rsp.pins()['kits']['close-brawl']
    forbidden = {tuple(sorted(x[3:])) for x in OLD(dict(name='joint'))}
    special = {tuple(sorted(x)) for x in brawl+[x for x,_ in o.k.FILM]}
    counters = [enemy for _,enemy in o.k.FILM]
    def draw(rng,banned):
        while True:
            triple = rng.choices(rsp.IDS,k=3)
            if tuple(sorted(triple)) not in banned:
                return triple
    rows = []
    for family,(kit,_) in enumerate(o.k.FILM):
        orders = list(permutations(kit))
        for j in range(128):
            # Retain 16 copies per order. Replace 32 rows per target.
            if j<96:
                order = j//16
                counter = (j%16)//2 if j%16<4 else None
            else:
                order = (j-96+3*family)%6
                # Each replacement half gets four counters, two of each.
                counter = (j%4)//2 ^ family if j%16<4 else None
            if counter is None:
                enemy = draw(opponent,forbidden)
                forbidden.add(tuple(sorted(enemy)))
            else:
                enemy = counters[counter]
            joint = list(orders[order])
            ordinary = draw(broad,special)
            if j<96:
                mixed = joint
            elif j<112:
                mixed = ordinary
            else:
                b = j%4
                rotation = (4*family+(j-112)//4+b)%6
                mixed = list(list(permutations(brawl[b]))[rotation])
            rows.append(dict(joint=joint+enemy,mixed=mixed+enemy,ordinary=ordinary+enemy))
    random.Random('KS05:order').shuffle(rows)
    return {name:[v[name] for v in rows] for name in ARMS}


def rows(job):
    return tables()[job['name']]


def spec():
    ref = o.br.prior()
    require(all(digest(A/name/('receipt.json' if name=='kc09' else 'complete.json'))==sha
                for name,sha in PROOF.items()),'upstream')
    require(digest(A/'kc09/score.json')==SCORE and
            o.read(A/'kc09/score.json')['passed']==dict(student=False,joint=False),'decision')
    require(digest(o.PARENT)==o.IDENTITY['sha256'] and
            digest(Path(str(o.PARENT)+'.json'))==o.IDENTITY['metadata_sha256'],'founder')
    files = [Path(m.__file__).resolve() for m in (o,t,o.k,o.br,o.engine,o.dc,o.audit,o.mx,rsp)]
    files += [FILE,HERE/'REHEARSAL.md',HERE/'test_rehearsal.py',rsp.PINS,rsp.BINDING,rsp.RECORD,rsp.STYLE]
    jobs = t.jobs(False)
    tabs = tables()
    require(len({tuple(tuple(x[3:]) for x in tab) for tab in tabs.values()})==1,'defenders')
    require(Counter(tuple(x[3:]) for x in tabs['mixed']).most_common(2)[-1][1]==32,'counters')
    require(sum(a!=b for a,b in zip(tabs['joint'],tabs['mixed'],strict=True))==64,'replacement')
    return dict(protocol='KS05',trials=jobs,canary=[],environment=rsp.TRAIN_ENV,
                configs={j['name']:o.design.pin(t.config(j)) for j in jobs},
                tables=tabs,proof=PROOF,score=SCORE,sources={str(f.relative_to(ROOT)):digest(f) for f in files},
                proposal=dict(parent=o.IDENTITY,trials=ref['trials']))


def bind():
    return patch.multiple(o,FILE=FILE,OUT=OUT,ARMS=ARMS,SEED=SEED,PROOF=PROOF,rows=rows)


if __name__=='__main__':
    with bind(),patch.object(o,'spec',spec):
        require(o.main.__globals__['spec'] is spec and o.FILE==FILE,'binding')
        o.main()

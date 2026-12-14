"""KS04. Reuse the exact KS03 engine, changing only allocation, row assignments and pins."""
from collections import Counter,defaultdict
from pathlib import Path
import random
from unittest.mock import patch

import orders as o

FILE = Path(__file__).resolve()
OUT = o.A/'ks04'
SEED = 127813
ARMS = dict(roll=5000,bow=5000,joint=10000,tilted=10000,ordinary=10000)
PROOF = dict(o.PROOF,ks03='9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f',
             kq01='382b5935f905f38cfb0d490e6091ee0221721c7f387f0b32fce3f5f26bd99b96')
PREVIOUS = o.OUT
ORIGINAL = o.rows
BASE_SPEC = o.spec


def rows(job):
    if job['name']!='tilted':
        return ORIGINAL(job)
    table = ORIGINAL(dict(name='joint'))
    bow = ORIGINAL(dict(name='bow'))
    groups = defaultdict(list)
    for i,row in enumerate(table):
        if sorted(row[:3])==[14,16,28]:
            groups[tuple(row[:3])].append(i)
    rng = random.Random('KS04:tilt')
    counters = [enemy for _,enemy in o.k.FILM]
    moved = []
    for order,indices in enumerate(sorted(groups.values(),key=lambda g:table[g[0]][:3])):
        fixed = [j for j in indices if table[j][3:]==counters[order%2]]
        others = [j for j in indices if table[j][3:] not in counters]
        moved.append(rng.choice(fixed))
        moved.extend(rng.sample(others,len(indices)-18))
    o.require(len(set(moved))==26,'quota')
    for j in moved:
        table[j] = bow[j]
    return table


def spec():
    o.require(o.digest(PREVIOUS/'complete.json')==PROOF['ks03'] and
              o.digest(o.A/'kq01/receipt.json')==PROOF['kq01'],'upstream')
    plan = BASE_SPEC()
    o.require(o.digest(PREVIOUS/'plan.json')==o.read(PREVIOUS/'complete.json')['allocation'],'tables')
    for name,tab in o.read(PREVIOUS/'plan.json')['spec']['tables'].items():
        o.require(plan['tables'][name]==tab,'prior table drift')
    counts = Counter(tuple(x[:3]) for x in plan['tables']['tilted'])
    o.require(sorted(counts.values())==[17]*6+[25]*4+[27]*2,'orders')
    plan.update(protocol='KS04',proof=PROOF)
    for path in (Path(o.__file__).resolve(),o.HERE/'LONG.md'):
        plan['sources'][str(path.relative_to(o.ROOT))] = o.digest(path)
    return plan


def bind():
    # "spec" is also a patch.multiple keyword, so bind it separately.
    return patch.multiple(o,FILE=FILE,OUT=OUT,ARMS=ARMS,SEED=SEED,PROOF=PROOF,rows=rows)


if __name__=='__main__':
    with bind(),patch.object(o,'spec',spec):
        o.require(o.main.__globals__['spec'] is spec and o.FILE==FILE,'binding')
        o.main()

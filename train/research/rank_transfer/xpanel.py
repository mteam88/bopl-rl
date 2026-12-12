"""Lock X01 fixtures, inputs and private build before development, not after fit."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
R01 = HERE.parent/'rank_next'
sys.path.append(str(R01))
import schedule as s
from schedule import digest, ROOT

sys.path[:0] = [str(ROOT/d) for d in ('eval', 'league', 'native/tools')]
CAP = 5400
DEV, TEST = 81563000, 81564000
ARMS = 'RPS'


def fixtures(base, maps):
    rng = np.random.default_rng(base)
    policy = np.random.default_rng([81562177, int(base == TEST)])
    mix = [[int(n) for n in row.split(',')] for line in s.MIX.read_text().splitlines()
           if (row := line.partition('#')[0].strip())]
    concrete = [a for a in range(2,39) if a not in (12,15)]
    assert len(mix) == 21 and all(len(k)==3 and set(k)<=set(concrete) for k in mix+sum(s.KITS.values(),[]))

    def cycle(items):
        while True:
            for j in rng.permutation(len(items)):
                yield items[j]

    regular, stress = cycle(mix), cycle(s.SPECIALISTS)
    for i, level in enumerate(rng.permutation(124).tolist()[:maps]):
        kit = next(regular)
        yield dict(level=level, seed=base+2*i, policy=int(policy.integers(1,2**32)),
                   track='generalist', opponent='generalist', mine=rng.permutation(kit).tolist(),
                   theirs=rng.permutation(kit).tolist())
        rival = next(stress)
        kits = s.KITS[rival]
        yield dict(level=level, seed=base+2*i+1, policy=int(policy.integers(1,2**32)),
                   track='stress', opponent=rival, mine=rng.choice(concrete,3).tolist(),
                   theirs=kits[rng.integers(len(kits))])


def lock(lib):
    if not __debug__:
        raise RuntimeError('requires assertions')
    inputs = s.provenance()
    freeze = s.A/'rank01/freeze.json'
    assert digest(freeze) == 'd8264c8d56d83e9b034abbdd184d40afedb94882096ea3d856487aeda3b8a931'
    assert inputs == json.loads(freeze.read_bytes())['inputs']
    extras = [p for p in HERE.iterdir() if p.suffix in ('.py','.c','.h','.md','.sh')]
    extras += list((s.A/'dependencies').glob('Puff*/src/*.h'))
    inputs['sha256'].update({str(p.relative_to(ROOT)):digest(p) for p in extras})
    dev, test = list(fixtures(DEV,32)), list(fixtures(TEST,124))
    for k in ('policy','seed'):
        assert len({f[k] for f in dev+test}) == 312
    return dict(python=sys.version, inputs=inputs, binding=digest(lib), dev=dev, test=test)


def pin(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


if __name__ == '__main__':
    print(pin(lock(Path(sys.argv[1]))))

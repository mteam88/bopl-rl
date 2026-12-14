"""KS08. Match the distribution of defender abilities across Roll orders."""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from itertools import combinations, permutations
import os
from pathlib import Path
import sys
from unittest.mock import patch

import ks07 as prior
from ks07 import A, HERE, ROOT, SCHEDULE, config, digest, o, require, rsp, t

FILE = Path(__file__).resolve()
OUT = A/'ks08'
SEED = 156731
ARMS = dict(mixed=28000, ordinary=28000, coverage=28000)
PROOF = dict(prior.PROOF, ks07='4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8',
             kc13='e350bc7799e2dea6a5d570e85fdc3b3d974b78c956afe20257a29767d846949b')
SCORE = 'b1a78cb7165a90b4594db76752503451789b439fa4687a23dca4ca504bd2b50a'
ASSIGNMENT = '7fd9fefcbf799feaa38d922afa644e25995c6065ed2d1f8e5f5506a67da264df'
ROLL = tuple(permutations((16, 28, 14)))
COUNTERS = ((3, 2, 10), (4, 2, 30))


def redistribute(source):
    """Swap learner orders only. First best swap in table order breaks exact ties."""
    rows = [r.copy() for r in source]
    indices = [i for i, row in enumerate(rows) if tuple(row[:3]) in ROLL and tuple(row[3:]) not in COUNTERS]
    require(len(indices) == 72, 'random Roll rows')
    counts = {order: Counter() for order in ROLL}
    for i in indices:
        counts[tuple(rows[i][:3])].update(rows[i][3:])

    def quality(c):
        return len(c), -sum(x*x for x in c.values())

    while True:
        best, swap = (0, 0), None
        for i, j in combinations(indices, 2):
            a, b = tuple(rows[i][:3]), tuple(rows[j][:3])
            if a == b:
                continue
            left, right = counts[a], counts[b]
            u, v = Counter(rows[i][3:]), Counter(rows[j][3:])
            x, y = left-u+v, right-v+u
            delta = tuple(p+q-r-s for p,q,r,s in zip(quality(x),quality(y),quality(left),quality(right)))
            if delta > best:
                best, swap = delta, (i, j, a, b, x, y)
        if swap is None:
            return rows
        i, j, a, b, counts_a, counts_b = swap
        rows[i][:3], rows[j][:3] = b, a
        counts[a], counts[b] = counts_a, counts_b


@lru_cache(maxsize=1)
def coverage(frozen):
    return tuple(map(tuple, redistribute([list(row) for row in frozen])))


def tables():
    old = prior.tables()
    varied = list(map(list, coverage(tuple(map(tuple, old['mixed'])))))
    require(o.mx.checksum(varied) == ASSIGNMENT, 'coverage table')
    return dict(mixed=old['mixed'], ordinary=old['ordinary'], coverage=varied)


def rows(job):
    return tables()[job['name']]


def spec():
    ref = o.br.prior()
    for name, sha in PROOF.items():
        require(digest(A/name/('receipt.json' if name.startswith('kc') else 'complete.json')) == sha, name)
    require(digest(A/'kc13/score.json') == SCORE, 'score')
    result = o.read(A/'kc13/score.json')
    require(result['passed'] == dict(mixed=False, targeted=False) and not result['allocation']
            and result['nominee'] is None, 'KC13 gates')
    require(digest(o.PARENT) == o.IDENTITY['sha256'] and
            digest(Path(str(o.PARENT)+'.json')) == o.IDENTITY['metadata_sha256'], 'parent')
    require(digest(prior.OUT/'plan.json') == o.read(prior.OUT/'complete.json')['allocation'], 'KS07 plan')
    parent = o.read(prior.OUT/'plan.json')['spec']
    require(parent['tables'] == prior.tables(), 'KS07 assignments')
    sources = dict(parent['sources'])
    require(all(digest(ROOT/path) == sha for path, sha in sources.items()), 'upstream sources')
    for path in [FILE, HERE/'KS08.md', HERE/'ks08_counts.py', HERE/'test_ks08.py', HERE/'test_ks08_counts.py']:
        sources[str(path.relative_to(ROOT))] = digest(path)
    jobs = t.jobs(False)
    tabs = tables()
    require(len({tuple(tuple(x[3:]) for x in tab) for tab in tabs.values()}) == 1, 'defenders')
    require(all(j['updates']*rsp.BATCH == rsp.STEPS == SCHEDULE for j in jobs) and 3*SCHEDULE < 2**31, 'budget')
    return dict(protocol='KS08', trials=jobs, canary=[], environment=rsp.TRAIN_ENV,
                configs={j['name']:o.design.pin(t.config(j)) for j in jobs},
                tables=tabs, proof=PROOF, score=SCORE, sources=sources,
                proposal=dict(parent=o.IDENTITY, trials=ref['trials']))


@contextmanager
def bind():
    with patch.multiple(o, FILE=FILE, OUT=OUT, ARMS=ARMS, SEED=SEED, PROOF=PROOF, rows=rows), \
            patch.object(o, 'spec', spec), patch.object(t, 'config', config), patch.object(rsp, 'STEPS', SCHEDULE):
        yield


if __name__ == '__main__':
    mode = sys.argv[1]
    require(mode in ('check', 'verify', 'resolve', 'run', 'launch'), 'mode')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == ('0' if mode in ('launch', 'run') else ''), 'device')
    with bind():
        require(o.main.__globals__['spec'] is spec and o.FILE == FILE, 'binding')
        o.main()

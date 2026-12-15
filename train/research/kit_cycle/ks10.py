"""KS10. Replace only other-target counter rows in the matched defender column."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

import ks09 as prior
import ks10_defenders as design
from ks08 import A, HERE, ROOT, SCHEDULE, config, digest, o, require, rsp, t

FILE = Path(__file__).resolve()
OUT = A/'ks10'
SEED = 173113
ARMS = dict(mixed=28000, ordinary=28000, standard=28000)
PROOF = dict(prior.PROOF, **design.SOURCES,
             kc16='fb37620a65baef0840d8387f9d12b47015188e0f960f7afba7adc4a6f5801496')
SCORE = 'c4e21134d27eb3cfe3352f4e3588c301696863dbe73b0dc0a4d13dc69f99b348'
PROPOSAL = 'a430d467c39d70610eea7cdae37156c609e55692a4856379e04cd79a940196da'


def tables():
    tabs, _ = design.replace(prior.tables(), o.read(A/'ks03/plan.json')['spec']['tables']['joint'])
    path = HERE/'ks10_defenders.json'
    require(digest(path) == PROPOSAL and
            {name:o.mx.checksum(rows) for name, rows in tabs.items()} == o.read(path)['table_hashes'],
            'assignment')
    return tabs


def rows(job):
    return tables()[job['name']]


def spec():
    ref = o.br.prior()
    for name, sha in PROOF.items():
        require(digest(A/name/('receipt.json' if name.startswith('kc') else 'complete.json')) == sha, name)
    require(digest(A/'kc16/score.json') == SCORE, 'KC16 score')
    result = o.read(A/'kc16/score.json')
    require(result['passed'] == dict(mixed=False) and not result['primary'] and result['nominee'] is None,
            'KC16 gates')
    require(digest(o.PARENT) == o.IDENTITY['sha256'] and
            digest(Path(str(o.PARENT)+'.json')) == o.IDENTITY['metadata_sha256'], 'parent')
    require(design.proposal() == o.read(HERE/'ks10_defenders.json'), 'defender inputs')
    parent = o.read(prior.OUT/'plan.json')['spec']
    require(parent['tables'] == prior.tables(), 'KS09 tables')
    sources = dict(parent['sources'])
    require(all(digest(ROOT/path) == sha for path, sha in sources.items()), 'upstream sources')
    for name in ('KS10.md', 'KS10_DEFENDERS.md', 'ks10_defenders.py', 'ks10_defenders.json',
                 'test_ks10_defenders.py', 'ks10.py', 'ks10_counts.py', 'test_ks10.py'):
        sources[str((HERE/name).relative_to(ROOT))] = digest(HERE/name)
    jobs = t.jobs(False)
    require([j['name'] for j in jobs] == list(ARMS) and all(j['seed'] == SEED and
            j['updates']*rsp.BATCH == rsp.STEPS == SCHEDULE for j in jobs) and 3*SCHEDULE < 2**31, 'budget')
    return dict(protocol='KS10', trials=jobs, canary=[], environment=rsp.TRAIN_ENV,
                configs={j['name']:o.design.pin(t.config(j)) for j in jobs},
                tables=tables(), proof=PROOF, score=SCORE, sources=sources,
                proposal=dict(parent=o.IDENTITY, trials=ref['trials']))


@contextmanager
def bind():
    with patch.multiple(o, FILE=FILE, OUT=OUT, ARMS=ARMS, SEED=SEED, PROOF=PROOF, rows=rows), \
            patch.object(o, 'spec', spec), patch.object(t, 'config', config), patch.object(rsp, 'STEPS', SCHEDULE):
        require(o.main.__globals__['spec'] is spec and t.config is config, 'binding')
        yield


if __name__ == '__main__':
    mode = sys.argv[1]
    require(mode in ('check', 'verify', 'resolve', 'run', 'launch'), 'mode')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == ('0' if mode in ('launch', 'run') else ''), 'device')
    if mode == 'launch':
        require(not OUT.exists() and not OUT.is_symlink(), 'reserved')
    with bind():
        o.main()

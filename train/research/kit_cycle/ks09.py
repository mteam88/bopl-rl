"""KS09. Matched specialist and ordinary practice at a higher constant rate."""
from contextlib import contextmanager
from copy import deepcopy
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import ks08 as prior
from ks08 import A, HERE, ROOT, SCHEDULE, digest, o, require, rsp, t

FILE = Path(__file__).resolve()
OUT = A/'ks09'
SEED = 165047
ARMS = dict(mixed=28000, ordinary=28000, standard=28000)
PROOF = dict(prior.PROOF, ks08='5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343',
             kc15='af2ee7d3b91b178b7c368baad03d4fd733a37d17c98868b4e0c37fbddd1aedb7')
SCORE = '7de22e181b32632696bf8f238a08b844529b849010b9359598d7d24244cb62ca'
BASE_JOBS = t.jobs
PROGRESS, RECEIPT = o.audit.progress, o.audit.receipt


def tables():
    old = prior.prior.tables()
    return dict(mixed=old['mixed'], ordinary=old['ordinary'], standard=deepcopy(old['mixed']))


def rows(job):
    return tables()[job['name']]


def rate(job):
    require(job['name'] in ARMS, 'arm')
    return 2e-5 if job['name'] == 'standard' else 3e-5


def jobs(short):
    result = BASE_JOBS(short)
    for job in result:
        args = job['argv']
        for flag, scale in (('--learning-rate', 1), ('--adam-lr', .5)):
            idx = args.index(flag)+1
            require(args.count(flag) == 1 and float(args[idx]) == 2e-5*scale, 'base rate')
            args[idx] = str(rate(job)*scale)
    return result


def config(job):
    cfg = prior.config(job)
    train = cfg['native']['train']
    require(cfg['adam_lr'] == 1e-5 and train['learning_rate'] == 2e-5
            and train['adam_lr_scale'] == .5 and train['anneal_lr'] == 0, 'rate template')
    train['learning_rate'] = rate(job)
    cfg['adam_lr'] = rate(job)*.5
    return cfg


def check_row(row, step, expected):
    # The inherited monitor hardcodes the old learning rate. Preserve its
    # clocks, league checks and finite diagnostics, checking the actual arm.
    rsp.expect(row, learner_steps=step, step=2*step, update=step//rsp.BATCH,
               native_agent_steps=3*step, opponent_game_decisions=step, pool_opponents=['self@0']*rsp.BANKS)
    rsp.expect(row['pool']['pfsp'], candidates=1, draws=0, serving=1)
    require(len(row['pool']['banks']) == rsp.BANKS, 'bank count')
    for bank in row['pool']['banks']:
        rsp.expect(bank, opponent='self@0', group='all', pending=None)
    require(all(math.isfinite(row[k]) for k in ('policy_loss', 'value_loss', 'kl', 'entropy',
                'gradient_norm', 'clip_fraction', 'mean_reward', 'learning_rate', 'learner_sps'))
            and math.isclose(row['learning_rate'], expected, rel_tol=1e-6), 'bad training diagnostics')


def monitor(job):
    expected = rate(job)
    return patch.object(rsp, 'check_row', lambda row, step: check_row(row, step, expected))


def progress(plan, job, dest):
    original = PROGRESS(plan, job, dest)
    def check(pid):
        with monitor(job):
            return original(pid)
    return check


def receipt(plan, job, dest):
    with monitor(job):
        return RECEIPT(plan, job, dest)


def spec():
    ref = o.br.prior()
    for name, sha in PROOF.items():
        require(digest(A/name/('receipt.json' if name.startswith('kc') else 'complete.json')) == sha, name)
    require(digest(A/'kc15/score.json') == SCORE, 'KC15 score')
    result = o.read(A/'kc15/score.json')
    require(result['passed'] == dict(mixed=False, coverage=False) and not result['allocation']
            and result['nominee'] is None, 'KC15 gates')
    require(digest(o.PARENT) == o.IDENTITY['sha256'] and
            digest(Path(str(o.PARENT)+'.json')) == o.IDENTITY['metadata_sha256'], 'parent')
    require(digest(prior.OUT/'plan.json') == o.read(prior.OUT/'complete.json')['allocation'], 'KS08 plan')
    parent = o.read(prior.OUT/'plan.json')['spec']
    tabs = tables()
    require(parent['tables'] == prior.tables() and tabs['standard'] == tabs['mixed'] == parent['tables']['mixed']
            and tabs['ordinary'] == parent['tables']['ordinary'], 'assignment')
    sources = dict(parent['sources'])
    require(all(digest(ROOT/path) == sha for path, sha in sources.items()), 'upstream sources')
    for name in ('KS09.md', 'ks09.py', 'ks09_counts.py', 'test_ks09.py', 'test_ks09_counts.py'):
        sources[str((HERE/name).relative_to(ROOT))] = digest(HERE/name)
    trials = t.jobs(False)
    require([j['name'] for j in trials] == list(ARMS) and
            all(j['updates']*rsp.BATCH == rsp.STEPS == SCHEDULE for j in trials)
            and 3*SCHEDULE < 2**31, 'budget')
    return dict(protocol='KS09', trials=trials, canary=[], environment=rsp.TRAIN_ENV,
                configs={j['name']:o.design.pin(t.config(j)) for j in trials},
                tables=tabs, proof=PROOF, score=SCORE, sources=sources,
                proposal=dict(parent=o.IDENTITY, trials=ref['trials']))


@contextmanager
def bind():
    with patch.multiple(o, FILE=FILE, OUT=OUT, ARMS=ARMS, SEED=SEED, PROOF=PROOF, rows=rows), \
            patch.object(o, 'spec', spec), patch.multiple(t, jobs=jobs, config=config), \
            patch.multiple(o.audit, progress=progress, receipt=receipt), patch.object(rsp, 'STEPS', SCHEDULE):
        require(o.dc.audit is o.audit and o.audit.rsp is rsp and o.main.__globals__['spec'] is spec, 'binding')
        yield


if __name__ == '__main__':
    mode = sys.argv[1]
    require(mode in ('check', 'verify', 'resolve', 'run', 'launch'), 'mode')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == ('0' if mode in ('launch', 'run') else ''), 'device')
    if mode == 'launch':
        require(not OUT.exists() and not OUT.is_symlink(), 'reserved')
    with bind():
        o.main()

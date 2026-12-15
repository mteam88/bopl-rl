"""Independent CPU checks for the three closed KS09 jobs and their recorded rates."""
from copy import deepcopy
import json
import math
import os
from statistics import fmean
import sys

import ks08_counts as prior
from ks08_counts import A, OUTPUTS, STEPS, digest, old, prev, read, roll_counts, sha, verify_banks

ROOT = A/'ks09'
SEED = 165047
BUDGET = dict(mixed=28000, ordinary=28000, standard=28000)
RATES = dict(mixed=3e-5, ordinary=3e-5, standard=2e-5)
PRIOR = '5815e1eaa4e7a8b165c6c139f54a46f4dfe2258d21192ec406d5b629ce3bd343'
RECEIPT = 'af2ee7d3b91b178b7c368baad03d4fd733a37d17c98868b4e0c37fbddd1aedb7'
SCORE = '7de22e181b32632696bf8f238a08b844529b849010b9359598d7d24244cb62ca'


def baseline():
    assert sha(prior.ROOT/'complete.json') == PRIOR
    assert sha(A/'kc15/receipt.json') == RECEIPT and sha(A/'kc15/score.json') == SCORE
    done = read(prior.ROOT/'complete.json')
    assert sha(prior.ROOT/'plan.json') == done['allocation']
    plan = read(prior.ROOT/'plan.json')
    assert plan['pin'] == digest(plan['spec']) and plan['spec']['protocol'] == 'KS08'
    folder = prior.ROOT/'mixed'
    assert sha(folder/'receipt.json') == done['records']['mixed']
    config = folder/'train/config.json'
    assert sha(config) == read(folder/'receipt.json')['outputs']['train/config.json']
    cfg = read(config)
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None)
    assert digest(cfg) == plan['spec']['configs']['mixed']
    return plan['spec'], cfg


def assignments(tables, base):
    assert tables == dict(mixed=base['mixed'], ordinary=base['ordinary'], standard=base['mixed'])


def expected_config(template, path, table):
    cfg = deepcopy(template)
    train = cfg['native']['train']
    assert cfg['optimizer'] == 'muon-adamw' and cfg['learning_rate_schedule'] == 'constant'
    assert train['learning_rate'] == 2e-5 and cfg['adam_lr'] == 1e-5
    assert train['anneal_lr'] == 0 and train['adam_lr_scale'] == .5
    for part in (cfg, cfg['native'], cfg['native']['env'], train, cfg['selfplay']):
        assert part['seed'] == prior.SEED
        part['seed'] = SEED
    train['learning_rate'] = RATES[path.name]
    cfg['adam_lr'] = RATES[path.name]/2
    cfg['loadouts'].update(lineups=table, set_file=str(path/'lineups.txt'))
    return cfg


def metrics(rows, name, matches):
    """Each metric has equal weight. Only the base rate has direct telemetry."""
    updates = [1, *range(100, BUDGET[name]+1, 100)]
    assert len(rows) == len(updates) == 281 and rows[-1]['matches'] == matches
    for row, update in zip(rows, updates, strict=True):
        n = update*24576
        assert (row['update'], row['learner_steps'], row['step'], row['native_agent_steps']) == (
            update, n, 2*n, 3*n)
        assert math.isclose(row['learning_rate'], RATES[name], rel_tol=1e-6)
        assert math.isfinite(row['kl']) and 0 <= row['clip_fraction'] <= 1
    return dict(records=len(rows), observed_learning_rate_mean=fmean(x['learning_rate'] for x in rows),
                configured_adam_lr=RATES[name]/2, mean_kl=fmean(x['kl'] for x in rows),
                mean_clip_fraction=fmean(x['clip_fraction'] for x in rows))


def read_metrics(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def audit(pin, seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    close = ROOT/'complete.json'
    assert sha(close) == seal
    done = read(close)
    assert set(done) == {'allocation', 'records'} and set(done['records']) == set(BUDGET)
    assert sha(ROOT/'plan.json') == done['allocation']
    plan = read(ROOT/'plan.json')
    spec = plan['spec']
    assert digest(spec) == plan['pin'] == pin and spec['protocol'] == 'KS09'
    base, template = baseline()
    assert plan['upstream'] == spec['proof'] == dict(base['proof'], ks08=PRIOR, kc15=RECEIPT)
    assert spec['score'] == SCORE and spec['proposal']['parent'] == base['proposal']['parent']
    assert spec['environment'] == base['environment'] and set(spec['configs']) == set(BUDGET)
    assignments(spec['tables'], base['tables'])
    arms, weights = {}, set()
    for job, name in zip(spec['trials'], BUDGET, strict=True):
        assert (job['name'], job['seed'], job['updates']) == (name, SEED, BUDGET[name])
        path = ROOT/name
        assert sha(path/'receipt.json') == done['records'][name]
        rec = read(path/'receipt.json')
        assert (rec['pin'], rec['seed'], rec['updates']) == (pin, SEED, BUDGET[name])
        assert rec['learner_steps'] == BUDGET[name]*24576 == STEPS
        assert rec['physical_steps'] == 2*STEPS and rec['padded_steps'] == 3*STEPS
        assert rec['outputs'].keys() == OUTPUTS
        assert all(sha(path/k) == v for k, v in rec['outputs'].items())
        table = spec['tables'][name]
        cfg = expected_config(template, path, table)
        assert digest(cfg) == spec['configs'][name]
        assert rec['initial']['sha256'] == spec['proposal']['parent']['sha256']
        first = old.checkpoint(path, rec, cfg, 'initial', 0)
        cfg.update(evaluation_baseline=first, evaluation_baseline_identity=rec['initial'])
        assert read(path/'train/config.json') == cfg
        assert old.checkpoint(path, rec, cfg, 'endpoint', 2*STEPS) == rec['path']
        assert rec['initial']['sha256'] != rec['endpoint']['sha256']
        weights.add(rec['endpoint']['sha256'])
        witness = read(path/'witness.json')
        verify_banks(read(path/'train/pool/state.json'), witness, rec, first)
        stats = metrics(read_metrics(path/'train/metrics.jsonl'), name, rec['matches'])
        group = arms[name] = prev.summarize(path, job, table)
        group['metrics'] = stats
        group['momentum'] = old.optimizer(path, rec)
        group['roll_orders'] = roll_counts(table, witness['exposure'])
        for field in ('rows', 'games', 'witnessed', 'inferred'):
            total = sum(x[k][field] for x in group['roll_orders'] for k in ('counter', 'random'))
            assert total == group['families']['roll'][field]
    assert len(weights) == len(BUDGET) and sha(close) == seal and sha(ROOT/'plan.json') == done['allocation']
    return dict(pin=pin, seal=seal, arms=arms)


if __name__ == '__main__':
    print(json.dumps(audit(*sys.argv[1:]), indent=2, allow_nan=False))

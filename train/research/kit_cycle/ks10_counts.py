"""Rebuild KS10 from closed inputs, verifying each matched assignment independently."""
from collections import Counter
from copy import deepcopy
import json
import os
import sys

import ks09_counts as prior
from ks07_counts import A, BOW, COUNTERS, OUTPUTS, ROLL, STEPS, digest, prev, read, sha
from ks08_counts import old, verify_banks

ROOT = A/'ks10'
SEED = 173113
BUDGET = dict(mixed=28000, ordinary=28000, standard=28000)
PRIOR = '7331e2516c05459793052f5ed131bf751e6a534892a8a8bdedf90dc42ec34e83'
RECEIPT = 'fb37620a65baef0840d8387f9d12b47015188e0f960f7afba7adc4a6f5801496'
SCORE = 'c4e21134d27eb3cfe3352f4e3588c301696863dbe73b0dc0a4d13dc69f99b348'
POOL = '9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f'


def baseline():
    assert sha(A/'kc16/receipt.json') == RECEIPT and sha(A/'kc16/score.json') == SCORE
    assert sha(prior.ROOT/'complete.json') == PRIOR
    done = read(prior.ROOT/'complete.json')
    assert sha(prior.ROOT/'plan.json') == done['allocation']
    plan = read(prior.ROOT/'plan.json')
    assert plan['pin'] == digest(plan['spec']) and plan['spec']['protocol'] == 'KS09'
    folder = prior.ROOT/'standard'
    assert sha(folder/'receipt.json') == done['records']['standard']
    config = folder/'train/config.json'
    assert sha(config) == read(folder/'receipt.json')['outputs']['train/config.json']
    cfg = read(config)
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None)
    assert digest(cfg) == plan['spec']['configs']['standard']
    return plan['spec'], cfg


def assignments(tables, base):
    assert set(tables) == set(BUDGET) and tables['standard'] == base['standard'] == base['mixed']
    assert sha(A/'ks03/complete.json') == POOL
    assert sha(A/'ks03/plan.json') == read(A/'ks03/complete.json')['allocation']
    joint = read(A/'ks03/plan.json')['spec']['tables']['joint']
    excluded = {tuple(sorted(r[3:])) for r in base['mixed']}
    pool = {tuple(r[3:]) for r in joint if tuple(sorted(r[3:])) not in excluded}
    assert len(excluded) == 194 and len(pool) == len({tuple(sorted(x)) for x in pool}) == 96
    ordered = sorted(pool, key=lambda x:digest(['KS10', x]))
    changed = Counter()
    for i, row in enumerate(base['mixed']):
        kit, enemy = tuple(row[:3]), row[3:]
        if (kit in ROLL and tuple(enemy) == COUNTERS[1]) or (kit in BOW and tuple(enemy) == COUNTERS[0]):
            enemy = list(ordered[sum(changed.values())])
            changed[kit] += 1
        for arm in ('mixed', 'ordinary'):
            assert len(tables[arm]) == 256 and tables[arm][i] == base[arm][i][:3]+enemy
    assert changed == {kit:2 for kit in ROLL+BOW}


def expected_config(template, path, table):
    cfg = deepcopy(template)
    train = cfg['native']['train']
    assert train['learning_rate'] == 2e-5 and cfg['adam_lr'] == 1e-5
    assert train['anneal_lr'] == 0 and train['adam_lr_scale'] == .5
    for part in (cfg, cfg['native'], cfg['native']['env'], train, cfg['selfplay']):
        assert part['seed'] == prior.SEED
        part['seed'] = SEED
    cfg['loadouts'].update(lineups=table, set_file=str(path/'lineups.txt'))
    return cfg


def order_counts(table, exposure, family):
    index = ('roll', 'bow').index(family)
    result = []
    for kit in (ROLL, BOW)[index]:
        groups = dict(own=[], displaced=[], random=[])
        for i, row in enumerate(table):
            if tuple(row[:3]) != kit:
                continue
            enemy = tuple(row[3:])
            key = 'random' if enemy not in COUNTERS else 'own' if enemy == COUNTERS[index] else 'displaced'
            groups[key].append(i)
        cells = {}
        for label, indices in groups.items():
            seen, extra = (sum(sum(exposure[k][i]) for i in indices)
                           for k in ('boundary_witnessed', 'reconstruction_only'))
            cells[label] = dict(rows=len(indices), witnessed=seen, inferred=extra, games=seen+extra)
        result.append(dict(kit=list(kit), groups=cells))
    return result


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
    assert digest(spec) == plan['pin'] == pin and spec['protocol'] == 'KS10'
    base, template = baseline()
    assert plan['upstream'] == spec['proof'] == dict(base['proof'], ks03=POOL, ks09=PRIOR, kc16=RECEIPT)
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
        group = arms[name] = prev.summarize(path, job, table)
        # All three use the original-rate template and budget of KS09 standard.
        group['metrics'] = prior.metrics(prior.read_metrics(path/'train/metrics.jsonl'), 'standard', rec['matches'])
        group['momentum'] = old.optimizer(path, rec)
        for family in ('roll', 'bow'):
            orders = group[family+'_orders'] = order_counts(table, witness['exposure'], family)
            for field in ('rows', 'games', 'witnessed', 'inferred'):
                total = sum(g[field] for row in orders for g in row['groups'].values())
                assert total == group['families'][family][field]
    assert len(weights) == 3 and sha(close) == seal and sha(ROOT/'plan.json') == done['allocation']
    return dict(pin=pin, seal=seal, arms=arms)


if __name__ == '__main__':
    print(json.dumps(audit(*sys.argv[1:]), indent=2, allow_nan=False))

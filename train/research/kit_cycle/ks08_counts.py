"""KS08 CPU closure audit. Independently check the fixed Roll assignments and exposure."""
from collections import Counter
from copy import deepcopy
import json
import os
import sys

import ks07_counts as old
from ks07_counts import A, COUNTERS, OUTPUTS, ROLL, STEPS, digest, prev, read, sha

ROOT = A/'ks08'
SEED = 156731
BUDGET = dict(mixed=28000, ordinary=28000, coverage=28000)
PRIOR = '4f5e7ce5a578f0b1a3753709b5c4bc5757a05f4516999d47b4ace4705c4848e8'
RECEIPT = 'e350bc7799e2dea6a5d570e85fdc3b3d974b78c956afe20257a29767d846949b'
SCORE = 'b1a78cb7165a90b4594db76752503451789b439fa4687a23dca4ca504bd2b50a'
COVERAGE = '7fd9fefcbf799feaa38d922afa644e25995c6065ed2d1f8e5f5506a67da264df'


def baseline():
    assert sha(old.ROOT/'complete.json') == PRIOR
    assert sha(A/'kc13/receipt.json') == RECEIPT and sha(A/'kc13/score.json') == SCORE
    done = read(old.ROOT/'complete.json')
    assert sha(old.ROOT/'plan.json') == done['allocation']
    plan = read(old.ROOT/'plan.json')
    assert plan['pin'] == digest(plan['spec']) and plan['spec']['protocol'] == 'KS07'
    path = old.ROOT/'mixed'
    assert sha(path/'receipt.json') == done['records']['mixed']
    config = path/'train/config.json'
    assert sha(config) == read(path/'receipt.json')['outputs']['train/config.json']
    cfg = read(config)
    cfg.update(evaluation_baseline=None, evaluation_baseline_identity=None)
    assert digest(cfg) == plan['spec']['configs']['mixed']
    return plan['spec'], cfg


def assignments(tables, prior):
    assert set(tables) == set(BUDGET)
    assert all(tables[key] == prior[key] for key in ('mixed', 'ordinary'))
    eligible = Counter()
    for before, after in zip(prior['mixed'], tables['coverage'], strict=True):
        if tuple(before[:3]) in ROLL and tuple(before[3:]) not in COUNTERS:
            assert after[3:] == before[3:]
            eligible[tuple(after[:3])] += 1
        else:
            assert before == after
    assert eligible == {order: 12 for order in ROLL}
    assert digest(tables['coverage']) == COVERAGE


def expected_config(template, path, table):
    cfg = deepcopy(template)
    for part in (cfg, cfg['native'], cfg['native']['env'], cfg['native']['train'], cfg['selfplay']):
        assert part['seed'] == old.SEED
        part['seed'] = SEED
    cfg['loadouts'].update(lineups=table, set_file=str(path/'lineups.txt'))
    return cfg


def roll_counts(table, exposure):
    """Count completed games by defender class. Coverage uses assigned opposing IDs."""
    result = []
    for order in ROLL:
        row = dict(order=list(order))
        for label, counter in [('random', False), ('counter', True)]:
            indices = [i for i, pair in enumerate(table) if tuple(pair[:3]) == order
                       and (tuple(pair[3:]) in COUNTERS) == counter]
            witnessed = sum(sum(exposure['boundary_witnessed'][i]) for i in indices)
            inferred = sum(sum(exposure['reconstruction_only'][i]) for i in indices)
            ids = {ability for i in indices for ability in table[i][3:]}
            row[label] = dict(rows=len(indices), defender_ids=len(ids), games=witnessed+inferred,
                              witnessed=witnessed, inferred=inferred)
        result.append(row)
    return result


def verify_banks(state, witness, rec, first):
    assert witness['loads'] == [first, first] and witness['updates'] == rec['updates']
    pool = state['pool']
    assert not pool['picks'] and [x['path'] for x in pool['pool']] == [first]
    assert len(pool['banks']) == 2 and [b['hist_n'] for b in pool['banks']] == rec['bank_games']
    assert sum(rec['bank_games']) == state['counts']['matches'] == rec['matches']
    assert state['counts']['learner_steps'] == STEPS
    for bank in pool['banks']:
        assert bank['cur_opp_path'] == first and bank['pending_opp_path'] is None
        assert bank['opp_started_step'] == 0 and bank['group'] == 'all'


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
    assert digest(spec) == plan['pin'] == pin and spec['protocol'] == 'KS08'
    assert plan['upstream'] == spec['proof'] and spec['proof']['ks07'] == PRIOR
    assert spec['proof']['kc13'] == RECEIPT and spec['score'] == SCORE
    prior, template = baseline()
    assert spec['proposal']['parent'] == prior['proposal']['parent']
    assert spec['environment'] == prior['environment']
    assignments(spec['tables'], prior['tables'])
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
        group['momentum'] = old.optimizer(path, rec)
        group['roll_orders'] = roll_counts(table, witness['exposure'])
        for field in ('rows', 'games', 'witnessed', 'inferred'):
            total = sum(x[k][field] for x in group['roll_orders'] for k in ('counter', 'random'))
            assert total == group['families']['roll'][field]
    assert len(weights) == len(BUDGET) and sha(close) == seal and sha(ROOT/'plan.json') == done['allocation']
    return dict(pin=pin, seal=seal, arms=arms)


if __name__ == '__main__':
    print(json.dumps(audit(*sys.argv[1:]), indent=2, allow_nan=False))

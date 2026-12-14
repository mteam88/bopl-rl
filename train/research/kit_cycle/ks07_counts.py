"""Independent KS07 closure and training exposure check. CPU, closed studies only."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
import os
import sys

import rehearsal_counts as prev
from order_counts import A, read, sha

ROOT = A/'ks07'
PRIOR = '8dd45b94442f0e868d84f956dd3099a18a16557411b623a9c556f0f9c10b1149'
SEED = 149021
BUDGET = dict(mixed=28000,ordinary=28000,targeted=28000)
STEPS = 688128000
ROLL = tuple(permutations((16,28,14)))
BOW = tuple(permutations((4,37,26)))
COUNTERS = ((3,2,10),(4,2,30))
OUTPUTS = {'counts.jsonl','deals.bin','lineups.txt','train.log','witness.json',
           'train/config.json','train/metrics.jsonl','train/pool.jsonl','train/pool/state.json',
           'train/result.json','train/status.json','train/style.bin'}


def digest(obj):
    raw = json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    return sha256(raw.encode()).hexdigest()


def baseline():
    root = A/'ks06'
    assert sha(root/'complete.json')==PRIOR
    done = read(root/'complete.json')
    assert sha(root/'plan.json')==done['allocation']
    plan = read(root/'plan.json')
    assert plan['pin']==digest(plan['spec']) and plan['spec']['protocol']=='KS06'
    path = root/'mixed'
    assert sha(path/'receipt.json')==done['records']['mixed']
    config = path/'train/config.json'
    assert sha(config)==read(path/'receipt.json')['outputs']['train/config.json']
    cfg = read(config)
    cfg.update(evaluation_baseline=None,evaluation_baseline_identity=None)
    assert digest(cfg)==plan['spec']['configs']['mixed']
    return plan['spec'],cfg


def assignments(tables,old):
    assert set(tables)==set(BUDGET)
    for key in ('mixed','ordinary'):
        assert tables[key]==old[key]
    table = tables['targeted']
    assert Counter(prev.families(table))==dict(roll=72,bow=120,brawl=32,other=32)
    # Read the KS06 mixed column once in its sealed order. Each Roll order
    # gives up three ordinary defenders and one designated film counter.
    used = Counter()
    for x,y in zip(old['mixed'],table,strict=True):
        left,right = tuple(x[:3]),tuple(x[3:])
        expected = left
        if left in ROLL:
            j = ROLL.index(left)
            if right==COUNTERS[j%2] or right not in COUNTERS:
                counter = right in COUNTERS
                if used[j,counter] < (1 if counter else 3):
                    used[j,counter] += 1
                    expected = BOW[3+j%3]
        assert y==[*expected,*right]
    assert sum(used.values())==24
    assert digest(table)=='e8c3356b27bcc7ac4cf90617e244d15221f0d587f3d0f71c8fb443c632ff6701'


def expected_config(template,path,table):
    cfg = deepcopy(template)
    for part in (cfg,cfg['selfplay'],cfg['native'],cfg['native']['env'],cfg['native']['train']):
        assert part['seed']==141619
        part['seed'] = SEED
    cfg.update(steps=2*STEPS,learner_steps=STEPS)
    cfg['native']['train']['total_timesteps'] = 3*STEPS
    cfg['fixes']['schedule_steps'] = STEPS
    cfg['selfplay'].update(min_games=STEPS+1,snapshot_interval=STEPS+1,opponent_timeout=STEPS+1)
    cfg['loadouts'].update(lineups=table,set_file=str(path/'lineups.txt'))
    return cfg


def checkpoint(path,rec,cfg,which,steps):
    file = path/'train/checkpoints'/f'policy-{steps:09d}.bin'
    side = file.with_suffix('.bin.json')
    assert sha(file)==rec[which]['sha256'] and sha(side)==rec[which]['metadata_sha256']
    meta = read(side)
    assert meta['weights_sha256']==rec[which]['sha256'] and meta['config']==cfg
    assert meta['step']==steps and meta['learner_steps']==steps//2
    return str(file)


def optimizer(path,rec):
    state = read(path/'train/pool/state.json')
    assert state['checkpoint']==rec['path'] and state['update_index']==rec['updates']
    assert state['global_step']==rec['padded_steps']
    file = path/'train/pool'/f"momentum-{rec['physical_steps']:09d}.bin"
    assert state['momentum']==str(file) and file.is_file() and not file.is_symlink()
    # The closure binds the state pointer. This records the observed bytes
    # separately without claiming a prior digest or interpreting the format.
    return dict(path=str(file),size_bytes=file.stat().st_size,sha256=sha(file))


def bow_counts(path,table):
    witness = read(path/'witness.json')['exposure']
    result = []
    for order in BOW:
        indices = [j for j,row in enumerate(table) if tuple(row[:3])==order]
        def count(key):
            return sum(sum(witness[key][j]) for j in indices)
        seen,extra = count('boundary_witnessed'),count('reconstruction_only')
        result.append(dict(order=list(order),rows=len(indices),games=seen+extra,witnessed=seen,inferred=extra))
    return result


def audit(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
    close = ROOT/'complete.json'
    assert sha(close)==seal
    done = read(close)
    assert set(done)=={'allocation','records'} and set(done['records'])==set(BUDGET)
    assert sha(ROOT/'plan.json')==done['allocation']
    plan = read(ROOT/'plan.json')
    spec = plan['spec']
    assert digest(spec)==plan['pin']==pin and spec['protocol']=='KS07'
    assert plan['upstream']==spec['proof'] and spec['proof']['ks06']==PRIOR
    old,template = baseline()
    assert spec['proposal']['parent']==old['proposal']['parent'] and spec['environment']==old['environment']
    assignments(spec['tables'],old['tables'])
    arms,weights = {},set()
    for job,name in zip(spec['trials'],BUDGET,strict=True):
        assert (job['name'],job['seed'],job['updates'])==(name,SEED,BUDGET[name])
        path = ROOT/name
        assert sha(path/'receipt.json')==done['records'][name]
        rec = read(path/'receipt.json')
        assert (rec['pin'],rec['seed'],rec['updates'])==(pin,SEED,BUDGET[name])
        assert rec['learner_steps']==BUDGET[name]*24576==STEPS
        assert rec['physical_steps']==2*STEPS and rec['padded_steps']==3*STEPS
        assert len(rec['bank_games'])==2 and sum(rec['bank_games'])==rec['matches']
        assert rec['outputs'].keys()==OUTPUTS
        assert all(sha(path/k)==v for k,v in rec['outputs'].items())
        table = spec['tables'][name]
        cfg = expected_config(template,path,table)
        assert digest(cfg)==spec['configs'][name]
        assert rec['initial']['sha256']==spec['proposal']['parent']['sha256']
        first = checkpoint(path,rec,cfg,'initial',0)
        cfg.update(evaluation_baseline=first,evaluation_baseline_identity=rec['initial'])
        assert read(path/'train/config.json')==cfg
        assert checkpoint(path,rec,cfg,'endpoint',2*STEPS)==rec['path']
        assert rec['initial']['sha256']!=rec['endpoint']['sha256']
        weights.add(rec['endpoint']['sha256'])
        group = arms[name] = prev.summarize(path,job,table)
        group['momentum'] = optimizer(path,rec)
        group['bow_orders'] = bow_counts(path,table)
        for field in ('rows','games','witnessed','inferred'):
            assert sum(x[field] for x in group['bow_orders'])==group['families']['bow'][field]
    assert len(weights)==len(BUDGET) and sha(close)==seal and sha(ROOT/'plan.json')==done['allocation']
    return dict(pin=pin,seal=seal,arms=arms)


if __name__=='__main__':
    print(json.dumps(audit(*sys.argv[1:]),indent=2,allow_nan=False))

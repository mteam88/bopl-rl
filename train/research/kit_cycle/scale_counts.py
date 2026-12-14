"""Read-only KS06 deal and budget audit. Use the externally recorded pin and seal."""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import os
import sys

import rehearsal_counts as prev
from order_counts import A, read, sha

ROOT = A/'ks06'
PRIOR = '184ab4d3eb20e64826fff37f210cdfb8240ccad4aedea3bd1fde40f743f0ff20'
BUDGET = dict(mixed=20000,ordinary=20000,roll=10000,bow=10000)


def assignments(tables,old):
    assert set(tables)==set(BUDGET)
    prev.assignments(old)
    for key in ('mixed','ordinary'):
        assert tables[key]==old[key]
    film = {name:list(permutations(prev.KITS[name][0])) for name in ('roll','bow')}
    for name,orders in film.items():
        tab = tables[name]
        assert Counter(prev.families(tab))=={name:192,'brawl':32,'other':32}
        for x,y in zip(tab,old['mixed'],strict=True):
            assert x[3:]==y[3:]
            match = [group.index(tuple(y[:3])) for group in film.values() if tuple(y[:3]) in group]
            if match:
                assert tuple(x[:3])==orders[match[0]]
            else:
                assert x==y
        for order in orders:
            opponents = Counter(tuple(x[3:]) for x in tab if tuple(x[:3])==order)
            assert opponents.total()==32 and opponents[3,2,10]==opponents[4,2,30]==4


def audit(pin,seal):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU with assertions required')
    close = ROOT/'complete.json'
    assert sha(close)==seal and sha(A/'ks05/complete.json')==PRIOR
    assert sha(A/'ks05/plan.json')==read(A/'ks05/complete.json')['allocation']
    done = read(close)
    assert sha(ROOT/'plan.json')==done['allocation']
    plan = read(ROOT/'plan.json')
    spec = plan['spec']
    raw = json.dumps(spec,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n'
    assert sha256(raw.encode()).hexdigest()==plan['pin']==pin and spec['protocol']=='KS06'
    assignments(spec['tables'],read(A/'ks05/plan.json')['spec']['tables'])
    assert set(done['records'])==set(BUDGET)
    groups,weights = {},set()
    for job,name in zip(spec['trials'],BUDGET,strict=True):
        assert job['name']==name and job['seed']==141619 and job['updates']==BUDGET[name]
        path = ROOT/name
        assert sha(path/'receipt.json')==done['records'][name]
        rec = read(path/'receipt.json')
        n = BUDGET[name]*24576
        assert (rec['pin'],rec['seed'],rec['updates'],rec['learner_steps'])==(pin,141619,BUDGET[name],n)
        assert {'deals.bin','witness.json','lineups.txt','train/config.json'}<=rec['outputs'].keys()
        assert all(sha(path/k)==v for k,v in rec['outputs'].items())
        cfg = read(path/'train/config.json')
        assert cfg['fixes']['schedule_steps']==491520000
        assert all(cfg['selfplay'][k]==491520001 for k in ('min_games','opponent_timeout','snapshot_interval'))
        assert cfg['learner_steps']==n and cfg['steps']==2*n and cfg['native']['train']['total_timesteps']==3*n
        for label,steps in [('initial',0),('endpoint',2*n)]:
            f = path/'train/checkpoints'/f'policy-{steps:09d}.bin'
            side = f.with_suffix('.bin.json')
            assert sha(f)==rec[label]['sha256']==read(side)['weights_sha256']
            assert sha(side)==rec[label]['metadata_sha256'] and read(side)['step']==steps
        assert rec['initial']['sha256']==spec['proposal']['parent']['sha256']
        assert rec['path']==str(f) and rec['initial']['sha256']!=rec['endpoint']['sha256']
        weights.add(rec['endpoint']['sha256'])
        groups[name] = prev.summarize(path,job,spec['tables'][name])
    assert len(weights)==4 and sha(close)==seal
    return dict(pin=pin,seal=seal,arms=groups)


if __name__=='__main__':
    print(json.dumps(audit(*sys.argv[1:]),indent=2,allow_nan=False))

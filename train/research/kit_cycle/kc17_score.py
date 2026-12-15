"""KC17 paired screens for validated panels. No nomination from either panel alone."""
from collections import defaultdict
from math import lcm
from unittest.mock import patch

import numpy as np

import kc12_score as main
import kc11_score as base
from kc09_score import FIELDS, need, contrast
from kc17_design import COUNTER, MAPS, ORDERS, PAIR, PILOTS, RIVALS, displaced_panel
from kc_retention import estimate, interval

REFERENCES = ('ordinary','student','pair','higher','original')


def combine(cells, labels):
    """Equally weight families with complete but differently sized map clusters."""
    parts = [cells[key] for key in labels]
    size = lcm(*(n for _,_,n in parts))
    raw, late = (sum(row[j]*(size//row[2]) for row in parts) for j in (0,1))
    return raw, late, size*len(parts)


def difference(cell, ref):
    raw, _, _ = cell
    return raw[PILOTS.index('mixed')]-raw[PILOTS.index(ref)]


def clears(cell, ref, minimum=None, lower=False):
    x = difference(cell,ref)
    total = int(x.sum())
    if minimum is None:
        return total > 0
    if 50*total < minimum*MAPS*cell[2]:
        return False
    if not lower:
        return True
    variance = MAPS*int(x@x)-total**2
    return total > 0 and (50*total)**2*(MAPS-1) > 98**2*variance


def main_rules(cells):
    targets = combine(cells, ['roll/random','bow/random'])
    stripped = combine(cells, ['roll/random','bow/random','other'])
    rules = {}

    def add(label, cell, ref, minimum=None, lower=False):
        rules[f'{label}/{ref}'] = clears(cell,ref,minimum,lower)

    add('primary',targets,'standard',1,True)
    add('overall',cells['overall'],'standard')
    for family in ORDERS:
        add(family+'/random',cells[family+'/random'],'standard')
        add(family+'/counter',cells[family+'/counter'],'standard',-2)
        add(family,cells[family],'founder',0)
    for ref in ('ordinary','kc05','blend'):
        add('overall',cells['overall'],ref,3,True)
        for rival in RIVALS:
            add('overall/'+rival,cells['overall/'+rival],ref)
    for ref in ('student','pair','prior','previous','higher','original'):
        add('overall',cells['overall'],ref)
    for ref in REFERENCES:
        add('without_counters',stripped,ref)
    for key in ('other','brawl','brawl/all'):
        for ref in ('founder','ordinary'):
            add(key,cells[key],ref,-2)

    def effects(cell):
        return {ref:contrast(difference(cell,ref),cell[2]) for ref in PILOTS}
    return dict(rules=rules, random_pp=effects(targets), without_counters_pp=effects(stripped))


def random_rivals(data):
    """Pool both seats within each map. Pair residuals before calculating uncertainty."""
    results = {}
    for rival in RIVALS:
        stats = results[rival] = {}
        for family in ORDERS:
            a,b = data[family,rival]
            counts = a[:,0]
            need(np.array_equal(counts,b[:,0]) and int((counts == 12).sum()) == 62 and
                 int((counts == 24).sum()) == 62, 'random rival support')
            mean, residual = estimate(counts,50*(a[:,1]-b[:,1]))
            stats[family] = mean,residual
        mean = sum(v[0] for v in stats.values())/2
        residual = sum(v[1] for v in stats.values())/2
        stats['targets'] = mean,residual
        results[rival] = {key:interval(*row) for key,row in stats.items()}
    return results


def primary_panel(stream):
    data = defaultdict(lambda:np.zeros((2,MAPS,2),dtype=np.int64))

    def collect():
        for family, actor, rival, rows in stream:
            yield family,actor,rival,rows
            if family in ORDERS and actor in PAIR:
                for row in rows:
                    other = row['kits'][:3] if row['side'] else row['kits'][3:]
                    if tuple(other) != COUNTER[family]:
                        x = data[family,rival][PAIR.index(actor),row['map']]
                        x[0] += 1
                        x[1] += {'a':1,'draw':0,'b':-1}[row['outcome']]

    with patch.multiple(main, PILOTS=PILOTS, CANDIDATES=PAIR, RIVALS=RIVALS,
                        interactions=lambda _: {}, gates=main_rules):
        result = main.score(collect())
    result.pop('interactions')
    rivals = result['random_rival_pp'] = random_rivals(data)
    for rival in RIVALS:
        result['rules']['random/'+rival+'/standard'] = rivals[rival]['targets'][0] > 0
    need(abs(sum(v['targets'][0] for v in rivals.values())/2-result['random_pp']['standard'][0]) < 1e-10,
         'primary reconciliation')
    return result


def displaced_score(stream):
    records = defaultdict(lambda:np.zeros((2,MAPS,len(FIELDS)),dtype=np.int64))
    for batch, fixture in zip(stream,displaced_panel(),strict=True):
        family, actor, rival, rows = batch
        name, f, a, r, kw = fixture
        need((family,actor,rival) == (f,a,r) and len(rows) == 2*MAPS, 'displaced batch')
        order = int(name.split('_')[2])
        maps = np.random.default_rng(kw['seed_base'] ^ 0x5a5a5a5a).permutation(MAPS)
        for i,row in enumerate(rows):
            j,side = divmod(i,2)
            m = int(maps[j])
            left,right = kw['a_kits'][j],kw['b_kits'][j]
            need((row['map'],row['seed'],row['pair'],row['side']) == (m,kw['seed_base']+j,j,side) and
                 row['a_kit'] == left and row['kits'] == (right+left if side else left+right), 'displaced world')
            tick = row['ticks']
            need(type(tick) is int and 1 <= tick <= 10800 and row['outcome'] in ('a','b','draw'), 'result')
            outcome = ('a','b','draw').index(row['outcome'])
            for label in (family,f'{family}/{rival}',f'{family}/order{order}',f'{family}/{rival}/order{order}',
                          f'{family}/seat{side}'):
                x = records[label][PAIR.index(actor),m]
                x[outcome] += 1
                if tick <= 600:
                    x[3+outcome] += 1
                if tick >= 6960:
                    x[6+outcome] += 1
                if tick == 10800:
                    x[9] += 1
    need(len(records) == 46, 'displaced coverage')
    with patch.multiple(base,PILOTS=PAIR,CANDIDATES=('mixed',)):
        return {key:base.summarize([row])[0] for key,row in records.items()}


def decision(panel, displaced):
    """Call only after both closures and their raw game checks have passed."""
    rules = dict(panel['rules'])
    expected = {'primary/standard','overall/standard'}
    expected.update(f'{f}/{suffix}' for f in ORDERS for suffix in ('random/standard','counter/standard','founder'))
    expected.update(f'overall/{r}/{a}' for r in RIVALS for a in ('ordinary','kc05','blend'))
    expected.update(f'overall/{a}' for a in ('ordinary','kc05','blend','student','pair','prior','previous','higher','original'))
    expected.update(f'without_counters/{a}' for a in REFERENCES)
    expected.update(f'{f}/{a}' for f in ('other','brawl','brawl/all') for a in ('founder','ordinary'))
    expected.update(f'random/{r}/standard' for r in RIVALS)
    need(set(rules) == expected and all(type(x) is bool for x in rules.values()), 'main rules')
    for family in ORDERS:
        row = displaced[family]
        need(all(row[k]['games'] == 2976 for k in PAIR), 'displaced coverage')
        rules[family+'/displaced/standard'] = row['mixed']['minus_pp']['standard'][0] >= -2
    failures = sorted(k for k,v in rules.items() if not v)
    primary = all(rules[k+'/standard'] for k in ('primary','roll/random','bow/random','random/dc','random/k2'))
    return dict(primary=primary, passed=dict(mixed=not failures), failures=failures,
                nominee=None if failures else 'mixed')

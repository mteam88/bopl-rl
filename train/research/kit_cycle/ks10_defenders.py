"""CPU assignment design only. No training, simulation or reservation."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from ks07_counts import A, BOW, COUNTERS, ROLL, digest, read, sha

SOURCES = dict(ks03='9b22eab539530fbb2b9d4e5cb7a6b3bab4a61fcdfe480a41657ef5b8b1525b8f',
               ks09='7331e2516c05459793052f5ed131bf751e6a534892a8a8bdedf90dc42ec34e83')


def label(row):
    pilot, enemy = tuple(row[:3]), tuple(row[3:])
    if pilot not in ROLL+BOW:
        return 'rehearsal'
    j = int(pilot in BOW)
    match = 'own' if enemy == COUNTERS[j] else 'cross' if enemy == COUNTERS[1-j] else 'random'
    return ('roll', 'bow')[j]+'/'+match


def support(rows):
    return {tuple(sorted(row[3:])) for row in rows}


def replace(source, joint):
    """Only replace other-target counter repeats. Preserve the 290 exclusions."""
    if not __debug__:
        raise RuntimeError('assertions required')
    tables = deepcopy(source)
    mixed, ordinary, standard = (tables[k] for k in ('mixed', 'ordinary', 'standard'))
    assert mixed == standard and len(mixed) == len(ordinary) == len(joint) == 256
    assert [r[3:] for r in mixed] == [r[3:] for r in ordinary]
    old = support(standard)
    pool = Counter(tuple(r[3:]) for r in joint if tuple(sorted(r[3:])) not in old)
    assert len(old) == 194 and len(old | support(joint)) == 290 and len(pool) == 96
    assert set(pool.values()) == {2}
    shuffled = sorted(pool, key=lambda triple: digest(['KS10', list(triple)]))
    indices = [i for i, r in enumerate(mixed) if label(r).endswith('/cross')]
    assert Counter(tuple(mixed[i][:3]) for i in indices) == {kit:2 for kit in ROLL+BOW}
    for i, enemy in zip(indices, shuffled[:24], strict=True):
        mixed[i][3:] = enemy
        ordinary[i][3:] = enemy
    assert len(support(mixed)) == 218 and support(mixed) == support(ordinary)
    for order in ROLL+BOW:
        counts = Counter(label(r).split('/')[1] for r in mixed if tuple(r[:3]) == order)
        assert counts == {'own':2, 'random':14}
    return tables, indices


def history(name, table, closure):
    folder = A/'ks09'/name
    assert sha(folder/'receipt.json') == closure['records'][name]
    receipt = read(folder/'receipt.json')
    assert sha(folder/'witness.json') == receipt['outputs']['witness.json']
    exposure = read(folder/'witness.json')['exposure']
    groups = {}
    for i, row in enumerate(table):
        counts = groups.setdefault(label(row), Counter())
        counts['rows'] += 1
        for key in ('boundary_witnessed','reconstruction_only'):
            counts[key] += sum(exposure[key][i])
    for counts in groups.values():
        counts['games'] = counts['boundary_witnessed'] + counts['reconstruction_only']
    assert sum(c['games'] for c in groups.values()) == receipt['matches']
    return groups


def proposal():
    if not __debug__:
        raise RuntimeError('assertions required')
    parents = {}
    for study, seal in SOURCES.items():
        path = A/study
        assert sha(path/'complete.json') == seal
        done = read(path/'complete.json')
        assert sha(path/'plan.json') == done['allocation']
        plan = read(path/'plan.json')
        assert digest(plan['spec']) == plan['pin'] and plan['spec']['protocol'] == study.upper()
        parents[study] = plan['spec']['tables']
    source = parents['ks09']
    tables, indices = replace(source, parents['ks03']['joint'])
    closure = read(A/'ks09/complete.json')
    projects = {arm:history(arm, source[arm], closure) for arm in ('mixed', 'standard')}
    return dict(source=sha(Path(__file__)), inputs=SOURCES, historical=projects,
                table_hashes={name:digest(table) for name, table in tables.items()},
                changes=[dict(index=i, old=source['mixed'][i], new=tables['mixed'][i]) for i in indices])


if __name__ == '__main__':
    print(json.dumps(proposal(), indent=2, sort_keys=True))

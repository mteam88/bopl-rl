"""Split KS07 Bow decision bounds by relative order after verifying ks07_counts."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

import ks07_counts as ks
from order_counts import stream


def bounds(selected, index):
    """Count whole intervals with all or any possible deals selected."""
    prefix = np.r_[0, np.cumsum(selected)]
    # The final deal may already be active, or may just have reset.
    possible = prefix[index[1:] + 1] - prefix[index[:-1]]
    lower = np.count_nonzero(possible == np.diff(index) + 1)
    upper = np.count_nonzero(possible)
    return np.array([lower, upper], dtype=np.int64) * 128


def split(path, table, arm):
    labels = np.array([ks.BOW.index(tuple(row[:3])) // 3 if tuple(row[:3]) in ks.BOW else -1
                       for row in table])
    trace = path / 'deals.bin'
    receipt = ks.read(path / 'receipt.json')
    assert ks.sha(trace) == receipt['outputs']['deals.bin']
    logs = np.memmap(trace, '<i4', 'r', shape=(28001, 192, 32))
    total = np.zeros((3, 2), dtype=np.int64)
    games = np.zeros(2, dtype=np.int64)
    for worker, log in enumerate(logs.transpose(1, 0, 2)):
        index = log[:, 6] - 1
        assert index[0] == 1 and np.all((0 <= np.diff(index)) & (np.diff(index) <= 128))
        assert np.array_equal(log[:, 7], np.arange(28001) * 128)
        rows = np.fromiter((r for _, r, _ in stream(worker, ks.SEED, int(index[-1])+1)), int)
        half = labels[rows]
        for i in range(2):
            games[i] += np.count_nonzero(half[1:-1] == i)
            total[i] += bounds(half == i, index)
        total[2] += bounds(half >= 0, index)
    assert dict(zip(('min', 'max'), total[2].tolist())) == arm['families']['bow']['decision_bounds']
    result = {}
    for i, key in enumerate(('bow_before_drill', 'drill_before_bow')):
        orders = arm['bow_orders'][3*i:3*i+3]
        assert [tuple(x['order']) for x in orders] == list(ks.BOW[3*i:3*i+3])
        counts = {k: sum(x[k] for x in orders) for k in ('rows', 'games', 'witnessed', 'inferred')}
        assert counts['games'] == games[i] == counts['witnessed'] + counts['inferred']
        result[key] = dict(**counts, decision_bounds=dict(zip(('min', 'max'), total[i].tolist())))
    return result


def main(pin, seal, counts_path, counts_sha):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU with assertions required')
    raw = Path(counts_path).read_bytes()
    counts = json.loads(raw)
    assert sha256(raw).hexdigest() == counts_sha and (counts['pin'], counts['seal']) == (pin, seal)
    close = ks.ROOT / 'complete.json'
    assert ks.sha(close) == seal
    done = ks.read(close)
    plan = ks.ROOT / 'plan.json'
    assert ks.sha(plan) == done['allocation']
    spec = ks.read(plan)['spec']
    assert ks.digest(spec) == pin and spec['protocol'] == 'KS07'
    arms = {}
    for key in ks.BUDGET:
        path = ks.ROOT / key
        assert ks.sha(path / 'receipt.json') == done['records'][key]
        arms[key] = split(path, spec['tables'][key], counts['arms'][key])
    assert ks.sha(close) == seal
    return dict(pin=pin, seal=seal, counts_sha256=counts_sha, arms=arms)


if __name__ == '__main__':
    print(json.dumps(main(*sys.argv[1:]), indent=2))

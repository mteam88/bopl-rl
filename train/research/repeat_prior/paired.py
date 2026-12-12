"""Descriptive paired fixture resampling for the capped, fixed-policy pilot."""
import json
from pathlib import Path

import numpy as np


def metrics(rows, index):
    def pool(key, weight=None):
        array = np.array([r[key]*(r[weight] if weight else 1) for r in rows])
        return array[index].sum(axis=1)
    return dict(nine_per_1000_starts=1000*pool('reaches9')/pool('starts'),
                mean_length=pool('active')/pool('starts'),
                repeat_pp=100*pool('repeat','eligible')/pool('eligible'),
                entropy_nats=pool('entropy_nats','eligible')/pool('eligible'),
                starts_per_1000=1000*pool('starts')/pool('decisions'),
                activations_per_1000=1000*pool('activations')/pool('decisions'))


def implied_mixture(fixed):
    """On these fixed rows, which iid high-tag propensity matches each moment?"""
    m = fixed['eligible']
    return {k:(value-m['low'][k])/(m['high'][k]-m['low'][k]) for k, value in m['tail'].items()}


def contrasts(report):
    n = report['fixtures']
    results = {}
    for seed, result in report['results'].items():
        gen = np.random.default_rng([int(seed), 811])
        index = np.vstack([np.arange(n), gen.integers(0, n, (10000, n))])
        data = {arm:metrics(values['fixtures'], index) for arm, values in result['closed'].items()}
        results[seed] = dict(fixed_implied_mixture=implied_mixture(result['fixed']))
        for key, values in data['tail'].items():
            diff = values-data['placebo'][key]
            results[seed][key] = [float(diff[0]), *np.quantile(diff[1:], [.025, .975]).tolist()]
    return results


if __name__ == '__main__':
    report = json.loads(Path(__file__).with_name('report.json').read_text())
    print(json.dumps(contrasts(report), indent=2, allow_nan=False))

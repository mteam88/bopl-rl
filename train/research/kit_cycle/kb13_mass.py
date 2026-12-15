"""Post hoc concentration of the Roll marginal on the closed KB13 ready histories."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

H = 'ef9a21d19abdc250840d06fd8703058a952ce9310d73808f56a3c0032bd65c23'
S = '838c071f032b987c84e74d7c8cf3eca2e7cc4a5679369ffc14cf3d22e894004a'
RIVALS = ('dc', 'r2')


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(path)
    return data


def summarize(rows):
    m, a, b, quiet, *cells = np.concatenate(rows).T
    random, counter = cells[0], cells[7]
    m = m.astype(int)
    n = np.bincount(m, minlength=124)

    def estimate(x, weights=n):
        totals = np.bincount(m, x, minlength=124)
        mean = totals.sum()/weights.sum()
        width = 1.96*np.sqrt(124/123)*np.linalg.norm(totals-mean*weights)/weights.sum()
        return [100*mean, 100*width]

    def history(keep):
        # Axes are recorded background, earlier rival fields, current rival fields, lane.
        table = np.stack(cells).reshape(2, 2, 2, len(m))
        changes = table[:, 1]-table[:, 0]
        counts = np.bincount(m[keep], minlength=124)

        def pp(x):
            return estimate(x*keep, counts)

        def fixed(current):
            before, after = table[:, 0, current], table[:, 1, current]
            lost = (before >= .5) & (after < .5)
            gained = (before < .5) & (after >= .5)
            return dict(earlier_random=pp(before.mean(0)), earlier_counter=pp(after.mean(0)),
                        change=pp(changes[:, current].mean(0)),
                        by_background=[pp(v) for v in changes[:, current]],
                        lost=(lost & keep).sum(1).tolist(), gained=(gained & keep).sum(1).tolist())

        return dict(n=int(keep.sum()), maps=int(np.count_nonzero(counts)),
                    current_random=fixed(0), current_counter=fixed(1),
                    interaction=pp((changes[:, 1]-changes[:, 0]).mean(0)))

    def disagreement(p):
        return 2*p*(1-p)

    def stats(p, sample):
        expected = np.bincount(m, p, minlength=124)
        return dict(sampled=int(sample.sum()), expected=p.sum(), mean_pp=estimate(p),
                    median=np.median(p), p90=np.quantile(p, .9),
                    disagreement_pp=estimate(disagreement(p)),
                    thresholds={str(t): dict(count=int((p >= t).sum()),
                                sampled=int(sample[p >= t].sum()),
                                mass_pct=estimate(p*(p >= t), expected))
                                for t in (.01, .5, .99)})

    return dict(ready=len(m), maps=int(np.count_nonzero(n)),
                earlier=history(np.ones(len(m), bool)), quiet_earlier=history(quiet.astype(bool)),
                random=stats(random, a), counter=stats(counter, b),
                sampled_pp=estimate(b-a), probability_pp=estimate(counter-random),
                disagreement_pp=estimate(disagreement(counter)-disagreement(random)),
                high_only_random=int(((random >= .5) & (counter < .5)).sum()),
                high_only_counter=int(((counter >= .5) & (random < .5)).sum()),
                high_both=int(((random >= .5) & (counter >= .5)).sum()))


def report(folder, sequence):
    manifest = json.loads(checked(folder/'complete.json', H))
    other = json.loads(checked(sequence/'complete.json', S))
    if other['prior'] != H:
        raise ValueError('sequence source')
    batches = {}
    for rival in RIVALS:
        for order in range(6):
            name = f'mixed_{rival}_{order}.npz'
            seq = f'{rival}_{order}.npz'
            with np.load(BytesIO(checked(sequence/seq, other['files'][seq]))) as record:
                x = dict(record)
            with np.load(BytesIO(checked(folder/name, manifest['files'][name]))) as z:
                # Replay index 2 = decision 31. Stage 5 requires both ready.
                keep = z['stages'][2, :, 5]
                np.testing.assert_array_equal(x['levels'], z['levels'])
                np.testing.assert_array_equal(x['ready'], keep)
                np.testing.assert_array_equal(x['quiet'], z['stages'][2, :, 7])
                p = x['probs'][keep]
                overlap = [0, 1, 6, 7]
                np.testing.assert_array_equal(p[:, overlap], z['probabilities'][2, keep, :, 0][:, overlap])
                if not ((p >= 0) & (p <= 1.000001)).all():
                    raise ValueError('Roll marginal')
                batches[rival, order] = np.column_stack((
                    z['levels'][keep], z['sampled'][2, keep], x['quiet'][keep], p.clip(0, 1)))
    groups = {key: summarize([v for (r, _), v in batches.items() if key in ('all', r)])
              for key in ('all', *RIVALS)}
    return dict(replay=H, sequence=S, source=sha256(Path(__file__).read_bytes()).hexdigest(), groups=groups)


if __name__ == '__main__':
    print(json.dumps(report(*map(Path, sys.argv[1:])), allow_nan=False, indent=2))

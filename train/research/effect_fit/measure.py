"""Equal game, paired map evaluation of fixed E01 scores."""
import numpy as np


def by_game(values, counts):
    return np.bincount(np.repeat(np.arange(len(counts)), counts), weights=values,
                       minlength=len(counts)) / np.maximum(1, counts)


def evaluate(q, lp, pred, counts):
    assert counts.shape == (124,) and q.shape == lp.shape == (counts.sum(), 4)
    assert all(t.shape == q.shape and np.isfinite(t).all() for t in (q, lp, *pred.values()))
    choices = {'Raw': np.zeros(len(q), int), 'Prior': lp.argmax(1)}
    choices.update({k: p.argmax(1) for k, p in pred.items()})
    ix = np.arange(len(q))
    uniform = q[:, 1:].mean(1)
    draws = np.random.default_rng(81675999).integers(31, size=(30000, 31))
    def stats(values, confirm=False):
        m = by_game(values, counts).reshape(31, 4)
        avg = m.mean(1)
        samples = avg[draws].mean(1)
        result = dict(mean=float(avg.mean()), generalist=float(m[:, :2].mean()), stress=float(m[:, 2:].mean()),
                      ci95=np.quantile(samples, [.025, .975]).tolist())
        if confirm:
            result['simultaneous'] = np.quantile(samples, [.025/3, 1-.025/3]).tolist()
        return result
    report = dict(roots=len(q), empty_games=int((counts == 0).sum()), games=len(counts), maps=31,
                  uniform_vs_raw=stats(uniform-q[:, 0]))
    for k, idx in choices.items():
        chosen = q[ix, idx]
        report[k] = dict(override=stats((idx != 0).astype(float)),
                         vs_raw=stats(chosen-q[:, 0], k=='Effects'),
                         vs_uniform=stats(np.where(idx != 0, chosen-uniform, 0.), k=='Effects'),
                         vs_prior=stats(chosen-q[ix, choices['Prior']], k=='Effects'))
    main = report['Effects']
    for k in ('State', 'Y'):
        main['vs_'+k] = stats(q[ix, choices['Effects']]-q[ix, choices[k]])
    report['advance'] = (all(main['vs_'+k]['simultaneous'][0] > 0 for k in ('raw','prior','uniform'))
                         and all(main['vs_raw'][k] > 0 for k in ('generalist','stress')))
    return report

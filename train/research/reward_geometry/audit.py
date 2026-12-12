"""Reprice four archived CPU self-play streams. No simulator or policy loading."""
import hashlib
import json
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parents[3] / 'native/artifacts/rl'
GAMMA, LAM, T = .995, .9, 128
KILL = .2883693237829292


def gae(v, r, done):
    # CPU r[t] follows action t, i.e. native rewards[t+1]. Last V bootstraps only.
    a = np.zeros_like(v)
    lead = np.full(v.shape, np.inf)
    for t in range(v.shape[1] - 2, -1, -1):
        a[:, t] = r[:, t] - v[:, t] + GAMMA * (~done[:, t]) * (v[:, t+1] + LAM * a[:, t+1])
        lead[:, t] = np.where(done[:, t], 0, 1 + lead[:, t+1])
    return a, lead


def check_indexing():
    # Two distinct seats. Terminal reward at 1 blocks the next episode;
    # at 3 it must not affect 2, which still bootstraps V[3].
    v = np.array([[0., 0., 3., 5.], [0., 0., 6., 7.]])
    r = np.array([[0., 1., 0., -1.], [0., -1., 0., 1.]])
    a, lead = gae(v, r, r != 0)
    g = GAMMA * LAM
    np.testing.assert_allclose(a, [[g, 1., 5*GAMMA-3, 0.], [-g, -1., 7*GAMMA-6, 0.]])
    np.testing.assert_equal(lead, [[1., 0., np.inf, np.inf]] * 2)
    r = np.zeros((1, T)); r[0, -2] = 1.
    a, lead = gae(np.zeros_like(r), r, r != 0)
    np.testing.assert_equal(np.flatnonzero(lead < 15), np.arange(T-16, T-1))
    np.testing.assert_allclose(a[0, :-1], g ** np.arange(T-2, -1, -1), atol=1e-14)


def outcomes(base, done):
    # Telemetry stores combined non-style reward. Identify the unique legal
    # outcome leaving an integer net number of credited kills minus deaths.
    def fits(y):
        net = (base - y) / KILL
        return np.abs(net - np.rint(net)) < 1e-5
    assert fits(0)[~done].all()
    win, lose = fits(1), fits(-1)
    assert (win ^ lose)[done].all()
    assert not (win & done).all(axis=1).any()
    return np.where(done, np.where(win, 1., -1.), 0.)


def receipt(path):
    return dict(path=str(path.relative_to(ART)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def inspect(kind, seed):
    path = ART / f'learn_audit/{kind}{seed}.npz'
    side = ART / ('v5_h512_142b/v5-142b-ema.bin.json' if kind == 'mature' else
                  f'renew_ab/direct_{12401 + seed - 48801}/checkpoints/policy-032768000.bin.json')
    meta = json.loads(side.read_text())
    cfg = meta['config']; train = cfg['native']['train']
    assert (train['gamma'], train['gae_lambda'], train['horizon']) == (GAMMA, LAM, T)
    assert train['vtrace_c_clip'] == train['vtrace_rho_clip'] == 1
    assert cfg['stocks'] == 0 and cfg['style']['terms'] == ['early_kill']
    assert cfg['reward'] == dict(win=1, loss=-1, timeout=-1, kill=KILL, death=-KILL, self_death=0)
    with np.load(path, allow_pickle=False) as cache:
        assert int(cache['seed']) == seed and str(cache['checkpoint']) == meta['weights_sha256']
        v, r, d, ticks, bonus = [cache[k] for k in ('values', 'rewards', 'done', 'ticks', 'bonus')]
    for x in (v, r, d, ticks, bonus):
        assert x.shape == (49152, 2) and np.isfinite(x).all()
    assert np.isin(d, (0., 1.)).all() and (d[:, 0] == d[:, 1]).all()
    assert (ticks[:, 0] == ticks[:, 1]).all() and (ticks[0] == 0).all()
    done = d.astype(bool)
    np.testing.assert_equal(ticks[1:], np.where(done[:-1], 0, ticks[:-1] + 4))
    pure = outcomes(r - bonus, done)
    ends = np.flatnonzero(done[:, 0])
    # Reward events and MC returns use unbroken streams, including row boundaries.
    paid = (r != 0) & ~done
    prev = np.zeros_like(done); prev[:-1] = done[1:]
    mc = np.zeros_like(v[:ends[-1]+1]); mc[-1] = r[ends[-1]]
    for t in range(len(mc)-2, -1, -1):
        mc[t] = r[t] if done[t, 0] else r[t] + GAMMA * mc[t+1]
    ev = 1 - np.var(mc - v[:len(mc)]) / np.var(mc)

    # Split each seat separately. No timestamps or advantages cross rows.
    V, R, D, P = (x.T.reshape(-1, T) for x in (v, r, done, pure))
    a, lead = gae(V, R, D)
    b, _ = gae(V, P, D)
    assert (a[:, -1] == 0).all() and (b[:, -1] == 0).all()
    assert np.count_nonzero(lead == 0) == D[:, :-1].sum()
    windows = {}
    for n in (15, 30):
        mask = lead < n
        windows[n] = dict(positions=int(mask.sum()), fraction=round(float(mask.mean()), 6))
        for name, z in [('historical', a), ('outcome_only', b)]:
            windows[n][name] = dict(squared_share=round(float(np.sum(z[mask]**2) / np.sum(z**2)), 6),
                                    abs_share=round(float(np.abs(z[mask]).sum() / np.abs(z).sum()), 6))
    return dict(cache=receipt(path), sidecar=receipt(side), weights_sha256=meta['weights_sha256'],
                complete_games=len(ends), seat_decisions=v.size, terminal_seats_at_bootstrap=int(D[:, -1].sum()),
                nonterminal_paid_seats=int(paid.sum()), one_before_end_seats=int((paid & prev).sum()),
                nonterminal_paid_worlds=int(paid.any(1).sum()), one_before_end_worlds=int((paid & prev).any(1).sum()),
                complete_mc_seat_decisions=mc.size, historical_mc_ev=round(float(ev), 6),
                raw_adv_cosine=round(float(np.sum(a*b) / (np.linalg.norm(a)*np.linalg.norm(b))), 6),
                terminal_windows=windows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions to validate inputs')
    check_indexing()
    print(json.dumps(dict(gamma=GAMMA, gae_lambda=LAM, horizon=T,
                          streams=[inspect(k, s) for k in ('fresh', 'mature') for s in (48801, 48802)]),
                     indent=2, allow_nan=False))

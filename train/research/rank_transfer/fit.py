"""X01: fixed paired-advantage ridge. NumPy only; no game, critic, file or RNG access."""
import numpy as np


VERSION = 'X01-ridge-v1'
RIDGE = .01
WIDTH = 4 + 39 + 2 + 5 + 4*512
_BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.float64)
_IDS = np.eye(40)[:, 1:]  # ID zero is unknown, not a fortieth ability
_THETA = np.arange(255) * (2*np.pi) / 255
_AIM = np.vstack(([0., 0.], np.column_stack((np.cos(_THETA), np.sin(_THETA)))))
_HOLD = np.eye(5)


def _array(x, shape, name, upper=None):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f'expected finite {name} of shape {shape}')
    if upper is None:
        return a.astype(np.float64, copy=False)
    if (a < 0).any() or (a >= upper).any() or (a != np.floor(a)).any():
        raise ValueError(f'invalid discrete {name}')
    return a.astype(np.int64, copy=False)


def _inputs(y, kit, menu, n):
    y = _array(y, (n, 512), 'y')
    kit = _array(kit, (n, 3), 'kit', 40)
    menu = _array(menu, (n, 4, 3), 'menu', [256, 16, 5])
    aim, buttons, hold = menu.transpose(2, 0, 1)
    codes = (aim*16 + buttons)*5 + hold
    if not np.diff(np.sort(codes, axis=1), axis=1).all():
        raise ValueError('expected four distinct menu tuples per root')
    return y, kit, menu


def _split(data):
    n = len(data['level'])
    if not n:
        raise ValueError('empty eligible split')
    level = _array(data['level'], (n,), 'level', 124)
    adv = _array(data['adv'], (n, 2, 4), 'adv')
    if adv[:, :, 0].any():
        raise ValueError('both streams must be paired against raw, column zero')
    return _inputs(data['y'], data['kit'], data['menu'], n), level, adv


def _features(y, kit, menu):
    """[roots, 3 alternatives, WIDTH], in raw-first menu order, excluding raw."""
    def diff(a):
        return a[:, 1:] - a[:, :1]
    aim, buttons, hold = menu.transpose(2, 0, 1)
    bits = diff(_BITS[buttons])
    ids = bits[:, :, 1:] @ _IDS[kit]  # aggregate per requested ability, including chords
    cross = bits[:, :, :, None] * y[:, None, None, :]
    return np.concatenate((bits, ids, diff(_AIM[aim]), diff(_HOLD[hold]),
                           cross.reshape(len(y), 3, -1)), axis=2)


def _blocks(inputs):
    # Never materialize the full 36,864 x 2,098 development matrix.
    for start in range(0, len(inputs[0]), 256):
        sl = slice(start, start+256)
        yield sl, _features(*(a[sl] for a in inputs))


def _ridge(inputs, adv):
    target = adv[:, :, 1:].mean(axis=1)
    m = target.size
    bias = target.mean()
    mean = np.zeros(WIDTH)
    for _, x in _blocks(inputs):
        mean += x.sum(axis=(0, 1))
    mean /= m
    gram = np.zeros((WIDTH, WIDTH))
    rhs = np.zeros(WIDTH)
    for sl, x in _blocks(inputs):
        z = x.reshape(-1, WIDTH)
        z -= mean
        gram += z.T @ z
        rhs += z.T @ (target[sl].ravel() - bias)
    # In original units, standardized ridge adds m * lambda * variance
    # to each diagonal. Solve in standardized units to avoid ill-conditioning.
    var = gram.diagonal()/m
    active = var > (1e-12 * np.maximum(1., np.abs(mean)))**2
    w = np.zeros(WIDTH)
    if active.any():
        scale = np.sqrt(var[active])
        a = gram[np.ix_(active, active)]
        a /= scale[:, None]
        a /= scale[None, :]
        a.flat[::len(a)+1] += m * RIDGE
        w[active] = np.linalg.solve(a, rhs[active]/scale)/scale
    # Bake in train-only centering and scaling before serializing the policy.
    return w, float(bias - mean @ w), int(active.sum())


def _scores(x, w, bias):
    scores = np.zeros((len(x), 4))
    scores[:, 1:] = np.einsum('nkj,j->nk', x, w, optimize=False) + bias
    if not np.isfinite(scores).all():
        raise FloatingPointError('nonfinite advantage prediction')
    return scores


def _indices(inputs, w, bias):
    return np.concatenate([_scores(x, w, bias).argmax(axis=1) for _, x in _blocks(inputs)])


def predict(model, y, kit, menu):
    """One actor row -> four scores. No gate or sampling; raw is exactly zero."""
    if model['version'] != VERSION:
        raise ValueError('unexpected fit version')
    w = _array(model['w'], (WIDTH,), 'weights')
    inputs = _inputs([y], [kit], [menu], 1)
    return _scores(_features(*inputs), w, model['bias'])[0]


def choose(model, y, kit, menu):
    return int(predict(model, y, kit, menu).argmax())


def placebo(model, u, j):
    """Caller supplies independent U[0,1) and uniform integer 0..2, even on skips."""
    if not 0 <= model['p'] <= 1 or not 0 <= u < 1 or not isinstance(j, (int, np.integer)) or not 0 <= j < 3:
        raise ValueError('invalid placebo probability or draw')
    return 1 + int(j) if u < model['p'] else 0


def _counts(level, idx):
    return dict(roots=len(idx), levels=np.unique(level).tolist(), overrides=int(np.count_nonzero(idx)),
                indices=np.bincount(idx, minlength=4).tolist(), override_rate=float((idx != 0).mean()))


def fit(train, valid):
    """Return (JSON-ready policy, diagnostics). Never use validation for selection."""
    inputs, level, adv = _split(train)
    val_inputs, val_level, val_adv = _split(valid)
    if np.intersect1d(level, val_level).size:
        raise ValueError('train/validation map overlap')
    w, bias, active = _ridge(inputs, adv)
    training = _counts(level, _indices(inputs, w, bias))
    p = training['override_rate']
    model = dict(version=VERSION, w=w.tolist(), bias=bias, p=p)
    idx = _indices(val_inputs, w, bias)
    validation = _counts(val_level, idx)
    # Evaluate S and the analytic expectation of P on the same roots and streams.
    s = val_adv[np.arange(len(idx)), :, idx]
    placebo_mean = p * val_adv[:, :, 1:].mean(axis=2)
    def paired(gain):
        maps = [float(gain[val_level == m].mean()) for m in validation['levels']]
        return dict(mean=float(gain.mean()), streams=gain.mean(axis=0).tolist(),
                    by_level=maps, equal_level_mean=float(np.mean(maps)))
    validation['paired'] = {'S-R': paired(s), 'P-R': paired(placebo_mean), 'S-P': paired(s-placebo_mean)}
    return model, dict(ridge=RIDGE, active_features=active, train=training, valid=validation)

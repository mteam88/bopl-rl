"""Conditional selector over a fixed, sampled raw-first menu. No simulator imports."""
import numpy as np

# Historical R01-D aggregate; an initialization, not an estimate on deployment.
INITIAL = 36009/65017
ANGLE = np.arange(255) * (2*np.pi/255)
AIM = np.vstack(([0., 0.], np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))))
BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
GATE = ('intercept', 'proxy', 'in_ability', 'suppressed', 'raw_jump', 'raw_slots', 'distance')
RANK = ('jump', 'slots', 'neutral', 'vertical', 'aim_to_rival', 'aim_velocity', 'aim_previous',
        'aim_raw', 'hold', 'jump_change', 'slot_repeat', 'slot_ready', 'slot_active', 'slot_remaining',
        'aim_lp', 'button_lp', 'hold_lp')
K, D = len(GATE), len(GATE)+len(RANK)


def features(obs, value, options, logp):
    """Only single-seat pre-choice v4 fields; ranks invariant to alternative order."""
    aims, buttons, holds = options.T
    dirs = AIM[aims]
    bits = BITS[buttons]
    slots = bits[:, 1:]
    count = slots.sum(1)
    # Match X01's controller prefix; zero missing slots, stop before clone rows.
    signals = np.zeros((3, 3))
    seen = set()
    for r in obs[684:1116].reshape(24, 18):
        if not r[0] or not r[1]:
            break
        i = int(2*r[3])
        if i in seen:
            break
        assert 0 <= i < 3 and i == 2*r[3]
        seen.add(i)
        signals[i] = r[7], r[8], r[13]  # strict cooldown flag, not castability
    prev = obs[166:178]
    gate = np.array([1., value, obs[103], obs[104], bits[0, 0], count[0], obs[154]])
    x = np.column_stack((bits[:, 0], count, aims == 0, dirs[:, 1], dirs @ obs[156:154:-1],
                         dirs @ obs[87:89], dirs @ prev[1:3], dirs @ dirs[0], holds / 4.,
                         abs(bits[:, 0]-prev[3]), slots @ prev[4:7], slots @ signals,
                         -np.log1p(np.maximum(-logp.astype(float), 0))))
    return gate, x[1:] - x[0]


def distribution(w, gate, rank, sham=False):
    """Returns P(override), P(j|override) and joint log probabilities, batched or single."""
    z = gate @ w[:K] + np.log(INITIAL/(1-INITIAL))
    logits = rank @ w[K:]
    if sham:
        logits = np.zeros_like(logits)
    logq = logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)
    logp = -np.logaddexp(0., -z)
    joint = np.concatenate(((-np.logaddexp(0., z))[..., None], logp[..., None]+logq), axis=-1)
    if not np.isfinite(joint).all():
        raise FloatingPointError('bad policy')
    return np.exp(logp), np.exp(logq), joint


def choose(p, q, draws):
    u, v = draws
    return 0 if u >= p else 1 + int(v >= q[0]) + int(v >= q[0]+q[1])


def scores(w, gate, rank, index):
    """Sample score and exact conditional Fisher summed over visited menus."""
    p, q, logp = distribution(w, gate, rank)
    centered = rank - (q[:, None, :] @ rank)
    override = index != 0
    dr = centered[np.arange(len(index)), index-1] * override[:, None]
    grad = np.column_stack(((override-p)[:, None]*gate, dr))
    f = np.zeros((D, D))  # expected cross term is zero by conditioning
    f[:K, :K] = gate.T @ ((p*(1-p))[:, None]*gate)
    a = centered.reshape(-1, D-K)
    f[K:, K:] = a.T @ ((p[:, None]*q).reshape(-1, 1)*a)
    return grad, f, logp


def update(w, gradient, gate, rank, index, max_kl=.005, damping=.01):
    """Empirical natural step. gradient is a SUM over games; line search is KL only."""
    if not len(index):
        return w.copy(), 0.
    _, f, old = scores(w, gate, rank, index)
    step = np.linalg.solve(f + damping*len(index)*np.eye(D), gradient)
    scale = np.sqrt(2*max_kl*len(index) / max(step @ f @ step, 1e-24))
    for _ in range(40):
        proposal = w+scale*step
        new = distribution(proposal, gate, rank)[2]
        kl = (np.exp(old)*(old-new)).sum()/len(index)
        if kl <= max_kl:
            return proposal, float(kl)
        scale *= .5
    raise FloatingPointError('KL backtracking failed')

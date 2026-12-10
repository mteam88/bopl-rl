"""Carry a trained checkpoint's weights into a changed policy v4 architecture.

    native/artifacts/rl/venv/bin/python train/surgery.py OLD.bin NEW.bin --hidden 384
    native/artifacts/rl/venv/bin/python train/surgery.py OLD.bin NEW.bin --widen 2 --widen-init zero   # actor exact

Every v4 tensor is named and shaped by eval/layout.py, so surgery is a walk over
two segmentations of the same flat buffer: same name and shape, copy; same name,
new shape, copy the overlap and initialise the rest; new name, initialise; gone,
drop it. The report of which is which is the output that matters, so it always
prints. The result is written by native_checkpoint.write_checkpoint, the path
training publishes through, and loads with _C.load_weights like any checkpoint.

What a plain rectangle copy would get wrong, and this does not: most v4 axes are
concatenations. mingru rows are three stacked gates, fusion columns are the flat
projection then four (max || mean) pools, critic_in columns are the trunk then
the privileged observation, and actor rows are aim block(s) then buttons then
hold. Widen `hidden` with old[:rows, :cols] and the highway gate lands on the
update gate and the privileged inputs slide into the trunk: a checkpoint that
loads, validates, and plays like noise. Axes are copied segment by named segment.

v4 only (layout.V4_ARCHITECTURE). The v3 and puffernet-mingru blobs have no named
segmentation to walk -- layout.policy_weights is a float count and nothing more --
and v4 is the architecture being changed, so those are refused rather than guessed.
Both checkpoints are read through the layout module as it is now, so this moves
weights between architectures, not between observation layouts: changing V4_FLAT
or a set's width edits layout.py and invalidates the source's obs_size.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'eval')]
import layout
from native_checkpoint import write_checkpoint

# Fan-in scaled uniform bound per tensor, read off the trainer's own initialiser
# (bopl_v4.cu enc_init/dec_init, PufferLib models.cu mingru_init_weights, through
# kernels.cu puf_kaiming_init): U(-gain/sqrt(cols), gain/sqrt(cols)). New weights
# get exactly the distribution a fresh run of the target architecture would give
# them -- including the two deliberately small ones, ffn_out and critic_b2, whose
# 0.1 keeps a new residual branch near identity instead of shouting over the
# trained trunk. Zeros would be a different, unmotivated choice: dead ReLU rows in
# the set encoders and a permanently symmetric embedding.
GAINS = {'embedding': 1.0, 'flat': math.sqrt(2.0),
         'ent_kv': 1.0, 'ent_q': 1.0, 'ent_q0': 0.0,
         'fusion': 1.0,
         'pre_ffn_in': math.sqrt(2.0), 'pre_ffn_out': 0.1,
         'ffn_in': math.sqrt(2.0), 'ffn_out': 0.1, 'actor': 1.0,
         'critic_in': math.sqrt(2.0), 'critic_b1': math.sqrt(2.0),
         'critic_b2': 0.1, 'critic_out': 1.0,
         'belief_b1': math.sqrt(2.0), 'belief_b2': 0.1}
ARCH_KEYS = ('hidden', 'num_layers', 'aim_fourier', 'aim_ar') + tuple(layout.V4_DEFAULTS)


def gain(name):
    if name.startswith('mingru'):
        return 1.0
    if name.endswith('_w1') or name.endswith('_w2'):
        return math.sqrt(2.0)
    return GAINS[name]


def architecture(hidden, num_layers, aim_fourier=4, aim_ar=0, shape=None):
    """Every parameter policy_v4_tensors reads, defaults filled in."""
    arch = dict(layout.V4_DEFAULTS, hidden=int(hidden), num_layers=int(num_layers),
                aim_fourier=int(aim_fourier), aim_ar=int(aim_ar))
    arch.update({k: int(v) for k, v in (shape or {}).items() if k in layout.V4_DEFAULTS})
    return arch


def v4_shape(arch):
    """The subset write_checkpoint records as v4_shape."""
    return {k: arch[k] for k in layout.V4_DEFAULTS}


def tensors(arch):
    """name -> (flat offset, (rows, cols)), in policy_v4_tensors order."""
    out, offset = {}, 0
    rest = {k: v for k, v in arch.items() if k not in ('hidden', 'num_layers')}
    for name, shape in layout.policy_v4_tensors(arch['hidden'], arch['num_layers'], **rest):
        out[name] = (offset, shape)
        offset += layout.aligned(shape[0] * shape[1])
    return out


def segments(name, arch):
    """(row segments, column segments) as (label, size, scale) triples.

    An axis that is a concatenation names its parts so a copy matches part to
    part. `scale` is what a stored float is worth to the forward pass, so a copy
    across a rescaled basis can keep the function it computed.
    """
    rows = [('', None, 1.0)]
    cols = [('', None, 1.0)]
    if name == 'flat':                       # policy_v4.encode_obs: [base 492, optional geo_ext 24]
        cols = [('base', layout.V4_FLAT, 1.0)]
        if arch['geo_ext']:
            cols.append(('geo_ext', layout.V4_GEO_EXT, 1.0))
    elif name == 'fusion':                   # policy_v4.trunk: [flat, per-set max || mean, optional entity_attn]
        cols = [('flat', arch['flat_dim'], 1.0)]
        cols += [(f'{name}_{pool}', arch['set_dim'], 1.0) for name, *_ in layout.V4_SETS for pool in ('max', 'mean')]
        if arch['ent_attn']:
            cols.append(('entity_attn', arch['set_dim'], 1.0))
    elif name == 'critic_in':                # policy_v4.value: [trunk, privileged]
        cols = [('trunk', arch['hidden'], 1.0)]
        if arch['critic_privileged']:
            cols.append(('privileged', layout.V4_PRIVILEGED, 1.0))
    elif name == 'critic_out':               # scalar (1, C) vs HL-Gauss (K, C) do not share row semantics
        rows = [(f'bins_{arch["critic_bins"]}', arch['critic_bins'], 1.0)] if arch['critic_bins'] else [('scalar', 1, 1.0)]
    elif name.startswith('mingru'):          # policy_v4.mingru_step: combined.chunk(3, -1)
        rows = [(gate, arch['hidden'], 1.0) for gate in ('candidate', 'update', 'highway')]
    elif name == 'actor':                    # policy_v4.game_logits: aim block(s), buttons, hold
        rows = aim_segments(arch) + [('buttons', layout.ACT_BUTTONS, 1.0), ('hold', layout.ACT_HOLD, 1.0)]
        if not arch['critic_dim']:
            rows.append(('value', 1, 1.0))
    return rows, cols


def aim_segments(arch):
    """Decoder aim rows: one block per button combo under aim_ar, otherwise one.

    A Fourier block is a constant row plus 2K harmonic coefficients read through a
    basis carrying 1/sqrt(K) (policy_v4.fourier_aim_matrix), so that factor is the
    block's scale: copying K=4 into K=8 rescales the coefficients and the aim
    distribution comes out unchanged. Raw 256-logit blocks share no label with
    Fourier blocks -- the coefficients are not comparable -- so K to 0 reinitialises.
    """
    harmonics, blocks = arch['aim_fourier'], layout.ACT_BUTTONS if arch['aim_ar'] else 1
    out = []
    for block in range(blocks):
        if harmonics:
            out += [(f'aim{block}.constant', 1, 1.0),
                    (f'aim{block}.harmonics', 2 * harmonics, 1.0 / math.sqrt(harmonics))]
        else:
            out.append((f'aim{block}.logits', layout.ACT_AIM, 1.0))
    return out


# The tail of a grown Fourier aim block starts at zero, so raising K starts as
# exactly the aim distribution the source had and learns the finer harmonics from
# there. Nothing else zero-extends: a new hidden unit whose incoming row is zero
# sits at the ReLU's dead side and never earns a gradient, so those keep the
# trainer's init even though it perturbs what the source computed.
ZERO_EXTENDED = '.harmonics'


def overlaps(target_axis, source_axis, target_span, source_span):
    """(target slice, source slice, factor, zeroed tail) per segment both axes name.

    The lone unlabelled segment spans the axis. An aim block the source does not
    have falls back to its block 0: turning aim_ar on gives every button combo the
    unconditional head it is a refinement of, rather than sixteen fresh ones.
    """
    source, offset = {}, 0
    for label, size, scale in source_axis:
        size = source_span if size is None else size
        source[label] = (offset, size, scale)
        offset += size
    offset = 0
    for label, size, scale in target_axis:
        size = target_span if size is None else size
        found = source.get(label)
        if found is None and label.startswith('aim'):
            found = source.get('aim0' + label[label.index('.'):])
        if found is not None:
            start, source_size, source_scale = found
            width = min(size, source_size)
            tail = slice(offset + width, offset + size) if label.endswith(ZERO_EXTENDED) and size > width else None
            yield slice(offset, offset + width), slice(start, start + width), source_scale / scale, tail
        offset += size


def graft(name, source, target, source_arch, target_arch):
    """Copy every segment both architectures name. Returns the floats copied."""
    source_rows, source_cols = segments(name, source_arch)
    target_rows, target_cols = segments(name, target_arch)
    copied = 0
    for rows, source_rows_slice, row_factor, tail in overlaps(target_rows, source_rows, target.shape[0], source.shape[0]):
        for cols, source_cols_slice, col_factor, _ in overlaps(target_cols, source_cols, target.shape[1], source.shape[1]):
            block = source[source_rows_slice, source_cols_slice]
            factor = row_factor * col_factor
            target[rows, cols] = block if factor == 1.0 else block * np.float32(factor)
            copied += block.size
        if tail is not None:
            target[tail] = 0.0
    return copied


def initialise(arch, seed):
    """The flat buffer a fresh run of this architecture would have started from."""
    rng = np.random.default_rng(seed)
    flat = np.empty(layout.policy_v4_weights(arch['hidden'], arch['num_layers'],
                                             **{k: v for k, v in arch.items() if k not in ('hidden', 'num_layers')}),
                    dtype='<f4')
    for name, (offset, (rows, cols)) in tensors(arch).items():
        g = 0.0 if (name == 'critic_out' and arch['critic_bins']) else gain(name)
        if g == 0.0:
            flat[offset:offset + rows * cols] = 0.0
        else:
            bound = g / math.sqrt(cols)
            flat[offset:offset + rows * cols] = rng.uniform(-bound, bound, rows * cols)
    return flat


def surgery(weights, source_arch, target_arch, seed=0, zero_ffn=False, zero_v5=False):
    """(flat target weights, report rows).

    A report row is (name, source shape or None, target shape or None, action,
    floats copied, floats in the target tensor). When `zero_ffn` is set, a
    newly created `ffn_out` is zeroed so the residual FFN starts as the exact
    identity (y = h) and stock ffn_dim=0 checkpoints embed with KL = 0.
    When `zero_v5` is set, ALL new Native v5 actor-path projections are zeroed
    (`ffn_out`, `pre_ffn_out`, `flat[:, 492:516]` geo_ext cols, and
    `fusion[:, -set_dim:]` entity_attn cols) so any legacy v4 checkpoint embeds
    into Native v5 with exact 0.000e+00 actor logit diff.
    """
    source_tensors, target_tensors = tensors(source_arch), tensors(target_arch)
    target = initialise(target_arch, seed)
    report = []
    for name, (offset, shape) in target_tensors.items():
        view = target[offset:offset + shape[0] * shape[1]].reshape(shape)
        if name not in source_tensors:
            if ((zero_ffn or zero_v5) and name == 'ffn_out') or (zero_v5 and name == 'pre_ffn_out'):
                view.fill(0.0)
                report.append((name, None, shape, 'zeroed', 0, view.size))
            else:
                report.append((name, None, shape, 'initialised', 0, view.size))
            continue
        source_offset, source_shape = source_tensors[name]
        source_view = weights[source_offset:source_offset + source_shape[0] * source_shape[1]].reshape(source_shape)
        if zero_v5 and name == 'flat' and not source_arch['geo_ext'] and target_arch['geo_ext']:
            view[:, layout.V4_FLAT:] = 0.0
        if zero_v5 and name == 'fusion' and not source_arch['ent_attn'] and target_arch['ent_attn']:
            view[:, -target_arch['set_dim']:] = 0.0
        copied = graft(name, source_view, view, source_arch, target_arch)
        action = 'copied' if copied == view.size == source_view.size else 'resized'
        report.append((name, source_shape, shape, action, copied, view.size))
    for name, (_, shape) in source_tensors.items():
        if name not in target_tensors:
            report.append((name, shape, None, 'dropped', 0, 0))
    return target, report


def widen(weights, source_arch, factor, noise=0.01, seed=0):
    """(flat target weights, report rows): hidden grown `factor`-fold by duplicating units.

    Net2WiderNet for the v4 trunk. Target unit j is a copy of source unit j % hidden:
    rows that write a hidden unit (fusion, every mingru gate, ffn_out) are tiled, and
    columns that read the trunk (mingru, ffn_in, actor, critic_in's trunk segment) are
    tiled and divided by `factor`, so a consumer sums the copies back to the original.
    A tiled vector has the original's mean and variance, so the layer norm after the
    fusion and the one before the FFN pass it through unchanged: the policy computes
    exactly what the source did. The critic does not: its layer norm spans the trunk
    and the privileged observation together, and tiling changes their proportions.

    Exact copies receive identical gradients forever (Muon's orthogonalised update
    keeps duplicated rows duplicated too), so the copies' incoming rows get Gaussian
    noise of `noise` times the tensor's std; that is the only departure from the
    source's policy.
    """
    if factor < 2:
        raise ValueError('widen needs a factor of at least 2')
    rng = np.random.default_rng(seed)
    hidden = source_arch['hidden']
    target_arch = dict(source_arch, hidden=hidden * factor)
    source_tensors, target_tensors = tensors(source_arch), tensors(target_arch)
    target = np.zeros(layout.policy_v4_weights(target_arch['hidden'], target_arch['num_layers'],
                                               **{k: v for k, v in target_arch.items() if k not in ('hidden', 'num_layers')}),
                      dtype='<f4')

    def tile_rows(w, blocks):
        """Duplicate each of `blocks` stacked hidden-sized row blocks; noise on the copies."""
        parts = []
        for block in np.split(w, blocks):
            copies = np.tile(block, (factor, 1))
            copies[hidden:] += rng.normal(0.0, noise * float(w.std()), copies[hidden:].shape).astype(w.dtype)
            parts.append(copies)
        return np.concatenate(parts)

    def tile_cols(w, span):
        return np.concatenate([np.tile(w[:, :span], (1, factor)) / np.float32(factor), w[:, span:]], 1)

    report = []
    for name, (offset, shape) in target_tensors.items():
        source_offset, source_shape = source_tensors[name]
        w = weights[source_offset:source_offset + source_shape[0] * source_shape[1]].reshape(source_shape)
        if name in ('fusion', 'pre_ffn_out', 'ffn_out'):
            out = tile_rows(w, 1)
        elif name.startswith('mingru'):
            out = tile_rows(tile_cols(w, hidden), 3)
        elif name in ('pre_ffn_in', 'ffn_in', 'actor', 'critic_in', 'belief_b1'):
            out = tile_cols(w, hidden)
        else:
            out = w
        assert out.shape == shape, (name, out.shape, shape)
        target[offset:offset + out.size] = out.ravel()
        report.append((name, source_shape, shape, 'copied' if out is w else 'duplicated', w.size, out.size))
    return target, target_arch, report


def widen_zero(weights, source_arch, factor, noise=0.01, seed=0):
    """(flat target weights, target arch, report rows): hidden grown `factor`-fold, new units silent.

    The fusion rows are tiled, so the layer norm after the fusion sees the same mean and
    variance and the source's units get exactly the input they had. Every source mingru
    row reads only the source's units (zero columns on the new ones), so the source's
    recurrent state evolves as before. Every reader of the trunk (actor, critic_in's
    trunk segment) starts with zero columns for the new units, so the actor computes
    exactly what the source did, whatever the new units hold.

    What they hold matters to the critic: its layer norm spans [trunk, privileged], so
    the new units enter its mean and variance. Fresh random units moved the value by
    half its spread (value RMSE 0.09 vs sd 0.18 on l2-main-136002m). So each new unit's
    mingru rows are a copy of its source unit's, reading the fusion copy, plus Gaussian
    noise of `noise` times the tensor's std over the whole row: the trunk the critic
    sees is the source's tiled, as in widen. The copies are not symmetric with their
    sources even without noise, since their outgoing columns differ (zero vs trained).
    An FFN's layer norm over the trunk would have the critic's problem, so ffn_dim > 0
    is refused.
    """
    if factor != 2:
        raise ValueError('zero widening adds one copy of the units; use factor 2')
    if source_arch['ffn_dim']:
        raise ValueError('zero widening cannot keep the FFN layer norm exact; use ffn_dim 0')
    rng = np.random.default_rng(seed)
    hidden = source_arch['hidden']
    wide = hidden * factor
    target_arch = dict(source_arch, hidden=wide)
    source_tensors, target_tensors = tensors(source_arch), tensors(target_arch)
    target = np.zeros(layout.policy_v4_weights(wide, target_arch['num_layers'],
                                               **{k: v for k, v in target_arch.items() if k not in ('hidden', 'num_layers')}),
                      dtype='<f4')

    def mingru(w):
        parts, zeros = [], np.zeros((hidden, hidden), w.dtype)
        for block in np.split(w, 3):
            copy = np.concatenate([zeros, block], 1)
            copy += rng.normal(0.0, noise * float(w.std()), copy.shape).astype(w.dtype)
            parts += [np.concatenate([block, zeros], 1), copy]
        return np.concatenate(parts)

    def zero_cols(w):
        return np.concatenate([w[:, :hidden], np.zeros((w.shape[0], wide - hidden), w.dtype), w[:, hidden:]], 1)

    report = []
    for name, (offset, shape) in target_tensors.items():
        source_offset, source_shape = source_tensors[name]
        w = weights[source_offset:source_offset + source_shape[0] * source_shape[1]].reshape(source_shape)
        if name == 'fusion':
            out, action = np.tile(w, (factor, 1)), 'tiled'
        elif name.startswith('mingru'):
            out, action = mingru(w), 'grown'
        elif name in ('actor', 'critic_in'):
            out, action = zero_cols(w), 'zero-cols'
        else:
            out, action = w, 'copied'
        assert out.shape == shape, (name, out.shape, shape)
        target[offset:offset + out.size] = out.ravel()
        report.append((name, source_shape, shape, action, w.size, out.size))
    return target, target_arch, report


def read_checkpoint(path):
    """(architecture, metadata, flat weights) of a published v4 checkpoint."""
    path = Path(path)
    metadata = json.loads(Path(str(path) + '.json').read_text())
    if metadata.get('architecture') != layout.V4_ARCHITECTURE:
        raise ValueError(f"Surgery reads {layout.V4_ARCHITECTURE} checkpoints, not {metadata.get('architecture')!r}")
    if metadata.get('obs_size') not in (layout.V4_OBS_SIZE, layout.V4_OBS_TOTAL):
        raise ValueError(f"Checkpoint reads {metadata.get('obs_size')} observation floats, layout.py expects {layout.V4_OBS_SIZE} or {layout.V4_OBS_TOTAL}")
    weights = np.fromfile(path, dtype='<f4')
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata.get('weights_sha256'):
        raise ValueError(f'Checkpoint weights differ from the sidecar hash: {path}')
    arch = architecture(metadata['hidden'], metadata['num_layers'], metadata['aim_fourier'],
                        metadata['aim_ar'], metadata.get('v4_shape'))
    expected = layout.policy_v4_weights(arch['hidden'], arch['num_layers'],
                                        **{k: v for k, v in arch.items() if k not in ('hidden', 'num_layers')})
    if weights.size != expected:
        raise ValueError(f'Checkpoint holds {weights.size} floats, its architecture implies {expected}')
    return arch, metadata, weights


def grow_xl(weights, source_arch, target_arch, noise=0.0, seed=0):
    """(flat target weights, report rows): function-preserving width scaling for v5-XL.

    Supports growing `hidden` (fractional or integer Net2WiderNet via norm-stratified
    duplication), `pre_ffn_dim` & `ffn_dim` (exact zero-col extension on *_out so new
    SiLU/ReLU neurons contribute 0.0 at step 0), and integer-multiple `critic_dim`
    (exact Net2WiderNet duplication preserving all three critic LayerNorms).
    For frozen pool opponents pass noise=0.0; for the learner pass noise=0.005.
    """
    H0, H1 = source_arch['hidden'], target_arch['hidden']
    C0, C1 = source_arch['critic_dim'], target_arch['critic_dim']
    PF0, PF1 = source_arch['pre_ffn_dim'], target_arch['pre_ffn_dim']
    F0, F1 = source_arch['ffn_dim'], target_arch['ffn_dim']
    if H1 < H0 or PF1 < PF0 or F1 < F0 or (C0 and (C1 < C0 or C1 % C0 != 0)):
        raise ValueError(f'grow_xl requires non-shrinking widths and integer critic_dim multiple: '
                         f'H {H0}->{H1}, PF {PF0}->{PF1}, F {F0}->{F1}, C {C0}->{C1}')
    rng = np.random.default_rng(seed)
    s_ts, t_ts = tensors(source_arch), tensors(target_arch)
    target = initialise(target_arch, seed)

    # Norm-stratified duplication indices for hidden (preserves LayerNorm mean/var closely)
    extra_h = H1 - H0
    if extra_h > 0:
        foff, fshape = s_ts['fusion']
        fus = weights[foff:foff + fshape[0] * fshape[1]].reshape(fshape)
        order = np.argsort(np.linalg.norm(fus, axis=1))
        dup_h = order[np.linspace(0, H0 - 1, extra_h, dtype=int)]
        h_mult = np.ones(H0, dtype=np.float32)
        for j in dup_h:
            h_mult[j] += 1.0
    else:
        dup_h = np.array([], dtype=int)
        h_mult = np.ones(H0, dtype=np.float32)
    c_fac = (C1 // C0) if C0 else 1

    def grow_h_rows(w, blocks=1):
        if extra_h == 0:
            return w.copy()
        parts = []
        for blk in np.split(w, blocks):
            extra = blk[dup_h].copy()
            if noise > 0:
                extra += rng.normal(0.0, noise * float(blk.std()), extra.shape).astype(np.float32)
            parts.append(np.concatenate([blk, extra], axis=0))
        return np.concatenate(parts, axis=0)

    def grow_h_cols(w, span=None):
        span = H0 if span is None else span
        if extra_h == 0:
            return w.copy()
        base = w[:, :span] / h_mult[None, :]
        extra = base[:, dup_h]
        return np.concatenate([base, extra, w[:, span:]], axis=1)

    report = []
    for name, (toff, tshape) in t_ts.items():
        if name not in s_ts:
            report.append((name, None, tshape, 'initialised', 0, tshape[0] * tshape[1]))
            continue
        soff, sshape = s_ts[name]
        w = weights[soff:soff + sshape[0] * sshape[1]].reshape(sshape)
        view = target[toff:toff + tshape[0] * tshape[1]].reshape(tshape)
        if name == 'fusion':
            view[:] = grow_h_rows(w, 1)
        elif name.startswith('mingru'):
            view[:] = grow_h_rows(grow_h_cols(w, H0), 3)
        elif name in ('pre_ffn_in', 'ffn_in'):
            w2 = grow_h_cols(w, H0)
            view[:w2.shape[0], :] = w2
        elif name in ('pre_ffn_out', 'ffn_out'):
            w2 = grow_h_rows(w, 1)
            view[:, :w2.shape[1]] = w2
            view[:, w2.shape[1]:] = 0.0
        elif name in ('actor', 'belief_b1'):
            view[:] = grow_h_cols(w, H0)
        elif name == 'critic_in':
            w2 = grow_h_cols(w, H0)
            parts = [w2]
            for _ in range(1, c_fac):
                cp = w2.copy()
                if noise > 0:
                    cp += rng.normal(0.0, noise * float(w2.std()), cp.shape).astype(np.float32)
                parts.append(cp)
            view[:] = np.concatenate(parts, axis=0)
        elif name in ('critic_b1', 'critic_b2'):
            w_c = np.tile(w, (1, c_fac)) / np.float32(c_fac)
            parts = [w_c]
            for _ in range(1, c_fac):
                cp = w_c.copy()
                if noise > 0:
                    cp += rng.normal(0.0, noise * float(w_c.std()), cp.shape).astype(np.float32)
                parts.append(cp)
            view[:] = np.concatenate(parts, axis=0)
        elif name == 'critic_out':
            view[:] = np.tile(w, (1, c_fac)) / np.float32(c_fac)
        else:
            copied = graft(name, w, view, source_arch, target_arch)
            action = 'copied' if copied == view.size == w.size else 'resized'
            report.append((name, sshape, tshape, action, copied, view.size))
            continue
        action = 'copied' if sshape == tshape else 'grow_xl'
        report.append((name, sshape, tshape, action, w.size, view.size))
    return target, report


def revive_buttons(weights, arch, chord_scale=0.35, hold2_mix=0.93, hold4_mix=0.86, noise=0.02, seed=0):
    """(flat target weights, report rows): revive single-slot buttons and short holds.

    Muon on the 165-row actor matrix can collapse casting into multi-slot chords
    (1+2+3, ALL, J+2+3) while pushing single-slot buttons (1, 2, 3, J+1, J+2, J+3)
    and short holds (h=2, h=4) 25-40 nats below active logits (p < 1e-12), where
    Shannon entropy gradients vanish (~1e-16) and aim_ar blocks for single-slot
    buttons stay untrained.

    This preserves idle/jump timing and exact v4/v5 binary compatibility by:
      1. Transplanting the trained ground-cast (14: 1+2+3) and jump-cast (15: ALL,
         13: J+2+3) button vectors into single-slot buttons (2,4,8 and 3,5,9) at
         0.96x scale with small symmetry-breaking noise.
      2. Cloning the donor aim_ar blocks into the single-slot aim blocks so step-0
         single-slot casts keep trained aim accuracy.
      3. Damping multi-slot chords (6,7,10,11,12,13,14,15) by `chord_scale` so
         single-slot presses own initial casts (without masking chords out).
      4. Lifting dead hold bins (h=2, h=4) to `hold2_mix`/`hold4_mix` of h=1 so
         short holds re-enter the active PPO gradient window (~2-5% exploration).
    """
    out = np.array(weights, dtype='<f4', copy=True)
    ts = tensors(arch)
    off, (rows, cols) = ts['actor']
    W = out[off:off + rows * cols].reshape(rows, cols)
    rng = np.random.default_rng(seed)

    rsegs, _ = segments('actor', arch)
    btn_off = hold_off = None
    aim_offs = {}
    cur = 0
    for lbl, sz, _ in rsegs:
        if lbl == 'buttons':
            btn_off = cur
        elif lbl == 'hold':
            hold_off = cur
        elif lbl.startswith('aim') and (lbl.endswith('.constant') or lbl.endswith('.logits')):
            aim_offs[int(lbl[3:lbl.index('.')])] = cur
        cur += sz
    if btn_off is None or hold_off is None:
        raise ValueError('revive_buttons requires actor buttons and hold segments')
    aim_span = 1 + 2 * arch['aim_fourier'] if arch['aim_fourier'] else layout.ACT_AIM

    B = W[btn_off:btn_off + layout.ACT_BUTTONS].copy()
    H = W[hold_off:hold_off + layout.ACT_HOLD].copy()
    A = {b: W[aim_offs[b]:aim_offs[b] + aim_span].copy() for b in aim_offs}

    w_g14 = B[14]
    w_j15, w_j13 = B[15], B[13]
    use_j13 = float(np.linalg.norm(w_j13)) >= 0.85 * float(np.linalg.norm(w_j15))
    std_b = float(B.std()) or 1e-3

    def noisy(vec, scale=1.0, std=std_b):
        return (scale * vec + rng.normal(0.0, noise * std, vec.shape)).astype(np.float32)

    # Ground single-slots (1, 2, 3) all inherit trained ground-cast trigger (1+2+3).
    for b in (2, 4, 8):
        W[btn_off + b] = noisy(w_g14, 0.96)
    # Jump single-slots: J+1, J+3 inherit ALL; J+2 inherits J+2+3 when strong (Bow-latched cast).
    W[btn_off + 3] = noisy(w_j15, 0.96)
    W[btn_off + 5] = noisy(w_j13 if use_j13 else w_j15, 0.96)
    W[btn_off + 9] = noisy(w_j15, 0.96)

    for c in (6, 7, 10, 11, 12, 13, 14, 15):
        W[btn_off + c] = (chord_scale * B[c]).astype(np.float32)

    if len(A) == layout.ACT_BUTTONS:
        donors = ((2, 14), (4, 14), (8, 14),
                  (3, 15), (5, 13 if use_j13 else 15), (9, 15))
        for b, donor in donors:
            W[aim_offs[b]:aim_offs[b] + aim_span] = A[donor]

    std_h = float(H.std()) or 1e-3
    W[hold_off + 1] = noisy(H[0], hold2_mix, std_h)
    W[hold_off + 2] = noisy(H[0], hold4_mix, std_h)

    report = []
    for name, (_, shape) in ts.items():
        sz = shape[0] * shape[1]
        report.append((name, shape, shape, 'revived' if name == 'actor' else 'copied', sz, sz))
    return out, report


def format_report(report, source_arch, target_arch, source):
    changed = {k: (source_arch[k], target_arch[k]) for k in ARCH_KEYS if source_arch[k] != target_arch[k]}
    lines = [f'surgery {source}',
             '  ' + (', '.join(f'{k} {was} -> {now}' for k, (was, now) in changed.items()) or 'identical architecture'),
             '',
             f"{'tensor':<12} {'source':>14} {'target':>14}  {'action':<12} {'floats kept':>21}"]
    shape = lambda s: '-' if s is None else f'{s[0]}x{s[1]}'
    kept = total = 0
    for name, was, now, action, copied, size in report:
        kept, total = kept + copied, total + size
        share = '' if not size else f' ({100.0 * copied / size:5.1f}%)'
        lines.append(f'{name:<12} {shape(was):>14} {shape(now):>14}  {action:<12} {copied:>12,}{share}')
    lines += ['', f"{'total':<12} {'':>14} {'':>14}  {'':<12} {kept:>12,}"
                  f"{'' if not total else f' ({100.0 * kept / total:5.1f}%)'} of {total:,}"]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Carry a v4 checkpoint into a changed v4 architecture.')
    parser.add_argument('source', help='an existing .bin with its .bin.json sidecar')
    parser.add_argument('target', help='the .bin to write; it must not exist')
    for key in ARCH_KEYS:
        parser.add_argument('--' + key.replace('_', '-'), type=int, help=f'target {key} (default: the source\'s)')
    parser.add_argument('--seed', type=int, default=0, help='seed for the weights that have to be initialised')
    parser.add_argument('--zero-ffn', action='store_true',
                        help='zero a newly created ffn_out so ffn_dim 0 -> N embeds as exact identity (KL = 0)')
    parser.add_argument('--zero-v5', action='store_true',
                        help='zero all newly added Native v5 actor-path connections (ffn_out, pre_ffn_out, flat geo_ext cols, fusion entity_attn cols) for exact 0.000e+00 actor embedding')
    parser.add_argument('--grow-xl', action='store_true',
                        help='function-preserving XL scaling: norm-stratified Net2WiderNet on hidden, zero-col extension on pre_ffn_out/ffn_out, and exact Net2WiderNet on critic_dim')
    parser.add_argument('--grow-noise', type=float, default=0.0,
                        help='symmetry-breaking noise on duplicated units for --grow-xl (0.0 for frozen opponents, 0.005 for learner)')
    parser.add_argument('--revive-buttons', action='store_true',
                        help='transplant trained chord-cast button & aim_ar heads into dead single-slot buttons (1,2,3,J+1,J+2,J+3), damp multi-slot chords, and lift dead short holds (h=2,h=4)')
    parser.add_argument('--chord-scale', type=float, default=0.35, help='multi-slot chord weight damping for --revive-buttons (default 0.35)')
    parser.add_argument('--hold2-mix', type=float, default=0.93, help='h=2 weight scale relative to h=1 for --revive-buttons (default 0.93)')
    parser.add_argument('--hold4-mix', type=float, default=0.86, help='h=4 weight scale relative to h=1 for --revive-buttons (default 0.86)')
    parser.add_argument('--widen', type=int, help='instead: grow hidden this many times by duplicating units, '
                                                  'keeping the policy (see widen); no other change allowed')
    parser.add_argument('--widen-noise', type=float, default=0.01, help='symmetry-breaking noise on the copies, x tensor std')
    parser.add_argument('--widen-init', choices=('copy', 'zero'), default='copy',
                        help='copy: duplicate units (Net2WiderNet, see widen); zero: fresh units with zero '
                             'outgoing weights, the actor exactly preserved (see widen_zero)')
    args = parser.parse_args(argv)

    source_arch, metadata, weights = read_checkpoint(args.source)
    if args.widen:
        if any(getattr(args, k) is not None for k in ARCH_KEYS):
            parser.error('--widen sets hidden itself and changes nothing else')
        if args.widen_init == 'zero':
            target, target_arch, report = widen_zero(weights, source_arch, args.widen, args.widen_noise, args.seed)
        else:
            target, target_arch, report = widen(weights, source_arch, args.widen, args.widen_noise, args.seed)
    else:
        target_arch = dict(source_arch, **{k: v for k, v in vars(args).items() if k in source_arch and v is not None})
        if args.grow_xl:
            target, report = grow_xl(weights, source_arch, target_arch, noise=args.grow_noise, seed=args.seed)
        else:
            target, report = surgery(weights, source_arch, target_arch, args.seed, zero_ffn=args.zero_ffn, zero_v5=args.zero_v5)
        if args.revive_buttons:
            target, report = revive_buttons(target, target_arch, chord_scale=args.chord_scale,
                                            hold2_mix=args.hold2_mix, hold4_mix=args.hold4_mix, seed=args.seed)
    print(format_report(report, source_arch, target_arch, args.source))

    kept = sum(row[4] for row in report)
    config = dict(metadata['config'])
    config.update({k: v for k, v in (('hidden', target_arch['hidden']), ('layers', target_arch['num_layers']),
                                     ('aim_fourier', target_arch['aim_fourier']), ('aim_ar', target_arch['aim_ar']),
                                     ('v4_shape', v4_shape(target_arch))) if k in config})
    config['surgery'] = dict(source=str(Path(args.source).resolve()), source_sha256=metadata['weights_sha256'],
                             changed={k: [source_arch[k], target_arch[k]] for k in ARCH_KEYS
                                      if source_arch[k] != target_arch[k]},
                             kept_floats=kept, total_floats=int(target.size), seed=args.seed)
    if args.widen:
        config['surgery'].update(widen=args.widen, widen_init=args.widen_init, widen_noise=args.widen_noise)
    elif args.grow_xl:
        config['surgery'].update(grow_xl=True, grow_noise=args.grow_noise)
    elif args.zero_v5:
        config['surgery']['zero_v5'] = True
    elif args.zero_ffn:
        config['surgery']['zero_ffn'] = True
    if args.revive_buttons:
        config['surgery'].update(revive_buttons=True, chord_scale=args.chord_scale)
    out_obs_size = layout.V4_OBS_TOTAL if target_arch['geo_ext'] else layout.V4_OBS_SIZE
    written = write_checkpoint(args.target, target.tofile, obs_size=out_obs_size,
                               hidden=target_arch['hidden'], num_layers=target_arch['num_layers'],
                               architecture=layout.V4_ARCHITECTURE, game_steps=metadata['step'],
                               learner_steps=metadata['learner_steps'], config=config,
                               aim_fourier=target_arch['aim_fourier'], aim_ar=target_arch['aim_ar'],
                               v4_shape=v4_shape(target_arch))
    print(f"\nwrote {args.target}  {written['weights_sha256']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

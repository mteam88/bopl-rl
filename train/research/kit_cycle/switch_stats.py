"""KC08 masked button distributions on the same recurrent histories.

Counts describe input choices, not ability activations. The pilot's previous
buttons determine the origin for *all* policies. A locked decision and the
mandatory release of a Bow bit are not voluntary changes.
"""
import numpy as np
import torch

import balance

# eval/layout.py v4, aim Fourier order 4 with autoregressive aim.
PREVIOUS = 166
GAMES = sum(balance.SIZES)
CODES = np.arange(16, dtype=np.uint8)
POLICIES = ('teacher', 'blend', 'student')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@torch.no_grad()
def capture(data, teacher, blend, student, path, sampled):
    """Write one exclusive game-major archive. Inputs are raw distill.labels."""
    obs, mask, active = data
    require(active.ndim == 2 and active.shape[1] == GAMES and len(active) and
            active.dtype == torch.bool, 'active shape')
    live = active.detach().cpu().numpy().T
    require(live[:, 0].all() and live[:, -1].any() and
            not (live[:, 1:] & ~live[:, :-1]).any(), 'active prefixes')

    def rows(x, width, dtype, columns):
        require(x.shape == (*active.shape, width) and x.dtype == dtype, 'tensor layout')
        return x[..., columns].detach().contiguous().cpu().numpy().transpose(1, 0, 2)[live]

    history = rows(obs, 4836, torch.float32, slice(PREVIOUS + 3, PREVIOUS + 8))
    bits = history[:, :4]
    left = history[:, 4] * 16
    require(((bits == 0) | (bits == 1)).all() and np.isin(left, CODES).all(), 'previous action')
    require(sampled.shape == active.shape and sampled.dtype in (torch.float32, torch.uint8, torch.int32, torch.int64),
            'actions')
    codes = sampled.detach().cpu().numpy().T[live]
    require(np.isin(codes, CODES).all(), 'sampled buttons')
    record = dict(sampled=codes.astype(np.uint8), lengths=live.sum(1, dtype=np.int32),
                  previous=bits.astype(np.uint8) @ np.array([1, 2, 4, 8], np.uint8),
                  hold_left=left.astype(np.uint8),
                  legal=rows(mask, 277, torch.bool, slice(256, 272)),
                  logits=np.stack([rows(x, 165, torch.float32, slice(144, 160))
                                   for x in (teacher, blend, student)], axis=1))
    summary = _summarize(**record)
    with open(path, 'xb') as stream:
        np.savez(stream, **record)
    return summary


def read(path, lengths, latched, buttons):
    """Rebuild from saved rows and cross-check both clocks per raw game."""
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == ['hold_left', 'legal', 'lengths', 'logits', 'previous', 'sampled'],
                'archive fields')
        for counts in (lengths, latched):
            require(len(counts) == GAMES and all(type(n) is int for n in counts), 'raw counts')
        require(np.array_equal(archive['lengths'], lengths), 'game lengths')
        return _summarize(**archive, latched=latched, buttons=buttons)


def _summarize(lengths, previous, hold_left, legal, logits, sampled, latched=None, buttons=None):
    require(lengths.dtype == np.int32 and lengths.shape == (GAMES,) and
            (lengths > 0).all(), 'lengths')
    offsets = np.r_[0, lengths.cumsum()]
    n = offsets[-1]
    require(previous.dtype == hold_left.dtype == np.uint8 and
            previous.shape == hold_left.shape == (n,) and
            (previous < 16).all() and (hold_left < 16).all(), 'history')
    require(legal.dtype == np.bool_ and legal.shape == (n, 16), 'mask')
    require(logits.dtype == np.float32 and logits.shape == (n, 3, 16) and
            np.isfinite(logits).all(), 'logits')
    first = np.zeros(n, bool)
    first[offsets[:-1]] = True
    locked = hold_left > 0
    require(not (previous[first].any() or locked[first].any()), 'opening')
    if latched is not None:
        require(np.array_equal(np.add.reduceat(locked, offsets[:-1], dtype=np.int64), latched),
                'latched counts')

    # bopl_mask_controls, flags=0. Each forbidden ability singleton must
    # be a previously pressed bit, and blocks every combination using it.
    release = (~legal[:, [2, 4, 8]]) @ np.array([2, 4, 8], np.uint8)
    require(not ((release & ~previous)[~locked]).any(), 'release bits')
    expected = np.where(locked[:, None], CODES == previous[:, None],
                        (CODES & release[:, None]) == 0)
    require(np.array_equal(legal, expected), 'button mask')
    before = np.flatnonzero(~first) - 1
    require(sampled.shape == (n,) and sampled.dtype == np.uint8 and (sampled < 16).all() and
            legal[np.arange(n), sampled].all() and
            np.array_equal(sampled[before], previous[before + 1]), 'illegal action')
    if buttons is not None:
        bits = (sampled[:, None] & [1, 2, 4, 8]) != 0
        require(np.array_equal(np.add.reduceat(bits, offsets[:-1], axis=0, dtype=np.int64), buttons),
                'applied button totals')
    after = hold_left[before + 1]
    require(np.where(locked[before], after + 1 == hold_left[before],
                     np.isin(after, [0, 1, 3, 7, 15])).all(), 'hold transition')

    out = {}
    for name, group in balance.layout():
        sl = slice(offsets[group.start], offsets[group.stop])
        out[name] = _group(previous[sl], first[sl], locked[sl], legal[sl], logits[sl], sampled[sl])
    return out


def _group(previous, first, locked, legal, logits, sampled):
    forced = ~locked & ~legal[np.arange(len(previous)), previous]
    voluntary = ~(first | locked | forced)
    prev = previous[voluntary, None]
    src, dst = prev & 14, CODES & 14
    events = dict(repeat=prev == CODES, jump_only=(prev ^ CODES) == 1,
                  start=(src == 0) & (dst != 0), release=(src != 0) & (dst == 0),
                  change=(src != 0) & (dst != 0) & (src != dst))
    out = dict(decisions=len(previous), first=int(first.sum()), latched=int(locked.sum()),
               forced_change=int(forced.sum()), voluntary=len(prev),
               from_idle=int((src == 0).sum()), from_held=int((src != 0).sum()),
               distributions={}, mean_tv_to_teacher={})
    out['student_counts'] = {k: int(event[np.arange(len(prev)), sampled[voluntary]].sum())
                             for k, event in events.items()}
    for name, raw in zip(POLICIES, logits.transpose(1, 0, 2), strict=True):
        z = np.where(legal, raw.astype(np.float64), -np.inf)
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        # Direct sums preserve tiny switch probabilities near a certain repeat.
        free = p[voluntary]
        out['distributions'][name] = {k: float(free[event].sum()) for k, event in events.items()}
        if name == 'teacher':
            teacher = p
        else:
            tv = 0.5 * np.abs(p - teacher).sum(axis=1)
            out['mean_tv_to_teacher'][name] = dict(
                all=float(tv.mean()), voluntary=float(tv[voluntary].mean()) if len(prev) else None)
    return out

"""Observed button persistence only. The tapes do not indicate a charged dash."""
from hashlib import sha256
from itertools import permutations
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np

from kb13_mass import H, RIVALS, checked

C13 = 'aefdd5c2a7ebde0460fb3221167035d219b554c0efb136ef86a725a1aeb306e1'
ORDERS = tuple(permutations((16, 28, 14)))
BITS = (2, 4, 8)
ROLL_CODES = [sum(1 << c for c in range(16) if c & bit) for bit in BITS]


def events(tape, slot):
    bit = BITS[slot]
    pressed = bool(tape[31, 1] & bit)
    fired = bool(tape[31, 12+slot] > 0)
    joint = fired and pressed
    other_ready = any(j != slot and tape[31, 1] & b and tape[31, 9+j] == 1
                      for j, b in enumerate(BITS))
    flags = dict(starts=1, any_ability=bool(tape[31, 1] & 14), pressed=pressed,
                 multi=pressed and bool(tape[31, 1] & (14 ^ bit)), co_ready=pressed and other_ready,
                 fired=fired, failed=pressed and not fired, without_press=fired and not pressed,
                 joint=joint)
    if not joint:
        return flags
    window = tape[31:47, 1]
    off = np.flatnonzero((window & bit) == 0)
    n = int(off[0]) if len(off) else len(window)
    flags.update({f'held_{k}': n >= k for k in (2, 4, 8, 16)})
    flags.update(released=bool(len(off)), censored=not len(off) and n < 16)
    if len(window) == 1:
        flags['ended'] = True
    else:
        mask = int(tape[32, 22])
        on, off = bool(mask & ROLL_CODES[slot]), bool(mask & (65535 ^ ROLL_CODES[slot]))
        if not on and not off:
            raise ValueError('empty mask')
        flags['both' if on and off else 'keep_only' if on else 'release_only'] = True
        flags['full_mask'] = mask == 65535
        flags['all_buttons'] = tape[32, 1] == 15
        flags['voluntary_keep'] = on and off and n >= 2
    return flags


def summarize(rows):
    def vector(key):
        return np.bincount([m for m, _ in rows], [int(x.get(key, 0)) for _, x in rows], minlength=124)

    totals = {key: int(vector(key).sum()) for key in (
        'starts', 'any_ability', 'pressed', 'multi', 'co_ready', 'fired', 'failed', 'without_press', 'joint', 'ended',
        'both', 'keep_only', 'release_only', 'full_mask', 'all_buttons', 'voluntary_keep', 'released', 'censored')}
    result = dict(counts=totals, held={})
    counts = vector('joint')
    result['joint_maps'] = int(np.count_nonzero(counts))
    for k in (2, 4, 8, 16):
        d = vector(f'held_{k}')
        estimate = None
        if counts.sum():
            p = d.sum()/counts.sum()
            width = 1.96*np.sqrt(124/123)*np.linalg.norm(d-p*counts)/counts.sum()
            estimate = [100*p, 100*width]
        result['held'][str(k)] = dict(n=int(d.sum()), pct=estimate)
    if (sum(totals[key] for key in ('ended', 'both', 'keep_only', 'release_only')) != totals['joint']
            or totals['released']+totals['censored']+result['held']['16']['n'] != totals['joint']):
        raise ValueError('accounting')
    return result


def groups(rows):
    return {key: summarize([(m, x) for r, m, x in rows if key in ('all', r)])
            for key in ('all', *RIVALS)}


def earlier(folder):
    root = Path('native/artifacts/rl/kb13')
    done = json.loads(checked(root/'complete.json', C13))
    history = json.loads(checked(folder/'complete.json', H))
    results = {}
    for side, mode in enumerate(('random', 'counter')):
        rows = []
        for rival in RIVALS:
            for order, kit in enumerate(ORDERS):
                name = f'mixed_{rival}_{order}.npz'
                stem = f'{rival}_{mode}_{order}_mixed'
                batch = root/(stem+'.npz')
                replay = checked(folder/name, history['files'][name])
                raw = checked(batch, done['batches'][stem])
                with np.load(BytesIO(replay)) as data, np.load(BytesIO(raw)) as archive:
                    mask = data['stages'][2, :, 5]
                    levels, draws, tape = data['levels'], data['sampled'][2, :, side], archive['tape']
                    for lane in np.flatnonzero(mask):
                        game = tape[:, lane]
                        event = events(game[game[:, 22] >= 0], kit.index(16))
                        if event['pressed'] != draws[lane]:
                            raise ValueError('packet')
                        rows.append((rival, levels[lane], event))
        if len(rows) != 2808:
            raise ValueError('ready pairs')
        results[mode] = groups(rows)
    return dict(history=H, seal=C13, groups=results)


def follow(records):
    natural, edited = [], []
    for row in records:
        m, r, kit = row['map'], row['rival'], row['kit']
        slot = kit.index(16)
        t = row['base']['tape']
        if row['root'] == 31:
            edited.append((r, m, events(row['early']['tape'], slot)))
        if (len(t) > 31 and t[31, 22] == 65535 and t[31, 2] == 0 and tuple(t[31, 6:9]) == tuple(kit)
                and t[31, 9+slot] == 1 and not t[:31, 12:15].any() and not (t[:31, 1] & 14).any()):
            natural.append((r, m, events(t, slot)))
    return dict(natural=groups(natural), edited=groups(edited))


def current(pin, seal, primary):
    import kb14_rank as rank
    from kb14_rank import audit, h, k, need, study
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT
         and Path(sys.prefix) == study.A/'venv' and pin == rank.P
         and not any(key.startswith('BOPL') for key in os.environ)
         and os.getenv('NVIDIA_TF32_OVERRIDE') == '0', 'environment')
    k.guard()
    close = study.OUT/'complete.json'
    need(h.sha(close) == seal and h.sha(study.OUT/'report.json') == primary, 'primary seals')
    verified = audit.verify(pin, seal)
    need(verified['report'] == primary, 'primary')
    result = follow(audit.records(h.read(close)['batches']))
    edits = result['edited']['all']['counts']
    need(edits['starts'] == edits['pressed'] == verified['all']['edits']
         and edits['fired'] == verified['all']['roll_early'] and h.sha(close) == seal, 'counts')
    k.guard()
    return dict(pin=pin, seal=seal, primary=primary, groups=result)


if __name__ == '__main__':
    if sys.argv[1] == 'kb13':
        report = earlier(Path(sys.argv[2]))
    elif sys.argv[1] == 'kb14':
        report = current(*sys.argv[2:])
    else:
        raise ValueError('study')
    report['source'] = sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))

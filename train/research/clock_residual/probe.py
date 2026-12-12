"""Offline residual diagnosis on the 14 archived Mac development games only."""
import ctypes as C
import json
import math
import os
import shutil
from collections import Counter
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
os.environ.update(DOTNET_PROCESSOR_COUNT='1', DOTNET_EnableDiagnostics='0')
sys.path.insert(0, str(HERE.parent / 'mac_runtime'))
import clock as c
import numpy as np

REF = c.ROOT / 'sim/Native/bin/Release/net8.0/linux-x64/publish/BoplSimNative.so'
MASK64 = (1 << 64) - 1


def draws(seed):
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & MASK64
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        yield ((z ^ (z >> 31)) >> 11) / 2**53


def sample(a, rng, truth):
    chosen = a.decision
    miss = None
    for idx, name, sl in [(1, 'buttons', slice(256, 272)), (0, 'aim', slice(0, 256)), (2, 'hold', slice(272, 277))]:
        u = next(rng)
        mask = a.mask[sl].astype(bool)
        scores = a.logits[sl]
        weights = [math.exp(float(x)) if ok else 0.0 for x, ok in zip(scores - scores[mask].max(), mask)]
        prefix = np.cumsum(weights)
        total = float(prefix[-1])
        assert chosen[idx] == prefix.searchsorted(u * total, side='right')
        if idx == 2 or chosen[idx] == truth[idx] or miss:
            continue
        target = truth[idx]
        assert mask[target]
        b = target if target < chosen[idx] else target - 1
        p = float(prefix[b]) / total
        logit = lambda x: math.log(x) - math.log1p(-x)
        miss = dict(head=name, uniform=u, target_edge=p, gap=abs(p-u),
                    min_logit_delta=abs(logit(p)-logit(u))/2,
                    target_prob=weights[target]/total, predicted_prob=weights[chosen[idx]]/total)
    return miss


def new_agent(stack, path, m, g, delay):
    a = stack.enter_context(c.Agent(path, players=2, player=g['agent_index']))
    a.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
    a.lib.bopl_agent_set_map.restype = None
    a.lib.bopl_agent_set_map(a.handle, m['level'])
    a.reset(g['seed'])
    assert a.is_policy and a.id == 'policy:' + g['agent_sha256'] and a.observation_delay == delay
    return a


def export_root(tmp):
    # Sep .NET binary expects Assets/ at root; map the split game files without changing any.
    for dst, src in [('Assets', 'game/Assets'), ('sim', 'sim'), ('native', 'native')]:
        (tmp / dst).symlink_to(c.ROOT / src, target_is_directory=True)
    os.environ['BOPL_SIM_EXPORT'] = str(tmp)


def actor_diff(a, b):
    assert a.observation.shape == b.observation.shape == (4836,)
    ix = np.flatnonzero(a.observation != b.observation)
    return ix[(ix < 4764) | (ix >= 4812)]  # discard the 48 critic-only fields


def check_form(wire, plain, state, clean):
    # Revert only the documented fields in a disposable byte string. No modified state is fed to an agent.
    if wire == plain:
        return []
    row = state.entities[0].__class__
    base = C.sizeof(state.header) + C.sizeof(state.players[0]) * state.header.player_count
    copy = bytearray(wire)
    owners = []
    for i, ent in enumerate(state.entities[:state.header.entity_count]):
        if not ent.flags & (1 << 25):
            continue
        owners.append(ent.owner)
        dst = row.from_buffer(copy, base + i * C.sizeof(row))
        dst.flags &= ~(3 << 24)
        dst.rotation = clean.entities[i].rotation
        dst.angular_velocity = clean.entities[i].angular_velocity
    assert copy == plain
    return owners


def check_creators(q32, dotnet, state, stats):
    if q32 == dotnet:
        return
    # The installed September .NET reference predates creator flags. Test that this
    # alone accounts for all wire differences. This is never used for inference.
    row = type(state.entities[0])
    base = C.sizeof(state.header) + C.sizeof(state.players[0]) * state.header.player_count
    copy = bytearray(q32)
    for i, ent in enumerate(state.entities[:state.header.entity_count]):
        creator = (ent.flags >> 16) & 255
        if creator:
            assert creator in (1, 2) and not ent.owner
            stats[f'creator_{creator}_rows'] += 1
            row.from_buffer(copy, base + i * C.sizeof(row)).flags &= ~(255 << 16)
    assert copy == dotnet


def run(g, sims, zero, report):
    m, inputs = c.decode(c.JOURNAL.parent / Path(g['replay']).name)
    assert m['sha256'] == g['replay_sha256'] and m['ticks'] == 240 + g['ticks']
    assert m['catalog'] == g['catalog_hash'] and m['source'] == g['source_hash']
    seat = g['agent_index']
    assert seat == 1 and g['warmup_ticks'] == 240 and not g['failed']
    info = dict(round=g['round'], map=m['level'], kit=m['players'][seat]['abilities'],
                ticks=g['ticks'], decisions=g['decisions'], first={})
    first = info['first']
    stats = Counter()
    rng = draws(g['seed'] * 7 + seat)
    with ExitStack() as stack:
        worlds = {}
        for tag, path in sims.items():
            os.environ['BOPL_RL_FORM_BODY'] = '1' if tag == 'stamped' else '0'
            w = worlds[tag] = stack.enter_context(c.ReplayWorld(m, '/dev/null', warmup_ticks=240,
                limit=m['ticks']+1, game=path, check_identity=tag == 'dotnet'))
            ident = {k: getattr(c.LIB, f'bopl_rl_{k}_hash')(w.handle).decode() for k in ('catalog', 'source')}
            assert report['identity'].setdefault(tag, ident) == ident
        agents = {tag: new_agent(stack, c.MODEL, m, g, 9) for tag in worlds}
        agents['zero'] = new_agent(stack, zero, m, g, 0)
        for e in range(g['ticks'] + 1):
            states = {k: w.state for k, w in worlds.items()}
            assert all(s.header.episode_ticks == e for s in states.values())
            wires = {k: c.state_bytes(s) for k, s in states.items()}
            stats['states'] += 1
            stats['dotnet_q32_wire_equal'] += int(wires['q32'] == wires['dotnet'])
            check_creators(wires['q32'], wires['dotnet'], states['q32'], stats)
            owners = check_form(wires['stamped'], wires['q32'], states['stamped'], states['q32'])
            if owners:
                first.setdefault('form', e)
                assert owners == [g['players'][seat]['id']] and 26 in info['kit']
                stats['form_states'] += 1
            if e == g['ticks']:
                for k, w in worlds.items():
                    assert w.ended and not w.state.header.flags & (2 | 8), (k, e)
                    assert all(bool(p.flags & 2) == q['won_round'] for p, q in zip(w.state.players, g['players']))
                break
            act = inputs[240+e]
            truth = tuple(int(act[k][seat]) for k in ('angle', 'buttons'))
            pred = {}
            for k, a in agents.items():
                status, pred[k] = a.tick(wires['q32' if k == 'zero' else k])
                assert status == 0 and a.decisions == e // 4 + 1
                stats[k + '_ticks_exact'] += int(pred[k] == truth)
            if e % 4 == 0:
                stats['decisions'] += 1
                for k, p in pred.items():
                    stats[k + '_exact'] += int(p == truth)
                    if p != truth:
                        first.setdefault(k + '_miss', e)
                a, b, oracle = agents['stamped'], agents['q32'], agents['dotnet']
                if pred['q32'] != pred['zero']:
                    first.setdefault('clock_split', e)
                assert np.array_equal(b.mask, oracle.mask)
                ix = actor_diff(b, oracle)
                if len(ix):
                    first.setdefault('dotnet_obs_diff', e)
                    stats['dotnet_actor_diff'] += 1
                    info.setdefault('first_dotnet_diff', dict(indices=ix[:6].tolist(),
                        q32=b.observation[ix[:6]].tolist(), dotnet=oracle.observation[ix[:6]].tolist()))
                if not np.array_equal(b.logits[:277], oracle.logits[:277]):
                    stats['dotnet_logits_diff'] += 1
                assert b.decision == (*truth, 0)
                assert oracle.decision == (*pred['dotnet'], 0)
                assert a.decision == (*pred['stamped'], 0)
                if 'residual' not in info:
                    assert np.array_equal(a.mask, b.mask)
                    delta = actor_diff(a, b)
                    if len(delta) and 'form_observed' not in first:
                        first['form_observed'] = e
                        info['first_obs_changed'] = len(delta)
                        info['first_obs_indices'] = delta[:5].tolist()
                        assert e == 4 * ((first['form'] + 9 + 3) // 4)
                    miss = sample(a, rng, truth)
                    if miss:
                        assert first['stamped_miss'] == e and 'form_observed' in first
                        sl = slice(256, 272) if miss['head'] == 'buttons' else slice(0, 256)
                        miss.update(stamped=pred['stamped'], recorded=truth,
                                    max_head_delta=float(np.max(np.abs(a.logits[sl] - b.logits[sl]))))
                        info['residual'] = miss
            for w in worlds.values():
                w.step(list(zip(act['angle'], act['buttons'])))
        assert stats['decisions'] == g['decisions'] and first['zero_miss'] == first['clock_split']
    report['counts'].update(stats)
    report['rounds'].append(dict(**info, counts=stats))
    print(g['round'], first, 'wire mismatches', stats['states'] - stats['dotnet_q32_wire_equal'], file=sys.stderr)


def main():
    old = json.loads((c.HERE / 'report.json').read_text())
    games = list(map(json.loads, c.JOURNAL.read_text().splitlines()))
    assert len(games) == len({g['replay_sha256'] for g in games}) == 14
    assert {g['agent_sha256'] for g in games} == {c.digest(c.MODEL)}
    paths = [c.ROOT / p for p in old['sha256']] + [REF, Path(__file__).resolve(),
              c.ROOT / 'game/Assets/Resources/SimulationReference.txt', c.ROOT / 'sim/Export/settings.json']
    hashes = lambda: {str(p.relative_to(c.ROOT)): c.digest(p) for p in paths}
    report = dict(sha256=hashes(), identity={}, counts=Counter(), rounds=[])
    assert old['sha256'].items() <= report['sha256'].items()
    with TemporaryDirectory(dir=HERE) as d:
        tmp = Path(d)
        export_root(tmp)
        zero = tmp / c.MODEL.name
        shutil.copyfile(c.MODEL, zero)
        meta = json.loads(c.SIDECAR.read_text())
        assert meta['config']['aim_ar'] == 1
        meta['config'].update(learner_delay_ticks=0, observation_delay_ticks=0)
        Path(str(zero) + '.json').write_text(json.dumps(meta))
        sims = {'dotnet': REF}
        for tag, path in c.SIMS.items():
            sims[tag] = tmp / (tag + '.so')
            shutil.copyfile(path, sims[tag])
        sims['stamped'] = sims['q32']
        for g in games:
            run(g, sims, zero, report)
    assert report['counts']['stamped_exact'] == old['q32']['totals']['d9_exact']
    assert hashes() == report['sha256']
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()

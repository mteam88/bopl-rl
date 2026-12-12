"""Attribute the archived Mac bot's input stream to a policy clock, not a win rate."""
import ctypes as C
import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

if not __debug__:
    raise RuntimeError('Run without -O: replay integrity assertions are required')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
JOURNAL = ART / 'human/20261211-204153/games.jsonl'
MODEL = ART / 'v5_h512_142b/v5-142b-ema.bin'
SIDECAR = Path(str(MODEL) + '.json')
AGENT = ART / 'libbopl_agent.so'
RESEARCH = ART / 'libbopl_research.so'
SIMS = {'q32': ROOT / 'native/target-q32/release/libbopl_sim.so', 'training': ART / 'libbopl_sim.so'}
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1', BOPL_RL_BACKEND='rust',
                  BOPL_RL_FORM_BODY='1', BOPL_RESEARCH_LIBRARY=str(RESEARCH),
                  BOPL_AGENT_LIBRARY=str(AGENT))
if hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, [max(os.sched_getaffinity(0))])
sys.path[:0] = [str(ROOT / 'eval'), str(ROOT)]
from agent_shim import Agent, state_bytes
from replay_data import ReplayWorld, decode, LIB


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(game, policies, sim, stats):
    m, inputs = decode(JOURNAL.parent / Path(game['replay']).name)
    for k, key in [('sha256', 'replay_sha256'), ('catalog', 'catalog_hash'), ('source', 'source_hash'),
                   ('level', 'map'), ('mode', 'game_mode'), ('stocks', 'stocks'), ('ticks', 'level_ticks')]:
        assert m[k] == game[key], (game['round'], k)
    seat = game['agent_index']
    assert len(m['players']) == len(game['players']) == 2 and not game['failed']
    for i, (p, q) in enumerate(zip(game['players'], m['players'])):
        assert all(p[k] == q[k] for k in ('id', 'team', 'abilities', 'keyboard'))
        assert p['agent'] == (i == seat)
    assert m['players'][seat]['team'] != m['players'][1-seat]['team']
    warmup = game['warmup_ticks']
    assert warmup == 240 and m['ticks'] == warmup + game['ticks']
    assert not inputs[:warmup]['angle'].any() and not inputs[:warmup]['buttons'].any()
    assert not inputs['delay'][:, seat].any()  # replay transport, NOT observation age
    assert game['decisions'] == (game['ticks'] + 3) // 4
    counts = Counter()
    first_miss, first_split = {}, None
    with ExitStack() as stack:
        w = stack.enter_context(ReplayWorld(m, '/dev/null', limit=m['ticks']+1, game=sim,
                                           warmup_ticks=warmup, check_identity=False))
        identity = {k: getattr(LIB, f'bopl_rl_{k}_hash')(w.handle).decode() for k in ('source', 'catalog')}
        assert stats.setdefault('sim_identity', identity) == identity
        agents = {d: stack.enter_context(Agent(path, players=2, player=seat)) for d, path in policies.items()}
        for d, a in agents.items():
            a.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
            a.lib.bopl_agent_set_map.restype = None
            a.lib.bopl_agent_set_map(a.handle, m['level'])
            a.reset(game['seed'])  # sampler seed, distinct from m['seed'] for the world
            assert a.is_policy and a.id == 'policy:' + game['agent_sha256']
            assert a.warmup_ticks == warmup and a.observation_delay == d and a.lib.bopl_agent_repeat(a.handle) == 4
        for e, act in enumerate(inputs[warmup:]):
            if w.ended:
                break
            assert w.state.header.episode_ticks == e
            wire = state_bytes(w.state)
            truth = (int(act['angle'][seat]), int(act['buttons'][seat]))
            counts['ticks'] += 1
            pred = {}
            for d, a in agents.items():
                status, pred[d] = a.tick(wire)
                assert status == 0 and a.decisions == e // 4 + 1
                counts[f'd{d}_ticks_exact'] += int(pred[d] == truth)
            if e % 4 == 0:
                held = truth, pred
                counts['decisions'] += 1
                match = [d for d in agents if pred[d] == truth]
                label = ('both' if len(match) == 2 else f'd{match[0]}_only' if match else 'neither')
                counts[label] += 1
                if first_split is None and pred[0] != pred[9]:
                    first_split = {'tick': e, 'match': label}
                for d in agents:
                    counts[f'd{d}_angle'] += int(pred[d][0] == truth[0])
                    counts[f'd{d}_buttons'] += int(pred[d][1] == truth[1])
                    counts[f'd{d}_exact'] += int(pred[d] == truth)
                    if pred[d] != truth:
                        first_miss.setdefault(d, e)
            else:
                assert held == (truth, pred), (game['round'], e)
            # Advance only with the recorded inputs, never the candidate predictions.
            w.step(list(zip(act['angle'], act['buttons'])))
        exact = (w.ended and counts['ticks'] == game['ticks'] and not w.state.header.flags & (2 | 8)
                 and all(bool(p.flags & 2) == q['won_round'] for p, q in zip(w.state.players, game['players'])))
        counts['exact_end'] += int(exact)
        counts['rounds'] += 1
    stats['totals'].update(counts)
    stats['rounds'].append(dict(round=game['round'], first_miss_tick=first_miss,
                                first_split=first_split, expected_ticks=game['ticks'], **counts))


def main():
    games = list(map(json.loads, JOURNAL.read_text().splitlines()))
    assert len(games) == len({g['replay_sha256'] for g in games}) == 14
    assert {g['agent_sha256'] for g in games} == {digest(MODEL)}
    paths = [JOURNAL, MODEL, SIDECAR, AGENT, RESEARCH, *SIMS.values(), Path(__file__)]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    report = {'sha256': hashes, 'replays': {k: sorted({g[k] for g in games}) for k in
        ('source_hash', 'catalog_hash', 'game_sha256', 'library_sha256', 'assembly_sha256')}}
    with TemporaryDirectory() as tmp:
        zero = Path(tmp) / MODEL.name
        shutil.copyfile(MODEL, zero)
        meta = json.loads(SIDECAR.read_text())
        cfg = meta['config']
        assert cfg['observation_delay_ticks'] == cfg['learner_delay_ticks'] == 9
        cfg.update(learner_delay_ticks=0, observation_delay_ticks=0)
        Path(str(zero) + '.json').write_text(json.dumps(meta))
        for tag, sim in SIMS.items():
            stats = report[tag] = dict(totals=Counter(), rounds=[])
            for game in games:
                audit(game, {0: zero, 9: MODEL}, sim, stats)
            print(tag, stats['totals'], flush=True, file=sys.stderr)
    assert hashes == {str(p.relative_to(ROOT)): digest(p) for p in paths}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

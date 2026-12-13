"""Endpoint-only reconstruction of the proposed October Mac subset. No policy or BC conversion."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

from check import need, sha, parse, replay_set

ROOT = Path(__file__).resolve().parents[3]
RL = ROOT / 'native/artifacts/rl'
OLD = RL / 'human_reps/mac_human'
PREFIX = 'cca6dc1bae67ed62389bbb156fc18b904ffb967c383610946398a8d25d18ae2b'
LIB = RL / 'libbopl_research.so'
GAMES = {'converter_path': ROOT/'native/target-q32/release/libbopl_sim.so',
         'audit_path': RL/'libbopl_sim.so'}


def guard():
    here = Path(__file__).resolve().parent
    need(not any((p/'PAUSE').exists() for p in (ROOT, RL, OLD, OLD.parent, here, here.parent)), 'pause')
    need(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1
         and os.nice(0) == 19 and sys.dont_write_bytecode, 'use one idle CPU, nice 19, -B, CUDA hidden')


def playback(meta, inputs, game, limit):
    from replay_data import ReplayWorld
    with ReplayWorld(meta, '/dev/null', game=game, limit=limit, check_identity=False) as w:
        for i, act in enumerate(inputs):
            if w.ended:
                break
            need(w.state.header.episode_ticks == i, 'playback clock')
            w.step(list(zip(act['angle'], act['buttons'])))
        state = w.state
        return (int(state.header.episode_ticks), [bool(state.players[i].flags & 2) for i in range(2)],
                w.ended and not (state.header.flags & (2 | 8)))


def classify(meta, inputs, game, winners):
    ticks = meta['ticks']
    # Historical pass: default max_episode_ticks == recorded length. No natural-end requirement.
    end, flags, _ = playback(meta, inputs, game, ticks)
    compatible = end >= ticks-4 and flags == winners
    # Separate negative control: don't allow a forced cutoff to masquerade as a game end.
    end, flags, natural = playback(meta, inputs, game, ticks+1)
    strict = natural and end == ticks and flags == winners
    return compatible, strict


def main():
    guard()
    need(not any(k.startswith('BOPL') for k in os.environ), 'unexpected BOPL setting')
    os.environ.update(BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='0', BOPL_RL_ABILITY_SPAWNS='0',
                      BOPL_RL_NO_RECORD='1', BOPL_RESEARCH_LIBRARY=str(LIB))
    sys.path[:0] = [str(ROOT/'eval'), str(ROOT)]
    blob = b''.join((OLD/'games.jsonl').read_bytes().splitlines(keepends=True)[:559])
    need(sha(blob) == PREFIX, 'prefix changed')
    exclusions = (OLD/'excluded.json').read_bytes()
    rules = parse(exclusions)
    paths = dict(GAMES, research=LIB, decoder=ROOT/'eval/replay_data.py',
                 environment=ROOT/'eval/environment.py', converter=ROOT/'eval/human_dataset.py')
    hashes = {k: sha(v.read_bytes()) for k, v in paths.items()}
    need(hashes['research'] == '99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00' and
         hashes['converter_path'] == '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da' and
         hashes['audit_path'] == '26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a' and
         sha(exclusions) == 'e39b76f5366023c56871d4c2672820ed48553cb544327f76e78444313248ad15', 'pin drift')
    from replay_data import decode
    passes = {rule: {key: set() for key in GAMES} for rule in ('compatible','strict')}
    counts = {key: Counter() for key in GAMES}
    seen, duels, sessions, ticks = set(), set(), set(), 0
    bad_kits = Counter()
    for line in blob.splitlines():
        guard()
        row = parse(line)
        players = row['players']
        meta, inputs = decode(OLD/Path(row['replay']).name)
        need(meta['sha256'] == row['replay_sha256'] and meta['sha256'] not in seen, 'wrong replay')
        need((meta['level'],meta['ticks'],meta['stocks'],meta['mode'],meta['catalog'],meta['source']) ==
             (row['map'],row['level_ticks'],row['stocks'],row['game_mode'],row['catalog_hash'],row['source_hash']),
             'wrong replay header')
        need(len(players) == len(meta['players']) and all(p[k] == q[k] for p,q in zip(players,meta['players'])
             for k in ('id','team','keyboard')), 'wrong replay seats')
        if any(p['abilities'] != q['abilities'] for p,q in zip(players,meta['players'])):
            bad_kits[str(len(players))] += 1
        seen.add(meta['sha256'])
        if len(players) != 2:
            continue
        need(not row['failed'] and [p['agent'] for p in players] == [False, True]
             and not any(p['keyboard'] for p in players) and not bad_kits['2']
             and all(type(p['won_round']) is bool for p in players), 'unexpected duel roles or kits')
        need(row['warmup_ticks'] == 240 and meta['ticks'] == row['ticks']+240 > 240 and
             not inputs['angle'][:240].any() and not inputs['buttons'][:240].any()
             and not inputs['delay'].any(), 'warmup or packet delay')
        duels.add(meta['sha256'])
        sessions.add(row['session'])
        ticks += meta['ticks']
        excluded = any(e['session'] == row['session'] and ('rounds' not in e or row['round'] in e['rounds'])
                       for e in rules)
        for key, game in GAMES.items():
            ok, strict = classify(meta, inputs, game, [p['won_round'] for p in players])
            if strict:
                passes['strict'][key].add(meta['sha256'])
            if ok:
                passes['compatible'][key].add(meta['sha256'])
            c = counts[key]
            c['compatible'] += ok
            c['strict'] += strict
            c['compatible_not_strict'] += ok and not strict
            c['strict_not_compatible'] += strict and not ok
            c['later_audit_excluded'] += excluded
            c['excluded_compatible'] += excluded and ok
            c['excluded_strict'] += excluded and strict
    need(len(seen) == 559 and len(duels) == 393 and all(sha(v.read_bytes()) == hashes[k] for k,v in paths.items()), 'coverage or drift')
    paired = {}
    for rule, group in passes.items():
        a, b = group['converter_path'], group['audit_path']
        paired[rule] = dict(both=len(a & b), converter_only=len(a-b), audit_only=len(b-a),
                            neither=len(duels-a-b), accepted_set_sha256={k:replay_set(v) for k,v in group.items()})
    print(json.dumps(dict(paired=paired, journal_kit_mismatch_rows=bad_kits, form_body=0,
                          prefix_sha256=PREFIX, excluded_sha256=sha(exclusions), sha256=hashes,
                          sessions=len(sessions), duels=len(duels), ticks=ticks, counts=counts), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()

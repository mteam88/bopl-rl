"""Offline Mac human-v-bot replay audit; run from the repository root. No GPU."""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LIBS = ROOT / 'native/artifacts/rl'
sys.path[:0] = [str(ROOT / 'eval'), str(ROOT)]
os.environ.update(CUDA_VISIBLE_DEVICES='', BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1',
                  BOPL_RL_GAME=str(LIBS / 'libbopl_sim.so'), OPENBLAS_NUM_THREADS='1',
                  BOPL_RESEARCH_LIBRARY=str(LIBS / 'libbopl_research.so'))
import numpy as np
from replay_data import ReplayWorld, decode


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_game(g, path):
    # games.jsonl seed is the policy sampler's; the world seed is in BOPLREP2.
    m, inputs = decode(path)
    assert m['sha256'] == g['replay_sha256']
    assert m['catalog'] == g['catalog_hash'] and m['source'] == g['source_hash']
    assert (m['level'], m['mode'], m['stocks'], m['ticks']) == (
        g['map'], g['game_mode'], g['stocks'], g['level_ticks'])
    assert len(m['players']) == len(g['players']) == 2
    assert g['warmup_ticks'] + g['ticks'] == m['ticks'] and g['warmup_ticks'] == 240
    for p, q in zip(g['players'], m['players']):
        assert all(p[key] == q[key] for key in ('id', 'team', 'abilities', 'keyboard'))
    b = g['agent_index']
    assert g['players'][b]['agent'] and not g['players'][1-b]['agent']
    assert g['players'][b]['team'] != g['players'][1-b]['team']
    # Telemetry ABI stores activation counts by SLOT, not the named abilities in
    # eval/environment.py. Each tuple: player, slot, level input index (zero-based).
    events = []
    with ReplayWorld(m, '/dev/null', check_identity=False, limit=m['ticks'] + 1) as w:
        prev = (0,)*6
        for tick, act in enumerate(inputs):
            w.step(list(zip(act['angle'], act['buttons'])))
            state = w.state
            tel = state.telemetry
            cur = (tel[0].dash_activations, tel[0].bow_activations, tel[0].platform_activations,
                   tel[1].dash_activations, tel[1].bow_activations, tel[1].platform_activations)
            if cur != prev:
                for ix, (n, old) in enumerate(zip(cur, prev)):
                    assert n >= old
                    events.extend([(ix//3, ix%3, tick)] * (n-old))
                prev = cur
            if w.ended:
                break
        exact = w.ended and tick+1 == m['ticks'] and not state.header.flags & (2|8) and all(
            bool(p.flags & 2) == q['won_round'] for p, q in zip(state.players, g['players']))
        ended = w.ended
    yield 'strict_end_match' if exact else 'end_mismatch', 1
    if not exact:
        yield f'end_mismatch_stocks_{m["stocks"]}', 1
        yield ('no_terminal_by_recorded_end' if not ended else 'early_terminal' if tick+1 < m['ticks'] else 'other_mismatch'), 1
        return
    # Conditioning on exact end is a diagnostic filter, never a live W/L filter.
    for seat, slot, tick in events:
        who = 'bot' if seat == b else 'human'
        btn = inputs['buttons'][:, seat]
        bit = 2 << slot
        yield who + '_activations', 1
        if not btn[tick] & bit:
            yield who + '_without_slot_down', 1
            continue
        yield who + '_with_slot_down', 1
        ab = int(btn[tick]) & 14
        if ab & (ab-1):
            yield who + '_multi', 1
        if tick and btn[tick-1] & bit:
            yield who + '_already_down', 1
        # Use only explicitly assigned Bow slots. No inference for Random picks.
        if m['players'][seat]['abilities'][slot] != 4:
            continue
        tail = np.flatnonzero((btn[tick:] & bit) == 0)
        if not len(tail):
            yield who + '_bow_censored', 1
            continue
        run = int(tail[0])
        yield who + '_bow_completed', 1
        for threshold in (4, 16, 32, 64):
            if run > threshold:
                yield who + '_bow_gt_' + str(threshold), 1
        if np.any((btn[tick:tick+run] ^ btn[tick]) & 1):
            yield who + '_bow_jump_changed', 1


def audit(folder, seen):
    stats, sessions, models, human_kits, bot_kits, maps = Counter(), Counter(), set(), Counter(), Counter(), set()
    rules = folder / 'excluded.json'
    exclusions = json.loads(rules.read_text()) if rules.exists() else []
    journal = folder / 'games.jsonl'
    for g in map(json.loads, journal.read_text().splitlines()):
        stats['journal'] += 1
        if len(g['players']) != 2:
            stats['not_1v1'] += 1
            continue
        if g['failed']:
            stats['failed'] += 1
            continue
        if any(e['session'] == g['session'] and ('rounds' not in e or g['round'] in e['rounds']) for e in exclusions):
            stats['excluded_1v1'] += 1
            continue
        if g['replay_sha256'] in seen:
            stats['duplicate'] += 1
            continue
        seen.add(g['replay_sha256'])
        stats['unique_1v1'] += 1
        bot = g['agent_index']
        players = g['players']
        stats[f'bot_seat_{bot+1}'] += 1
        stats[f'stocks_{g["stocks"]}'] += 1
        wins = [bool(p['won_round']) for p in players]
        # Unity can mark both winners on a tie. Neither and both are draws.
        stats['draw' if wins[0] == wins[1] else 'bot_win' if wins[bot] else 'human_win'] += 1
        stats['sd_proxy'] += int(g['ticks'] >= 6960)
        sessions[g['session']] += 1
        maps.add(g['map'])
        models.add(g['agent_sha256'])
        human_kits[tuple(players[1-bot]['abilities'])] += 1
        bot_kits[tuple(players[bot]['abilities'])] += 1
        for key, n in audit_game(g, folder / Path(g['replay']).name):
            stats[key] += n
    out = dict(counts=dict(stats), journal_sha256=digest(journal), sessions=len(sessions), maps=len(maps),
               agent_hash_values=len(models), human_kit_count=len(human_kits), bot_kit_count=len(bot_kits),
               top_human_kits=human_kits.most_common(3), top_bot_kits=bot_kits.most_common(3))
    logs = list(folder.glob('*Player.log'))
    if len(logs) == 1:
        log = logs[0].read_text()
        timing = re.findall(r'BOPL_AGENT_TIMING: round (\d+) level \d+: decision ticks (\d+) .*?max ([\d.]+) ms;.*?frames (\d+) .*?, (\d+) over 33 ms', log)
        if timing:
            starts = set(map(int, re.findall(r'BOPL_AGENT: round (\d+) level ', log)))
            rows = set(map(int, re.findall(r'BOPL_AGENT: round (\d+) first row', log)))
            finishes = set(map(int, re.findall(r'BOPL_AGENT: round (\d+) terminal row', log)))
            assert finishes == {int(t[0]) for t in timing} == {g['round'] for g in map(json.loads, journal.read_text().splitlines())}
            out['live_log'] = dict(starts=len(starts), first_rows=len(rows), completed=len(finishes),
                                   no_first_row=sorted(starts-rows), incomplete_after_first_row=sorted(rows-finishes),
                                   decisions=sum(int(t[1]) for t in timing), worst_decision_ms=max(float(t[2]) for t in timing),
                                   frame_samples=sum(int(t[3]) for t in timing), over_33ms=sum(int(t[4]) for t in timing))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recent-only', action='store_true')
    args = parser.parse_args()
    seen = set()
    result = {'lib_sha256': {f: digest(LIBS / f) for f in ('libbopl_sim.so', 'libbopl_research.so')},
              'recent': audit(LIBS / 'human/20261211-204153', seen)}
    if not args.recent_only:
        result['archive'] = audit(LIBS / 'human_reps/mac_human', seen)
    print(json.dumps(result, indent=2, sort_keys=True))

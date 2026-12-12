"""Offline schedule coverage + independent no-action clock probe; does not read H01 scores."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean, median
import json
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / x) for x in ('human_audit', 'horizon')]
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import audit
import panel

A, ROOT = panel.A, panel.ROOT
CONFIG = A / 'horizon01/legacy_12631/config.json'
FROZEN = HERE.parent / 'horizon/frozen.json'
MAPS = ROOT / 'native/data/rollout.json'
CFG = panel.read(CONFIG)
KIT = CFG['loadouts']
AUTHORED = {tuple(sorted(kit)) for kit in KIT['kits']}
assert KIT['pool'] == panel.gpu.POOL_ANY3 and not KIT.get('weights') and not KIT['no_dup']
assert KIT['mirror_share'] == 0 and KIT['kits_share'] == .3 and len(AUTHORED) == len(KIT['kits']) == 21
assert CFG['bank_kits']['bot_kit'] == [2,4,14] and set(CFG['training_maps']) == panel.TRAIN
HASHES = {}


def register(path):
    HASHES[str(path.relative_to(ROOT))] = panel.sha(path)
    return path


def journal(folder, seen):
    exclusions = folder / 'excluded.json'
    rules = panel.read(register(exclusions)) if exclusions.exists() else []
    for g in map(json.loads, register(folder / 'games.jsonl').read_text().splitlines()):
        if len(g['players']) != 2 or g['failed'] or g['replay_sha256'] in seen:
            continue
        if any(e['session'] == g['session'] and ('rounds' not in e or g['round'] in e['rounds']) for e in rules):
            continue
        seen.add(g['replay_sha256'])
        assert g['warmup_ticks'] == 240 and g['game_mode'] == 0
        yield g


def schedules():
    frozen = panel.read(register(FROZEN))
    for seed, opp, track, base in panel.cells():
        tasks = panel.schedule(panel.settings(track, base))
        assert sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest() == frozen['schedules'][f'{seed}_{opp}_{track}_{base}']
        for t in tasks:
            offset = 3 * (1-t['side'])
            yield track, (tuple(t['a_kit']), tuple(t['kits'][offset:offset+3]))


def unordered(matchup):
    return tuple(tuple(sorted(k)) for k in matchup)


def timing(rows):
    return dict(rounds=len(rows), median_ticks=median(g['ticks'] for g in rows),
                sd_proxy=sum(g['ticks'] >= 6960 for g in rows), at_or_beyond_cap=sum(g['ticks'] >= 10800 for g in rows))


def support(games, tasks):
    # H01 A substitutes for bot and B for human. Never combine kits across different human games.
    ordered = [tuple(tuple(g['players'][i]['abilities']) for i in (g['agent_index'], 1-g['agent_index'])) for g in games]
    matches = list(map(unordered, ordered))
    all_abilities = set(KIT['pool'])
    def coverage(track):
        legs = [m for t,m in tasks if t == track]
        keys = list(map(unordered, legs))
        bot, human = map(set, zip(*matches))
        exact, any_order, supplied = set(ordered), set(matches), set(keys)
        return dict(legs=len(legs), agent_kit=sum(a in bot for a,b in keys), opponent_kit=sum(b in human for a,b in keys),
                    joint=sum(k in any_order for k in keys), joint_exact_order=sum(k in exact for k in legs),
                    journal_rounds_with_joint_match=sum(k in supplied for k in matches))
    return dict(**timing(games), sessions=len(set(g['session'] for g in games)), map0=sum(g['map']==0 for g in games),
                excluded_map_rounds=sum(g['map'] not in panel.TRAIN for g in games), unique_matchups=len(set(matches)),
                authored_bot=sum(a in AUTHORED for a,b in matches), authored_human=sum(b in AUTHORED for a,b in matches),
                same_kit=sum(a==b for a,b in matches), same_order=sum(a==b for a,b in ordered),
                unsupported_abilities=sorted({v for m in matches for k in m for v in k}-all_abilities),
                h01={t:coverage(t) for t in panel.TRACKS})


def nominal(recent):
    # Idealized IID draws, BEFORE bank pinning. The actual setup PRNG is finite.
    share = KIT['kits_share']
    pairs = Counter(p for k in AUTHORED for p in set(combinations(k,2)))
    out = {}
    for g in recent:
        for p in g['players']:
            k = tuple(sorted(p['abilities']))
            n = len(set(k))
            ways = {1:1,2:3,3:6}[n]
            out[','.join(map(str,k))] = dict(authored_rows_per_pair={f'{a},{b}':pairs[a,b] for a,b in set(combinations(k,2))},
                probability=(1-share)*ways/len(KIT['pool'])**3 + share*(k in AUTHORED)/len(AUTHORED))
    return out


def old_screen(cohorts):
    rows = []
    for seed in (12201,12202):
        path = A / 'zero_ab' / f'base0-0_vs_parent-0_{seed}.jsonl'
        meta = panel.read(register(path.with_suffix('.json')))
        assert meta['kw']['delay_a'] == meta['kw']['delay_b'] == 0
        batch = list(map(json.loads,register(path).read_text().splitlines()))
        assert len(batch) == meta['result']['games'] == 2000
        assert all((g['a'],g['b']) == (meta['a'],meta['b']) for g in batch)
        rows += batch
    # Reweight existing SD rates by the journals' map counts, not their kits or policies.
    rates = {m:mean(g['ticks'] >= 6960 for g in rows if g['map']==m) for m in range(124)}
    standardized = {k:mean(rates[g['map']] for g in cohort) for k,cohort in cohorts.items()}
    def tally(pool):
        return dict(rounds=len(pool), outcomes=Counter(g['draw_kind'] or g['outcome'] for g in pool),
                    any_credited=sum(any(g['credited']) for g in pool),
                    any_env_death=sum(any(d['environment'] for d in g['deaths']) for g in pool))
    return dict(**timing(rows), sd_reweighted_by_map=standardized, near_cut=sum(6960 <= g['ticks'] < 6963 for g in rows),
                before=tally([g for g in rows if g['ticks'] < 6960]), late=tally([g for g in rows if g['ticks'] >= 6960]))


def clock():
    maps = panel.read(register(MAPS))['maps']
    assert len(maps)==124 and {m['session']['time_before_sudden_death'] for m in maps} == {120*2**32}
    # Strict > during UpdateSim, then advance the time. Check the published flag in Rust.
    first = 120 * 2**32 // 71_582_788 + 2 - 240
    players = [dict(color=i,team=i,keyboard=False,abilities=[2,4,14]) for i in range(2)]
    by_end, onset, caps = Counter(), Counter(), []
    for level in range(len(maps)):
        meta = dict(players=players,level=level,mode=0,seed=37,stocks=0)
        with audit.ReplayWorld(meta,'/dev/null',limit=10800,warmup_ticks=240,check_identity=False) as w:
            def advance(n):
                while not w.ended and w.state.header.episode_ticks < n:
                    w.step([(0,0)]*2, min(16,n-w.state.header.episode_ticks))
            advance(first-1)
            assert not w.state.header.sudden_death
            advance(first)
            if not w.ended:
                assert w.state.header.sudden_death
                onset[w.state.header.episode_ticks] += 1
            advance(10800)
            assert w.ended
            if w.state.header.flags & 2:
                caps.append(level)
                by_end['timeout'] += 1
            elif w.state.header.episode_ticks <= first:
                by_end['ended_before_or_at_onset'] += 1
            else:
                by_end['ended_after_onset'] += 1
    return dict(first_published_tick=first, observed=onset, endings=by_end, timeout_maps=caps)


if __name__ == '__main__':
    for path in (CONFIG,A/'libbopl_sim.so', A/'libbopl_research.so', panel.KITS):
        register(path)
    tasks = list(schedules())
    seen = set()
    recent = list(journal(A/'human/20261211-204153',seen))
    archive = list(journal(A/'human_reps/mac_human',seen))
    assert len(recent)==14 and len(archive)==371
    cohorts = dict(recent=recent, archive=archive, archive_stock0=[g for g in archive if g['stocks']==0])
    print(json.dumps(dict(**{k:support(v,tasks) for k,v in cohorts.items()},
               recent_nominal_per_seat=nominal(recent), prior_zero_screen=old_screen(cohorts),
               passive=clock(), sha256=HASHES), sort_keys=True, indent=2))

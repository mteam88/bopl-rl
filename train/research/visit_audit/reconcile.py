#!/usr/bin/env python3
"""Reconcile a frozen development-visit plan against archived play-vs-agent files.

  python3 -B reconcile.py PLAN.json ARCHIVE_DIR [ARCHIVE_DIR ...] [--notes NOTES.json] [--plan-sha256 HEX]

Reads only the paths given; writes nothing but a JSON report on stdout. Exit 0
when every planned leg is machine-consistent, every pair balanced and every
attempt accounted for; 1 otherwise; 2 for unusable inputs. Consistency of
records is not admission: see README.md. Outcomes are never read.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'Tools'))
from play_vs_agent_frames import _signed, verify_trace
from play_vs_agent_results import fixed_policy_verified, kit_verified, parse_kit, seat_verified

SCHEMA = 'visit_audit/1'
# Plan file key -> journal column. The plan keys are those of SESSION-launch.json.
FILES = dict(model='agent_sha256', sidecar='sidecar_sha256', game='game_sha256', assembly='assembly_sha256',
             library='library_sha256', shadow_library='shadow_library_sha256')
LEG = ('leg', 'pair', 'bot_seat', 'seed', 'map', 'bot_kit', 'human_kit', 'human_keyboard', 'rounds')
SHARED = ('map', 'bot_kit', 'human_kit', 'human_keyboard', 'rounds')  # all but seat and seed
CLOCK = dict(observation_delay_ticks=0, repeat=4)
LOG_FLAGS = ('BOPL_AGENT_SEARCH', 'BOPL_AGENT_SEAT: request', 'BOPL_AGENT_KIT:', 'BOPL_AGENT_FRAMES: disabled')
BROKEN = (TypeError, ValueError, KeyError, AttributeError, IndexError, OverflowError)
NOT_CHECKED = (
    'who played, consent, skill, independence, and which hand or device was physically used',
    'physical spawn side and control binding (seat checks cover IDs, roster order, team rank and shim index only)',
    'that the hashed files were the ones loaded; journal, manifest and plan authenticity (no signatures)',
    'that the plan was frozen before play: pin plan_sha256 somewhere this tool cannot write',
    'environment not in the launch manifest (BOPL_LEVEL_SET, BOPL_AGENT_SEARCH): map comes from the row, '
    'search-off from a null search column plus a Player.log without BOPL_AGENT_SEARCH',
    'display presentation and input-to-screen latency (frames are player-loop cadence only)',
    'replay contents, world RNG and spawn equality between legs (replay files are hashed, not simulated)',
    'order and timing of legs, breaks, first-seat randomisation',
    'outcomes and strength: not read, not reported',
)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def same(a, b):
    """Equality that does not let True pass for 1 or 4.0 for 4."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def kit_list(text):
    return [int(x) for x in text.split(',')]


def concrete_kit(kit):
    """The launcher's own --kit rule, in canonical spelling, and never a draw."""
    try:
        return isinstance(kit, str) and kit not in ('', 'random') and parse_kit(kit) == kit
    except ValueError:
        return False


def load_plan(data):
    plan = json.loads(data)
    need(isinstance(plan, dict) and set(plan) == {'schema', 'purpose', 'visit', 'stocks', 'files', 'legs'}, 'plan keys')
    need(plan['schema'] == SCHEMA, 'plan schema')
    need(plan['purpose'] == 'development', 'only a development pilot can be reconciled here')
    need(isinstance(plan['visit'], str) and plan['visit'], 'visit name')
    need(type(plan['stocks']) is int and plan['stocks'] >= 0, 'stocks')
    files, legs = plan['files'], plan['legs']
    need(isinstance(files, dict) and set(files) == set(FILES) and all(
        isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in files.values()),
        'files: SHA-256 of ' + ', '.join(sorted(FILES)))
    need(isinstance(legs, list) and legs, 'legs')
    pairs = defaultdict(list)
    for leg in legs:
        need(isinstance(leg, dict) and set(leg) == set(LEG), 'leg keys: ' + ', '.join(LEG))
        need(all(isinstance(leg[k], str) and leg[k] for k in ('leg', 'pair')), 'leg and pair names')
        need(type(leg['bot_seat']) is int and leg['bot_seat'] in (1, 2), 'bot_seat 1 or 2')
        need(type(leg['seed']) is int and 0 <= leg['seed'] < 2**32, 'seed uint32')
        need(type(leg['map']) is int and 0 <= leg['map'] <= 123, 'map: Unity level 0..123')
        need(type(leg['rounds']) is int and leg['rounds'] >= 1, 'rounds')
        need(type(leg['human_keyboard']) is bool, 'human_keyboard true or false')
        need(concrete_kit(leg['bot_kit']), 'bot_kit: three ability IDs "a,b,c"')
        need(leg['human_kit'] == 'free' or concrete_kit(leg['human_kit']), 'human_kit: three ability IDs "a,b,c" or "free"')
        pairs[leg['pair']].append(leg)
    need(len({leg['leg'] for leg in legs}) == len(legs), 'duplicate leg name')
    need(len({leg['seed'] for leg in legs}) == len(legs), 'each leg needs its own seed: it is the machine join key')
    for name, pair in pairs.items():
        need(len(pair) == 2 and {leg['bot_seat'] for leg in pair} == {1, 2}, f'pair {name}: one leg per bot seat')
        need(all(pair[0][k] == pair[1][k] for k in SHARED), f'pair {name}: legs differ in ' + '/'.join(SHARED))
    return plan


def load_notes(path, plan):
    """Operator statements. Echoed as manual evidence; never used to pass a machine check."""
    notes = json.loads(Path(path).read_bytes())
    need(isinstance(notes, dict) and set(notes) == {'visit', 'entries'} and notes['visit'] == plan['visit'], 'notes visit')
    legs = {leg['leg'] for leg in plan['legs']}
    need(isinstance(notes['entries'], list), 'notes entries')
    for e in notes['entries']:
        need(isinstance(e, dict) and set(e) == {'session', 'leg', 'note'}, 'note keys: session, leg, note')
        need(isinstance(e['session'], str) and e['session'] and isinstance(e['note'], str), 'note session and text')
        need(e['leg'] is None or e['leg'] in legs, 'note leg must be planned, or null for an extra')
    return notes['entries']


def blank(d):
    return dict(dir=d, rows=[], launch=None, log=None, frames=None, raw=False, raw_frames=None, replays=defaultdict(set))


def scan(dirs):
    sessions, problems = {}, []

    def at(name, d):
        s = sessions.setdefault(name, blank(d))
        if s['dir'] != d:
            problems.append(f'session {name} has files in several archives')
        return s

    for d in map(Path, dirs):
        need(d.is_dir(), f'not a directory: {d}')
        journal = d / 'games.jsonl'
        if journal.is_file():
            for n, line in enumerate(journal.read_text(errors='replace').splitlines(), 1):
                try:
                    row = json.loads(line)
                    need(isinstance(row['session'], str) and row['session'], 'session')
                    if type(row.get('round')) is not int or row['round'] < 0:
                        problems.append(f'{journal.name} line {n}: invalid round')
                        row['round'] = None
                except BROKEN:
                    problems.append(f'{journal.name} line {n}: unreadable row, not attributable')
                    continue
                at(row['session'], d)['rows'].append(row)
        for f in sorted(d.iterdir()):
            n = f.name
            if n.endswith('-launch.json'):
                at(n[:-12], d)['launch'] = f.read_bytes()
            elif n.endswith('-Player.log'):
                at(n[:-11], d)['log'] = f.read_text(errors='replace')
            elif n.endswith('-frames.jsonl'):
                at(n[:-13], d)['frames'] = f.read_bytes()
            elif n.startswith('.session-') and n.endswith('.jsonl.frames.jsonl'):
                at(n[9:-19], d)['raw_frames'] = f.read_bytes()
            elif n.startswith('.session-') and n.endswith('.jsonl') and not n.endswith('.roster.jsonl'):
                at(n[9:-6], d)['raw'] = True  # the archiver deletes this once merged
            elif match := re.fullmatch(r'(.+?)-r(\d+)-.*\.rep', n):
                at(match[1], d)['replays'][int(match[2])].add(n)
    return sessions, problems


def read_log(text):
    opened = re.findall(r'BOPL_AGENT: round (\d+) level (\d+) seed (\d+)', text)
    starts = {int(r): (int(level), int(seed)) for r, level, seed in opened}
    first = list(map(int, re.findall(r'BOPL_AGENT: round (\d+) first row', text)))
    terminal = list(map(int, re.findall(r'BOPL_AGENT: round (\d+) terminal row', text)))
    return dict(starts=starts, first=set(first), terminal=set(terminal),
                duplicate=any(len(x) != len(set(x)) for x in ([int(t[0]) for t in opened], first, terminal)),
                seeds={int(s) for s in re.findall(r'base seed (\d+)', text)}
                | {(seed - r) % 2**32 for r, (_, seed) in starts.items()},
                flags=[f for f in LOG_FLAGS if f in text])


def read_frames(data, session, problems):
    need(data.endswith(b'\n'), 'empty or incomplete frame stream')
    rounds = defaultdict(list)
    previous = closed = None
    for line in data.splitlines():
        e = json.loads(line)
        need(e['session'] == session and type(e['round']) is int, 'wrong session or round')
        # Preserve attribution even on global order failures: grouping by round
        # alone can turn two overlapping streams into individually valid traces.
        if previous is not None and e['round'] < previous:
            problems.append(f'session {session}: interleaved frame stream')
        if e.get('kind') == 'frames':
            ledger = e['ledger']
            if closed is not None and _signed(ledger['FirstFrame'] - closed) < 0:
                problems.append(f'session {session}: overlapping round frames')
            closed = ledger['ClosingFrame']
        previous = e['round']
        rounds[previous].append(e)
    return rounds


def check_row(row, leg, plan, s, launch, events):
    """Names of the checks this terminal row fails. Any exception fails its own check."""
    seat, kit, r = leg['bot_seat'], leg['bot_kit'], row.get('round')

    def frames():
        status = row['active_frames']
        need(status['verified'] is True and status['error'] is None and status['sha256'] == digest(s['frames']), 'archived')
        result = dict(round=r, seed=row['seed'], level=row['map'], agent_index=row['agent_index'],
                      episode_ticks=row['ticks'], decisions=row['decisions'])
        return same(verify_trace(result, events[r]), status['ledger'])  # recomputed from the raw trace

    def replay():
        f = s['dir'] / Path(row['replay']).name
        return s['replays'].get(r) == {f.name} and digest(f.read_bytes()) == row['replay_sha256']

    def human_kit():
        (got,) = row['human_abilities']
        need(same(got, row['players'][2-seat]['abilities']), 'roster kit mismatch')
        if leg['human_kit'] == 'free':
            return len(got) == 3 and all(type(x) is int and 2 <= x <= 38 for x in got)
        return same(got, kit_list(leg['human_kit']))

    checks = {
        'launch manifest hash': lambda: row['launch_manifest_sha256'] == digest(s['launch']),
        'policy, sidecar or build hash': lambda: all(row[col] == plan['files'][k] for k, col in FILES.items())
        and row['b'] == 'policy:' + plan['files']['model'],
        'seed': lambda: same(row['base_seed'], leg['seed']) and same(row['seed'], (leg['seed'] + r) % 2**32),
        'map': lambda: same(row['map'], leg['map']),
        'bot seat': lambda: row['seat_expected'] == str(seat) and row['seat_verified'] is True
        and seat_verified(row, str(seat)) is True and same(row['duel_seat'], seat) and same(row['side'], 2 - seat),
        'bot kit': lambda: row['kit_expected'] == kit and row['kit_verified'] is True
        and kit_verified(dict(row, kit=row['agent_kit']), kit) is True and same(row['agent_kit'], kit_list(kit)),
        'human kit': human_kit,
        'human device': lambda: same(row['human_keyboard'], [leg['human_keyboard']])
        and same(row['players'][2-seat]['keyboard'], leg['human_keyboard']),
        'fixed policy identity': lambda: row['fixed_policy_verified'] is True
        and fixed_policy_verified(dict(row, agent_id=row['b']), launch) is True,
        'D0 and repeat 4': lambda: len(row['agents']) == 1 and same(row['agents'][0]['policy_clock'], CLOCK)
        and same(row['warmup_ticks'], 240),
        'search off': lambda: row['search'] is None,
        'bridge failure or not a plain duel': lambda: row['failed'] is False and same(row['bots'], 1)
        and row['allied'] is False and len(row['players']) == 2 and row['agents'][0]['failed'] is False,
        'rules (pickups, hitstop clock, stocks)': lambda: row['ability_spawns'] is False
        and row['hitstop_clock'] == 'frozen' and same(row['stocks'], plan['stocks']),
        'Unity game not ended': lambda: row['game_ended'] is True,
        'shadow': lambda: row['shadow'] == 'ended' and type(row['ticks']) is int
        and same(row['shadow_compared'], row['ticks'] + 1),
        'frames': frames,
        'replay file': replay,
    }
    bad = []
    for name, check in checks.items():
        try:
            ok = check() is True
        except (*BROKEN, OSError):
            ok = False
        if not ok:
            bad.append(f'round {r}: {name}')
    return bad


def check_leg(leg, plan, s, log, events, frame_errors):
    """Problems of the one session that holds this leg's terminal rows."""
    bad, rows, launch = list(dict.fromkeys(frame_errors)), s['rows'], None
    try:
        launch = json.loads(s['launch'])
        need({k: v['sha256'] for k, v in launch['files'].items()} == plan['files'],
             'launch files differ from the plan (policy, sidecar, player, assembly, shim, shadow; no catalog or roster)')
        need(launch['seat'] == str(leg['bot_seat']), 'launch seat')
        need(launch['kit'] == leg['bot_kit'], 'launch kit')
        need(launch['frames'] is True, 'launch without frames')
    except BROKEN as error:
        bad.append(str(error) if isinstance(error, ValueError) and launch is not None else 'launch manifest missing or unreadable')
    if s['raw']:
        bad.append('raw results left unmerged beside the archive')
    if log is None:
        bad.append('no archived Player.log: search and unfinished starts unknowable')
    else:
        bad += ['Player.log has ' + flag for flag in log['flags']]
        recorded = sorted(row['round'] for row in rows if type(row.get('round')) is int)
        if (log['duplicate'] or len(recorded) != len(rows) or sorted(log['starts']) != recorded
                or recorded != list(range(len(rows))) or log['terminal'] != log['first'] or log['first'] != set(recorded)):
            bad.append('Player.log round starts differ from terminal rows')
        if any(log['starts'].get(row.get('round')) != (row.get('map'), row.get('seed')) for row in rows):
            bad.append('Player.log level or seed differs from journal')
        if s['frames'] is not None and set(events) != set(recorded):
            bad.append('frame stream rounds differ from journal')
    if len(rows) != leg['rounds'] or len({json.dumps(row.get('round')) for row in rows}) != len(rows):
        bad.append(f"{len(rows)} terminal rows for {leg['rounds']} planned rounds")
    if (any(type(row.get('duel_match')) is not int or row['duel_match'] < 1 for row in rows)
            or len({row['duel_match'] for row in rows}) != 1):
        bad.append('rows span several matches')
    for row in rows:
        bad += check_row(row, leg, plan, s, launch, events)
    return bad


def reconcile(plan_path, dirs, notes_path=None, plan_sha256=None):
    data = Path(plan_path).read_bytes()
    plan_sha = digest(data)
    plan = load_plan(data)
    need(plan_sha256 in (None, plan_sha), f'plan is not the pinned one ({plan_sha})')
    notes = load_notes(notes_path, plan) if notes_path else []
    sessions, problems = scan(dirs)
    said = defaultdict(set)
    for e in notes:
        said[e['session']].add(e['leg'])
        sessions.setdefault(e['session'], blank(None))
    by_seed = {leg['seed']: leg['leg'] for leg in plan['legs']}
    attempts, holders, parsed = [], defaultdict(list), {}
    for name in sorted(sessions):
        s = sessions[name]
        log = read_log(s['log']) if s['log'] is not None else None
        raw = s['raw_frames']
        if s['raw']:
            problems.append(f'session {name}: unmerged raw results')
        if raw is not None and raw != s['frames']:
            problems.append(f'session {name}: missing or conflicting frame archive')
        stream = s['frames'] if s['frames'] is not None else raw
        try:
            frame_errors = []
            events = read_frames(stream, name, frame_errors) if stream is not None else {}
            problems.extend(frame_errors)
        except BROKEN:
            problems.append(f'session {name}: unreadable frame archive')
            events = {}
        parsed[name] = log, events, frame_errors
        seeds = {json.dumps(row.get('base_seed')) for row in s['rows']} | {str(x) for x in (log['seeds'] if log else ())}
        for r, es in events.items():
            seeds |= {str((e['seed'] - r) % 2**32) for e in es if type(e.get('seed')) is int}
        seed = int(next(iter(seeds))) if len(seeds) == 1 and next(iter(seeds)).isdecimal() else None
        leg = by_seed.get(seed)  # an unplanned or unknown seed is nobody's leg
        how = 'machine' if leg else None
        if len(seeds) > 1:
            problems.append(f'session {name}: several base seeds, not attributable')
        claim = said.get(name)
        if claim and len(claim) > 1:
            problems.append(f'session {name}: notes name several legs')
        elif claim and (leg or (seed is not None and claim != {None})):
            if claim != {leg}:
                problems.append(f'session {name}: note disagrees with the machine seed')
        elif claim and len(seeds) <= 1:
            (leg,), how = claim, 'manual'  # a declared extra has leg None
        if leg and how == 'machine' and s['rows']:
            holders[leg].append(name)
        recorded = {row['round'] for row in s['rows']}
        finished = {r for r, es in events.items() if any(e.get('kind') == 'frames' for e in es)}
        finished |= set(s['replays'])
        if log:
            finished |= log['terminal']
            if (log['first'] | log['terminal']) - set(log['starts']):
                problems.append(f'session {name}: round marker without start')
        if finished - recorded:
            problems.append(f'session {name}: terminal evidence without journal row')
        if leg and how == 'manual' and recorded:
            problems.append(f'session {name}: planned terminal rows lack a machine seed')
        rounds = recorded | set(events) | finished
        if log:
            rounds |= set(log['starts']) | log['first'] | log['terminal']
            if log['duplicate']:
                problems.append(f'session {name}: duplicated round markers')
        for r in sorted(rounds, key=lambda r: (0, r) if type(r) is int else (1, str(r))) or [None]:
            n = sum(row.get('round') == r for row in s['rows'])
            attempts.append(dict(
                session=name, round=r, leg=leg, attribution=how, base_seed=seed,
                state='terminal_row' if n else 'no_round_started' if r is None else 'no_terminal_row',
                evidence=dict(journal_rows=n, launch_manifest=s['launch'] is not None, player_log=log is not None,
                              log_start=bool(log and r in log['starts']), log_level=log['starts'][r][0] if log and r in log['starts'] else None,
                              log_first_row=bool(log and r in log['first']), log_terminal_row=bool(log and r in log['terminal']),
                              frames=[e.get('kind') for e in events.get(r, [])], frames_archived=s['frames'] is not None,
                              archived_replays=len(s['replays'].get(r, ())),
                              raw_results_unmerged=s['raw'], raw_frames=raw is not None)))
    legs = []
    for leg in plan['legs']:
        held = holders[leg['leg']]
        if len(held) == 1:
            bad = check_leg(leg, plan, sessions[held[0]], *parsed[held[0]])
        else:
            bad = ['terminal rows in several sessions: ' + ', '.join(held)] if held else ['no terminal rows attributed by seed']
        legs.append(dict(leg=leg['leg'], pair=leg['pair'], bot_seat=leg['bot_seat'], session=held[0] if len(held) == 1 else None,
                         machine_consistent=not bad, problems=bad,
                         attempts=sum(a['leg'] == leg['leg'] for a in attempts)))
    pairs = []
    for name in dict.fromkeys(leg['pair'] for leg in plan['legs']):
        both = [x for x in legs if x['pair'] == name]
        bad = [] if all(x['machine_consistent'] for x in both) else ['a leg is not machine-consistent']
        kits = {json.dumps(row['human_abilities']) for x in both if x['machine_consistent']
                for row in sessions[x['session']]['rows']}
        if not bad and len(kits) != 1:
            bad.append('human kit differs between or within legs')
        pairs.append(dict(pair=name, balanced=not bad, problems=bad))
    loose = [a for a in attempts if a['attribution'] is None]
    return dict(
        tool=SCHEMA, visit=plan['visit'], plan_sha256=plan_sha,
        scope='development reconciliation of records only: not admission, not confirmation, not strength',
        reconciled=not problems and not loose and all(p['balanced'] for p in pairs),
        summary=dict(legs=len(legs), legs_machine_consistent=sum(x['machine_consistent'] for x in legs),
                     pairs_balanced=sum(p['balanced'] for p in pairs), attempts=len(attempts),
                     extra_attempts=sum(a['leg'] is None for a in attempts), unaccounted_attempts=len(loose),
                     manually_accounted_attempts=sum(a['attribution'] == 'manual' for a in attempts)),
        legs=legs, pairs=pairs, attempts=attempts, problems=list(dict.fromkeys(problems)),
        manual=[dict(e, evidence='operator statement, not checked') for e in notes], not_checked=NOT_CHECKED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('plan', type=Path)
    parser.add_argument('archives', type=Path, nargs='+', help='directories written by play_vs_agent_results.py --out')
    parser.add_argument('--notes', type=Path)
    parser.add_argument('--plan-sha256', help='refuse any other plan')
    args = parser.parse_args(argv)
    try:
        report = reconcile(args.plan, args.archives, args.notes, args.plan_sha256)
    except (*BROKEN, OSError) as error:
        print(f'visit_audit: {error}', file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report['reconciled'] else 1


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Archive one play-vs-agent session (Tools/play-vs-agent.sh): copy every
round's auto-saved replay into the human results directory and append a game
row per round to games.jsonl.

Input: the JSON lines RlAgent.cs wrote to BOPL_AGENT_RESULTS (one per round).
Output rows are a superset of research/elo_ladder.py's play_games records
(a, b, map, seed, side, ticks, outcome) with a="human", b=<agent id>, so
tally()/Bradley-Terry can rate them like any other pairing:

  a            "human"
  b            "policy:<weights sha256>" or "bot:<kind>-<level>" (the shim's id)
  map          Unity level index the round was played on (0-123, the game's rotation)
  rl_map       the level's RL map index in the sim catalogue (native/data/map-set.json),
               null when the level is not ported; map_role = training | held-out |
               unported under the more-maps split, so the ladder can separate a fair
               human test (training maps) from a generalisation test (held-out maps)
  seed         round seed handed to the shim (bopl_agent_reset); replays the agent
  side         index of the human in the roster (0 or 1 for duels)
  seat_verified  requested duel seat matches player IDs, order, team rank and shim
                 index; false for unsupported/old builds, null if not requested.
                 Not verification of the physical spawn coordinates or pairing.
  duel_match     1-based eligible match number, stable across rounds of that match
  ticks        episode ticks (after the 240-tick warmup)
  outcome      "a" (the human's team won), "b" (a bot team won), "draw" (nobody, or a
               tie the game split over several teams). Rounds go to a team (the last
               team standing; a bot may be on the human's team): the record's
               winner_team / human_won decide, older records its winner id
  agent        the spec the round was played with (the record's, as the in-game
               picker can change it between matches; else --agent), agent_path,
               agent_sha256 (checkpoint)
  bot, bot_kind, bot_rating   the picker's catalog entry (Tools/bot_catalog.py:
               league member / bot / roster name, its kind, its league Elo then);
               null for a session started without the picker
  kit_choice   "random" (a kit drawn each round: from the bot's set, or from its
               pool for a net trained on random kits), the chosen kit "a,b,c", or
               "own" (the shim's loadout); agent_kit is the kit the agent played
  bots, agents  how many bots played the round and, per bot, the record's entry
               (agent, agent_id, bot, bot_kind, kit_choice, kit, bot_rating,
               player, team, won, ally_of_human). With two or more bots the
               top-level agent fields are the first bot's and outcome is "b"
               when a bot team won; such rows are not a 1v1 pairing, so ratings
               (Tools/rating_roster.py) leave them out
  winner_team  the team that won the round (null: draw); allied: some bot was on
               a human's team (rating_roster.py leaves these out too)
  roster       when the spec was a .roster: the roster path; agent/agent_path/
               agent_sha256/b then describe the member the shim drew for the
               round (joined on the round seed from --roster-log, the shim's
               {"seed","member","spec","id"} lines)
  human_abilities, agent_abilities   ability catalog indices
  replay       archived .rep path, replay_sha256, replay_source (game's copy)
  game_sha256, library_sha256, source_hash, catalog_hash, time, session
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import map_set
from play_vs_agent_frames import archive_frames, frame_path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seat_verified(record, request):
    if not request:
        return None
    roster = record.get('players', [])
    seat = record.get('duel_seat')
    if (request != record.get('seat_request') or seat not in (1, 2) or request not in ('random', str(seat))
            or not record.get('duel_match') or len(roster) != 2 or record.get('bots') != 1):
        return False
    return (record.get('agent_index') == seat - 1 and record.get('agent_player') == seat
            and [p.get('id') for p in roster] == [1, 2]
            and [p.get('agent') for p in roster] == [seat == 1, seat == 2]
            and all(isinstance(p.get('team'), int) for p in roster) and roster[0]['team'] < roster[1]['team'])


def parse_kit(text):
    if not text or text == 'random':
        return text
    values = [int(x) for x in text.split(',') if x.strip().isascii() and x.strip().isdecimal()]
    if len(text.split(',')) != 3 or len(values) != 3 or min(values) < 2 or max(values) > 38:
        raise ValueError('expected three concrete ability IDs (2..38) or random')
    return ','.join(map(str, values))


def kit_verified(record, request):
    if not request:
        return None
    bots = record.get('agents') or []
    players = [p for p in record.get('players', []) if p.get('agent')]
    kit = record.get('kit')
    return (len(bots) == len(players) == 1 and record.get('bots') == 1
            and type(record.get('agent_player')) is int
            and bots[0].get('player') == players[0].get('id') == record.get('agent_player')
            and bots[0].get('kit_choice') == record.get('kit_choice') == request
            and isinstance(kit, list) and len(kit) == 3 and all(type(x) is int and 2 <= x <= 38 for x in kit)
            and bots[0].get('kit') == kit == players[0].get('abilities')
            and (request == 'random' or ','.join(map(str, kit)) == request))


def fixed_policy_verified(record, manifest):
    """Bind the bridge's own log to an explicit fixed-seat, no-picker checkpoint."""
    if not manifest or not manifest['seat'] or 'catalog' in manifest['files'] or 'model' not in manifest['files']:
        return None
    bots = record.get('agents') or []
    expected = 'policy:' + manifest['files']['model']['sha256']
    return (len(bots) == 1 and bots[0].get('agent_id') == record.get('agent_id') == expected
            and bots[0].get('agent') == record.get('agent') == manifest['agent']
            and bots[0].get('player') == record.get('agent_player')
            and bots[0].get('index') == record.get('agent_index')
            and bots[0].get('policy_clock') == {'observation_delay_ticks': 0, 'repeat': 4})


def assembly_path(game):
    if game.parent.name == 'MacOS':
        return game.parent.parent / 'Resources/Data/Managed/Assembly-CSharp.dll'
    return game.parent / 'BoplBattle_Data/Managed/Assembly-CSharp.dll'


def launch_inputs(args):
    # File provenance, not a claim about dynamic loading or the in-game picker.
    files = dict(game=args.game, assembly=assembly_path(args.game), library=args.library,
                 shadow_library=args.shadow_library, catalog=args.catalog)
    if args.agent and args.agent.endswith('.bin'):
        files.update(model=Path(args.agent), sidecar=Path(args.agent + '.json'))
    elif args.agent and args.agent.endswith('.roster'):
        files['roster'] = Path(args.agent)
    return {k: {'path': str(f), 'sha256': sha256(f)} for k, f in files.items() if f is not None}


def log_stamp(path):
    if not path or not path.is_file():
        return None
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size]


def freeze_launch(args, manifest, session):
    if (args.results.exists() or (args.roster_log and args.roster_log.exists())
            or frame_path(args.results).exists() or (args.out / f'{session}-frames.jsonl').exists()):
        raise FileExistsError('session files already exist')
    files = launch_inputs(args)
    if 'model' in files and args.catalog is None and (args.seat or args.kit):
        meta = json.loads(Path(files['sidecar']['path']).read_text())
        if args.kit:
            cfg = meta.get('config', {}).get('loadouts', {})
            if cfg.get('mode') == 'pool':
                pool = {x for x in cfg['pool'] if 2 <= x <= 38}
                if not pool or (args.kit != 'random' and not set(map(int, args.kit.split(','))) <= pool):
                    raise ValueError('unsupported checkpoint kit')
    if args.seat and 'model' in files and args.catalog is None:
        if meta.get('weights_sha256') != files['model']['sha256']:
            raise ValueError('fixed duel checkpoint SHA-256 mismatch')
        for k in ('learner_delay_ticks', 'observation_delay_ticks'):
            v = meta.get('config', {}).get(k)
            if type(v) is not int or v != 0:
                raise ValueError(f'fixed duel requires explicit {k}=0')
    with manifest.open('x') as f:
        json.dump(dict(files=files, previous_log=log_stamp(args.player_log),
                       agent=args.agent, seat=args.seat, kit=args.kit, frames=args.frames), f, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results', type=Path, help='BOPL_AGENT_RESULTS file of the session')
    parser.add_argument('--agent', help='the session spec, for records without their own (older builds)')
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--kit', type=parse_kit, help='expected no-picker bot kit')
    parser.add_argument('--frames', action='store_true', help='expect local-duel player-loop cadence stream')
    parser.add_argument('--shadow-library', type=Path)
    parser.add_argument('--catalog', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze-launch', action='store_true', help='record installed files before opening the game')
    mode.add_argument('--verify-launch', action='store_true', help='require the same files before archiving')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seat', choices=('1', '2', 'random'), help='expected BOPL_AGENT_SEAT for the session')
    parser.add_argument('--player-log', type=Path)
    parser.add_argument('--roster-log', type=Path, help="the shim's BOPL_AGENT_ROSTER_LOG (roster specs)")
    args = parser.parse_args()
    session = args.results.stem.replace('.session-', '')
    out = args.out
    manifest = out / f'{session}-launch.json'
    before = launch_sha = None
    if args.freeze_launch:
        out.mkdir(parents=True, exist_ok=True)
        freeze_launch(args, manifest, session)
        return 0
    if args.verify_launch:
        before = json.loads(manifest.read_text())
        launch_sha = sha256(manifest)
        if before['previous_log'] == log_stamp(args.player_log):
            args.player_log = None  # no new log; never relabel the previous session
    # Keep starts and aborts even if no terminal row ever reached the archive.
    if args.player_log and args.player_log.exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.player_log, out / f'{session}-Player.log')
    if args.verify_launch and (before['files'] != launch_inputs(args) or before['agent'] != args.agent
                               or before['seat'] != args.seat or before.get('kit') != args.kit
                               or before.get('frames', False) != args.frames):
        raise ValueError('launch inputs changed; leaving raw session unmerged')
    rounds = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()] if args.results.exists() else []
    for row in rounds:
        row.pop('active_frames', None)  # only the independent side stream can supply this
    if args.frames or frame_path(args.results).exists():
        out.mkdir(parents=True, exist_ok=True)
        archive_frames(args.results, out, session, rounds)
    if not args.results.exists():
        print('no rounds were played (no results file)', file=sys.stderr)
        return 0
    catalogue = map_set.load()
    rl_of = map_set.rl_indices(catalogue)
    if not rounds:
        print('no rounds were played', file=sys.stderr)
        args.results.unlink()
        return 0
    out.mkdir(parents=True, exist_ok=True)
    def spec_of(record):
        return record.get('agent') or args.agent or ''

    rosters = sorted({spec_of(r) for r in rounds if spec_of(r).endswith('.roster')})
    draws = {}
    for roster in rosters:
        log = args.roster_log or Path(roster + '.log')
        if not log.exists():
            print(f'roster session without its draw log {log}; its rounds cannot be attributed', file=sys.stderr)
            continue
        for line in log.read_text().splitlines():
            if line.strip():
                draw = json.loads(line)
                draws[int(draw['seed'])] = draw
    shas = {}

    def member(record):
        """(spec, id) deciding this round: the roster's draw, else the agent itself."""
        spec = spec_of(record)
        if not spec.endswith('.roster'):
            return spec, record.get('agent_id')
        draw = draws.get(int(record.get('seed', -1)))
        return (draw['spec'], draw['id']) if draw else (None, None)

    def checkpoint(spec):
        path = Path(spec) if spec and spec.endswith('.bin') else None
        if path and path not in shas:
            shas[path] = sha256(path) if path.exists() else None
        return path, shas.get(path)

    game_sha = sha256(args.game) if args.game.exists() else None
    assembly = assembly_path(args.game)
    shadow_sha = sha256(args.shadow_library) if args.shadow_library else None
    assembly_sha = sha256(assembly) if assembly.exists() else None
    library_sha = sha256(args.library) if args.library.exists() else None
    written = 0
    with open(out / 'games.jsonl', 'a') as games:
        for record in rounds:
            roster = record.get('players', [])
            humans = [p for p in roster if not p.get('agent')]
            agents = [p for p in roster if p.get('agent')]
            if not agents:
                continue
            agent = agents[0]
            human_index = next((i for i, p in enumerate(roster) if not p.get('agent')), 0)
            replay_source = record.get('replay')
            replay_copy = replay_sha = None
            if replay_source and Path(replay_source).exists():
                replay_copy = out / f"{session}-r{record.get('round', 0)}-{Path(replay_source).stem}.rep"
                shutil.copy2(replay_source, replay_copy)
                replay_sha = sha256(replay_copy)
            winner = record.get('winner')
            if record.get('draw') or winner is None:
                outcome = 'draw'
            elif 'human_won' in record:
                outcome = 'a' if record['human_won'] else 'b'
            elif any(winner == p.get('id') for p in agents):
                outcome = 'b'
            else:
                outcome = 'a'
            spec, agent_id = member(record)
            if spec is None:
                print(f"round {record.get('round')}: seed {record.get('seed')} has no roster draw; skipped", file=sys.stderr)
                continue
            agent_path, agent_sha = checkpoint(spec)
            sidecar = Path(str(agent_path) + '.json') if agent_path else None
            if sidecar and sidecar not in shas:
                shas[sidecar] = sha256(sidecar) if sidecar.exists() else None
            requested = args.seat or record.get('seat_request')
            verified = seat_verified(record, requested)
            policy_ok = fixed_policy_verified(record, before)
            if policy_ok is False:
                print(f"round {record.get('round')}: fixed checkpoint or clock unverified", file=sys.stderr)
            kit_ok = kit_verified(record, args.kit)
            if kit_ok is False:
                print(f"round {record.get('round')}: bot kit {args.kit} unverified; check build and roster", file=sys.stderr)
            if verified is False:
                print(f"round {record.get('round')}: bot seat {requested} unverified; check build and roster", file=sys.stderr)
            level = record.get('level')
            row = {
                'a': 'human', 'b': agent_id, 'map': level, 'seed': record.get('seed'),
                'rl_map': rl_of.get(level), 'map_role': map_set.role_of_level(level, catalogue) if level is not None else None,
                'side': human_index, 'ticks': record.get('episode_ticks'), 'outcome': outcome,
                'agent': spec, 'agent_path': str(agent_path) if agent_path else None, 'agent_sha256': agent_sha,
                'sidecar_sha256': shas.get(sidecar), 'seat_expected': requested, 'seat_verified': verified,
                **{k: record.get(k) for k in ('seat_request', 'duel_seat', 'duel_match', 'base_seed', 'ability_spawns',
                                              'active_frames', 'observed_sudden_death', 'game_ended', 'hitstop_clock', 'timing', 'shadow', 'shadow_compared', 'shadow_report', 'search')},
                'roster': spec_of(record) if spec_of(record).endswith('.roster') else None,
                'bot': record.get('bot'), 'bot_kind': record.get('bot_kind'), 'bot_rating': record.get('bot_rating'),
                'kit_expected': args.kit, 'kit_verified': kit_ok, 'fixed_policy_verified': policy_ok,
                'kit_choice': record.get('kit_choice'), 'agent_kit': record.get('kit'),
                'agent_index': record.get('agent_index'), 'agent_player': record.get('agent_player'),
                'bots': record.get('bots', len(agents)), 'agents': record.get('agents'),
                'winner_team': record.get('winner_team'), 'allied': record.get('allied', False),
                'human_abilities': [p.get('abilities') for p in humans], 'agent_abilities': agent.get('abilities'),
                'human_keyboard': [p.get('keyboard') for p in humans], 'players': roster,
                'warmup_ticks': record.get('warmup_ticks'), 'level_ticks': record.get('level_ticks'),
                'decisions': record.get('decisions'), 'stocks': record.get('stocks'), 'game_mode': record.get('game_mode'),
                'replay': str(replay_copy) if replay_copy else None, 'replay_sha256': replay_sha, 'replay_source': replay_source,
                'game': str(args.game), 'game_sha256': game_sha, 'assembly_sha256': assembly_sha,
                'library': str(args.library), 'library_sha256': library_sha,
                'shadow_library': str(args.shadow_library) if args.shadow_library else None,
                'shadow_library_sha256': shadow_sha, 'launch_manifest_sha256': launch_sha,
                'source_hash': record.get('source_hash'), 'catalog_hash': record.get('catalog_hash'),
                'failed': record.get('failed', False), 'round': record.get('round'), 'session': session,
                'time': record.get('time'),
            }
            games.write(json.dumps(row) + '\n')
            written += 1
            others = record.get('agents') or []
            def side(bot):
                team = bot.get('team')
                return f" team {team}{' (ally)' if bot.get('ally_of_human') else ''}" if team is not None else ''
            versus = ', '.join(f"{a.get('bot')}{side(a)} kit {a.get('kit')} ({a.get('kit_choice')})" for a in others) if len(others) > 1 else (
                f"{record.get('bot') or (Path(spec).name if spec.endswith('.bin') else spec)}{side(others[0]) if others else ''} "
                f"kit {agent.get('abilities')} ({record.get('kit_choice') or 'own'})")
            teams = f", team {record['winner_team']} won" if record.get('winner_team') is not None else ''
            print(f"round {record.get('round')}: map {row['map']} seed {row['seed']} outcome {outcome}{teams} "
                  f"({row['ticks']} ticks) vs {versus} replay {replay_copy}")
    if rosters and args.roster_log and args.roster_log.exists():
        shutil.copy2(args.roster_log, out / f'{session}-roster.log')
        args.roster_log.unlink()
    args.results.unlink()
    print(f"{written} game row(s) appended to {out / 'games.jsonl'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

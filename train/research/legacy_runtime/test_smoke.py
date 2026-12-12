"""Synthetic checks of the legacy smoke's verifiers and negative controls. Starts no player and loads no plugin."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import smoke

SIDE = Path(str(smoke.LEGACY) + '.json')
SHA = smoke.WEIGHTS_SHA


def packets(decisions, seat=1, tail=0):
    """Shim trace, latch log and replay wire for a list of fresh (aim, buttons, hold) decisions."""
    rows, latch, wire = [], [], []
    for aim, buttons, hold in decisions:
        length = smoke.HOLD_LENGTHS[hold]
        for k in range(length):
            state = (aim, buttons, hold, 1, length - 1) if k == 0 else (aim, buttons, 0, 0, length - 1 - k)
            for _ in range(smoke.REPEAT):
                e = len(rows)
                rows.append((e, seat - 1, e // smoke.REPEAT + 1, e // smoke.REPEAT * smoke.REPEAT, aim, buttons))
                latch.append((e, *state))
                wire.append((aim, buttons))
    cut = len(rows) - tail
    return rows[:cut], latch[:cut], wire[:cut]


def record(seat=1, n=400):
    """A round as bridge/RlAgent.cs writes it, for bot seat `seat`."""
    b = seat - 1
    players = [dict(id=i + 1, team=(1, 5)[i], agent=i == b, keyboard=i != b, won_round=i == b,
                    abilities=[16, 28, 14] if i == b else [4, 14, 2]) for i in range(2)]
    agent = dict(agent='/x/policy.bin', agent_id='policy:' + SHA, kit_choice=smoke.KIT, kit=[16, 28, 14], player=seat,
                 index=b, team=players[b]['team'], failed=False, decisions=n // 4,
                 policy_clock=dict(observation_delay_ticks=0, repeat=4))
    return dict(agent='/x/policy.bin', agent_id='policy:' + SHA, kit_choice=smoke.KIT, kit=[16, 28, 14], agent_player=seat,
                agent_index=b, bots=1, agents=[agent], seat_request=str(seat), duel_seat=seat, duel_match=1, base_seed=1234,
                seed=1234, game_ended=True, failed=False, ability_spawns=False, search=None, hitstop_clock='frozen',
                shadow='ended', shadow_compared=n + 1, players=players, episode_ticks=n, level_ticks=n + 240,
                warmup_ticks=240, max_episode_ticks=10800, decisions=n // 4, timing=dict(bridge_decision_ticks=n // 4))


class Provenance(unittest.TestCase):
    def test_private_sidecar_changes_exactly_two_clocks(self):
        original = SIDE.read_bytes()
        derived = smoke.derive_sidecar(original)
        self.assertEqual(sum(a != b for a, b in zip(original, derived)), 2)
        before, after = json.loads(original), json.loads(derived)
        self.assertEqual([before['config'].pop(k) for k in smoke.CLOCKS], [9, 9])
        self.assertEqual([after['config'].pop(k) for k in smoke.CLOCKS], [0, 0])
        self.assertEqual(before, after)
        # The training record of the nine-tick run is not relabelled.
        self.assertEqual((after['config']['native']['env']['observation_delay'], after['weights_sha256']), (9, SHA))
        self.assertEqual(smoke.shim_view(original)['delay'], 9)
        self.assertEqual(smoke.shim_view(derived), dict(delay=0, repeat=4, warmup=240, limit=10800, kit=[2, 4, 14], action_flags=[]))
        self.assertEqual(hashlib.sha256(SIDE.read_bytes()).hexdigest(), smoke.SIDECAR_SHA)

    def test_refuses_other_sidecars(self):
        good = b'{"config": {"observation_delay_ticks": 9,\n "learner_delay_ticks": 9,\n "x": 1}}'
        for bad in (good.replace(b'"learner_delay_ticks": 9', b'"learner_delay_ticks": 0'),          # already relabelled
                    good.replace(b'"x": 1', b'"x": {"learner_delay_ticks": 9,\n "y": 1}'),           # a second, nested clock
                    good.replace(b'"observation_delay_ticks": 9', b'"observation_delay_ticks": 9.0'),
                    good.replace(b'"config": {', b'"other": {')):
            with patch.object(smoke, 'SIDECAR_SHA', hashlib.sha256(bad).hexdigest()), self.assertRaises((ValueError, KeyError)):
                smoke.derive_sidecar(bad)
        with patch.object(smoke, 'SIDECAR_SHA', hashlib.sha256(good).hexdigest()):
            self.assertEqual(smoke.derive_sidecar(good), good.replace(b': 9,', b': 0,'))
        with self.assertRaisesRegex(ValueError, 'pinned'):
            smoke.derive_sidecar(good)

    def test_shim_reads_first_occurrence_at_any_depth(self):
        view = smoke.shim_view(b'{"episode_ticks": 100, "n": {"max_episode_ticks": 7, "observation_delay_ticks": 9, '
                               b'"renewable_hold": 1, "ability2": 28}, "learner_delay_ticks":\n 0, "action_repeat": "4"}')
        self.assertEqual(view, dict(delay=0, repeat=4, warmup=240, limit=7, kit=[2, 28, 14], action_flags=['renewable_hold']))
        self.assertEqual(smoke.shim_view(b'{"learner_delay_ticks": 3}')['delay'], 9)  # only an explicit zero lowers it

    def test_production_fixed_launch_accepts_derived_and_refuses_original(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            game = tmp / 'Linux/BoplBattle.x86_64'
            for p in (game, game.parent / 'BoplBattle_Data/Managed/Assembly-CSharp.dll', tmp / 'shim.so', tmp / 'q32.so'):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(p.name.encode())
            provenance = smoke.stage_model(tmp)
            fixed = smoke.fixed_launch_static(tmp, game, tmp / 'shim.so', tmp / 'q32.so')
            self.assertEqual(sorted(fixed['accepted']), ['1', '2'])
            for frozen in fixed['accepted'].values():
                self.assertEqual((frozen['model'], frozen['sidecar']), (SHA, provenance['derived_sidecar_sha256']))
            self.assertEqual(fixed['original_sidecar_refused'], 'fixed duel requires explicit learner_delay_ticks=0')
            self.assertEqual(provenance['changed'], {'config.learner_delay_ticks': [9, 0], 'config.observation_delay_ticks': [9, 0]})
            self.assertNotEqual(provenance['derived_sidecar_sha256'], smoke.SIDECAR_SHA)
            self.assertEqual(sorted(p.name for p in tmp.glob('fixed-launch-*')), [])
            # A wrong private sidecar may not hide behind the same weights.
            (tmp / 'model/policy.bin.json').write_bytes(SIDE.read_bytes())
            with self.assertRaisesRegex(ValueError, 'learner_delay_ticks=0'):
                smoke.fixed_launch_static(tmp, game, tmp / 'shim.so', tmp / 'q32.so')


class Packets(unittest.TestCase):
    PLAY = [(105, 1, 0), (7, 6, 2), (0, 0, 0), (200, 15, 1), (64, 8, 4), (3, 12, 0)]

    def test_counts_multi_slot_latched_packets(self):
        rows, latch, wire = packets(self.PLAY, seat=2, tail=2)
        out = smoke.check_packets(rows, latch, wire, 1)
        self.assertEqual(out['packets'], len(rows))
        self.assertEqual(out['decisions'], 25)
        self.assertEqual(out['first_encoder_ticks'], [0, 4, 8, 12, 16])
        self.assertEqual(out['slots_per_packet'], {'0': 8, '1': 64, '2': 18, '3': 8})
        self.assertEqual(out['multi_slot_packets'], 26)
        self.assertEqual(out['button_masks']['6'], 16)
        self.assertEqual(out['first_multi_slot'][0], [4, 6])
        self.assertEqual(out['fresh_hold_choices'], {'0': 3, '1': 1, '2': 1, '4': 1})

    def broken(self, edit, why, seat=1):
        rows, latch, wire = map(list, packets(self.PLAY, seat=seat))
        edit(rows, latch, wire)
        with self.assertRaisesRegex(ValueError, why):
            smoke.check_packets(rows, latch, wire, seat - 1)

    def test_rejects_wire_latch_and_clock_faults(self):
        names = dict(rows=('e', 'player', 'decisions', 'encoded', 'angle', 'buttons'),
                     latch=('e', 'aim', 'head', 'hold', 'fresh', 'after'))
        def edit(target, e, **fields):
            def apply(rows, latch, wire):
                table = dict(rows=rows, latch=latch)[target]
                table[e] = tuple(dict(zip(names[target], table[e]), **fields).values())
            return apply
        self.broken(lambda r, l, w: w.__setitem__(9, (7, 2)), 'tick 9: shim sent')                 # another packet on the wire
        self.broken(edit('rows', 9, angle=8), 'tick 9: shim sent')                                 # packet changed mid-decision
        self.broken(lambda r, l, w: (r.pop(), l.pop()), 'trace')                                    # truncated logs
        self.broken(edit('rows', 12, encoded=3), 'tick 12: trace')                                 # nine-tick clock: max(0, 12-9)
        self.broken(edit('rows', 0, player=1), 'tick 0: trace')                                    # other seat's index
        self.broken(edit('latch', 9, fresh=1), 'tick 9: packet changed')
        self.broken(edit('latch', 8, hold=1), 'tick 8: broken latch')                              # hold head unmasked under a latch
        def release_early(rows, latch, wire):                                                       # latch dropped a decision early
            for e in range(16, 20):
                rows[e] = rows[e][:4] + (7, 0); wire[e] = (7, 0); latch[e] = (e, 7, 0, 0, 1, 0)
        self.broken(release_early, 'tick 16: broken latch')
        def wrong_length(rows, latch, wire):
            for e in range(4, 8):
                latch[e] = latch[e][:5] + (2,)
        self.broken(wrong_length, 'tick 4: broken fresh decision')
        self.broken(lambda r, l, w: (r.clear(), l.clear(), w.clear()), 'trace')


class Records(unittest.TestCase):
    def test_accepts_both_seats(self):
        for seat in (1, 2):
            self.assertEqual(smoke.check_record(record(seat), seat), 400)

    def test_rejects_identity_seat_kit_clock_and_shadow(self):
        def clock(g): g['agents'][0]['policy_clock']['observation_delay_ticks'] = 9
        def swapped(g): g['players'].reverse()
        def kit(g): g['players'][0]['abilities'] = [2, 4, 14]
        def order(g): g['kit'] = g['agents'][0]['kit'] = g['players'][0]['abilities'] = [28, 16, 14]
        cases = [(clock, 'policy clock'), (swapped, 'seat unverified'), (kit, 'kit unverified'), (order, 'kit unverified'),
                 (lambda g: g.update(agent_id='policy:' + '0' * 64), 'another policy'),
                 (lambda g: g.update(shadow='desync'), 'shadow'), (lambda g: g.update(shadow_compared=400), 'shadow'),
                 (lambda g: g.update(seat_request='random'), 'seat unverified'), (lambda g: g.update(failed=True), 'cleanly'),
                 (lambda g: g.update(game_ended=False), 'cleanly'), (lambda g: g.update(hitstop_clock='stock'), 'clock or seed'),
                 (lambda g: g.update(decisions=99), 'decision count'), (lambda g: g.update(warmup_ticks=0), 'episode length'),
                 (lambda g: g['agents'][0].update(policy_clock=None), 'policy clock')]
        for change, why in cases:
            g = record(1)
            change(g)
            with self.assertRaisesRegex(ValueError, why):
                smoke.check_record(g, 1)
        with self.assertRaisesRegex(ValueError, 'seat unverified'):
            smoke.check_record(record(1), 2)

    def test_production_verdict(self):
        hashes = dict(game='g', assembly='a', library='l', shadow_library='q', model=SHA, sidecar='s')
        manifest = dict(files={k: dict(path=k, sha256=v) for k, v in hashes.items()}, agent='/x/policy.bin', seat='1',
                        kit=smoke.KIT, frames=False)
        row = dict(seat_verified=True, kit_verified=True, fixed_policy_verified=True, failed=False, b='policy:' + SHA,
                   agent_sha256=SHA, sidecar_sha256='s', seat_expected='1', kit_expected=smoke.KIT, game_sha256='g',
                   assembly_sha256='a', library_sha256='l', shadow_library_sha256='q', launch_manifest_sha256='m')
        check = lambda row=row, g=None, manifest=manifest, hashes=hashes: smoke.check_production(
            row, g or record(1), manifest, 'm', hashes, 1, Path('/x/policy.bin'))
        check()
        nine = record(1)
        nine['agents'][0]['policy_clock']['observation_delay_ticks'] = 9
        for kwargs, why in [(dict(g=nine), 'raw record'), (dict(row=dict(row, fixed_policy_verified=False)), 'archiver'),
                            (dict(row=dict(row, kit_verified=None)), 'archiver'), (dict(hashes=dict(hashes, library='x')), 'drifted'),
                            (dict(row=dict(row, launch_manifest_sha256='n')), 'binaries'),
                            (dict(manifest=dict(manifest, files=dict(manifest['files'], catalog={}))), 'manifest'),
                            (dict(row=dict(row, sidecar_sha256=smoke.SIDECAR_SHA)), 'identity')]:
            with self.assertRaisesRegex(ValueError, why):
                check(**copy.deepcopy(kwargs))

    def test_log(self):
        def log(seat, n=400):
            human = 3 - seat
            return '\n'.join([
                'could not log onto steam, either it is not started', 'System.DllNotFoundException: steam_api64 assembly',
                f'BOPL_AGENT_SEAT: match 1 request {seat} bot P{seat} base seed 1234',
                f'BOPL_AGENT: policy:{SHA} (kit 16,28,14) joins as player {seat} (team {(1, 5)[seat - 1]}, abilities 16,28,14), base seed 1234',
                'SPAWNLOG P1 team 1 spawn#0 at (-14.37871,8.850175)', 'SPAWNLOG P2 team 5 spawn#1 at (12.72236,8.658801)',
                f'PROBE tick=215 P{human} bound=True raw=148,True edge=False', f'PROBE tick=241 P{human} bound=True raw=148,True edge=True',
                f'PROBE tick=280 P{human} bound=True raw=149,False edge=False',
                f'BOPL_AGENT_SHADOW: round 0 level 0 ended: shadow in sync for the whole round: {n + 1} ticks compared, {n} stepped', ''])
        for seat in (1, 2):
            self.assertEqual(smoke.check_log(log(seat), seat, 400)[seat - 1][2], str(seat - 1))
        good = log(1)
        for bad, why in [(log(2), 'keyboard samples'), (good.replace('spawn#0 at (-14', 'spawn#0 at (14'), 'spawn order'),
                         (good.replace('abilities 16,28,14', 'abilities 2,4,14'), 'seat or kit'),
                         (good.replace('401 ticks compared', '400 ticks compared'), 'shadow'),
                         (good + 'BOPL_AGENT_SHADOW: round 0: DESYNC at tick 9\n', 'shadow'),
                         (good.replace('DllNotFoundException: steam_api64', 'steam ok'), 'Steam'),
                         (good + 'NullReferenceException: x\n', 'exception after'),
                         (good.replace('bound=True raw=148,True edge=True', 'bound=False raw=148,True edge=True'), 'keyboard samples')]:
            with self.assertRaisesRegex(ValueError, why):
                smoke.check_log(bad, 1, 400)


class Host(unittest.TestCase):
    OK = dict(affinity=[5], nice=19, cuda='', paused=[], disk_free=29 * 2**30, ram_available=6 * 2**30, cpu_busy=0.05)

    def test_blockers(self):
        self.assertEqual(smoke.blockers(self.OK), [])
        for change in (dict(affinity=[4, 5]), dict(affinity=[8]), dict(nice=18), dict(cuda=None), dict(cuda='0'),
                       dict(paused=['/x']), dict(disk_free=28 * 2**30), dict(ram_available=5 * 2**30), dict(cpu_busy=0.6)):
            self.assertEqual(len(smoke.blockers(dict(self.OK, **change))), 1, change)

    def test_guard_refuses_to_launch(self):
        with patch.object(smoke, 'host_state', return_value=dict(self.OK, cpu_busy=0.97, paused=['/repo'])):
            with self.assertRaisesRegex(ValueError, 'launch blocked: paused: /repo; CPU 5 not idle: 97% busy'):
                smoke.guard(0)


if __name__ == '__main__':
    unittest.main()

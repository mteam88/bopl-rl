"""Full CPU schedule, fake outcomes. Never start the trainer or run inference."""
from collections import defaultdict
from pathlib import Path
import tempfile
import unittest

import panel as p
from response.run import canonical


def fake(a, b, kw, success):
    deaths = dict(environment=0, opponent=0, other=0, self=0)
    return [dict(task, a=str(a.resolve()), b=str(b.resolve()), seed_base=kw['seed_base'],
                 outcome='a' if success else 'b', ticks=1234, draw_kind=None,
                 deaths=[dict(deaths, environment=int(not success)), dict(deaths, opponent=int(success))])
            for task in p.schedule(kw)[0]]


def encode(rows):
    return b''.join(map(canonical, rows))


class Panel(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(p.fingerprint()['schedule_sha256'], '661be360b5c1399d5b2540346398d745942b25d36239835806705b4c5b749ee3')
        used, worlds = defaultdict(set), set()
        blocked = {tuple(sorted(r[3:])) for s in p.rsp.SEEDS for r in p.rsp.lineups(p.FAMILY, s)}
        for panel, seed, opp, block, kw in p.scenarios():
            rows, tasks = p.schedule(kw)
            self.assertEqual(len(rows), kw['n_slots'])
            self.assertFalse(kw['use_bf16'] or kw['swap_kits'])
            self.assertEqual(sorted(r['map'] for r in rows[::2]), list(range(124)))
            for i, (task, row) in enumerate(zip(tasks, rows, strict=True)):
                pair, seat = divmod(i, 2)
                x, y = kw['a_kits'][pair], kw['b_kits'][pair]
                self.assertEqual(list(task.kits), y+x if seat else x+y)
                self.assertTrue(set(task.kits) <= set(p.rsp.IDS))
                self.assertEqual((task.map, task.seed, task.side_a, task.max_ticks),
                                 (rows[2*pair]['map'], kw['seed_base']+pair, seat, 10800))
                self.assertEqual((list(task.delay), list(task.actflags), list(task.ablate)), ([0,0],[0,0],[112,112]))
                if seat:
                    continue
                self.assertNotIn(task.seed, worlds)
                worlds.add(task.seed)
                if panel != 'broad':
                    kit, defender = (x, y) if panel == 'gate' else (y, x)
                    self.assertEqual(kit, p.teacher.KITS[p.FAMILY][block%4])
                    key = tuple(sorted(defender))
                    self.assertNotIn(key, blocked)
                    self.assertNotIn(key, used[tuple(kit)])
                    used[tuple(kit)].add(key)
        self.assertEqual(len(worlds), 144*124)
        self.assertEqual([len(v) for v in used.values()], [20*124]*4)

    def test_raw_to_report(self):
        for mode, games in [('gate',11904), ('eval',126976)]:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                records = {}
                for name, label, a, b, kw in p.blocks(mode):
                    win = label['arm'] in ('w4', *p.score.RESPONDERS)
                    rows = fake(a, b, kw, win)
                    data = encode(rows)
                    (folder/f'{name}.jsonl').write_bytes(data)
                    records[name] = p.teacher.receipt(data, rows)
                path = folder/'receipt.json'
                path.write_bytes(canonical(dict(pin='test', models={}, blocks=records)))
                report = p.results(mode, folder, 'test', {})
                self.assertEqual(report['games'], games)
                self.assertTrue(report['advance'])
                for label, counts in report['deaths'].items():
                    self.assertEqual(counts['opponent'], 0)  # not the physical P1
                    self.assertEqual(counts['environment'], counts['games'] if label.endswith('base') or
                                     label.endswith(('ordinary','s3')) else 0)
                if mode == 'gate':
                    records[name]['delay_b'] = 9
                    path.write_bytes(canonical(dict(pin='test', models={}, blocks=records)))
                    with self.assertRaisesRegex(ValueError, 'receipt drift'):
                        p.results(mode, folder, 'test', {})

    def test_bad_data(self):
        _, _, a, b, kw = next(p.blocks('gate'))
        rows = fake(a, b, kw, False)
        for fields in (dict(a=str(b)), dict(side=True), dict(seed=1), dict(kits=[2]*6), dict(ticks=10800),
                       dict(outcome='draw', draw_kind='timeout'), dict(draw_kind='both-dead')):
            with self.assertRaises(ValueError):
                p.validated(encode([dict(rows[0], **fields), *rows[1:]]), a, b, kw)
        with self.assertRaises(ValueError):
            p.validated(encode(rows[:-1]), a, b, kw)


if __name__ == '__main__':
    unittest.main()

"""KC16 against generated assignments, fabricated endpoint files and synthetic batches."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import check_kc16 as v
import test_check_kc12 as legacy


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(v.c.canonical(obj)+b'\n')
    return v.c.sha(path)


def model(path, number, **config):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.array([number, 1], dtype='<f4').tobytes())
    digest = v.c.sha(path)
    meta = dict(weights_sha256=digest, config=config, learner_steps=0, step=0)
    if 'seed' in config:
        meta.update(learner_steps=688128000, step=1376256000)
    return [digest, write(Path(str(path)+'.json'), meta)]


class Fixtures(legacy.CheckFixtures):
    def setUp(self):
        # The same task-by-task, world, seat byte and row corruption checks
        # apply with the new independent reader, base and frozen schedule.
        scope = patch.multiple(legacy, v=v, SCHEDULE=v.SCHEDULE)
        scope.start()
        self.addCleanup(scope.stop)

    def test_bindings(self):
        before = vars(v.frozen).copy()
        stream = v.fixtures()
        self.assertEqual(next(stream)[-1][0]['seed'], 647000000)
        self.assertEqual(vars(v.frozen), before)
        with self.assertRaises(AssertionError):
            next(v.batches(Path('/invented'), dict(tasks=[]), dict(games={})))
        self.assertEqual(vars(v.frozen), before)
        self.assertEqual(next(stream)[-1][0]['seed'], 647000000)

    def test_closed_reference(self):
        root = v.c.ROOT/'kc15'
        old = v.c.load(root/'plan.json')
        self.assertEqual(sha256(v.c.canonical(old)).hexdigest(), v.PRIOR)
        self.assertEqual(v.c.sha(root/'receipt.json'), v.RECEIPT)
        self.assertEqual(v.c.sha(root/'score.json'), v.SCORE)
        for key, (relative, weights, sidecar) in v.FIXED.items():
            self.assertEqual(str(v.c.ROOT/relative), old['paths'][key])
            self.assertEqual([weights, sidecar], old['models'][key])
        prior = {task[4]['seed_base'] + i for task in old['tasks'] for i in range(124)}
        current = {row['seed'] for *_, rows in v.fixtures() for row in rows}
        self.assertFalse(current & prior)

    def test_roll_overlap(self):
        # Regenerate assignments only. Each random world has twelve starts.
        def draws(base):
            with patch.object(v, 'BASE', base):
                return [(x['map'], rival, tuple(x['kits'][3:]), tuple(sorted(x['kits'][3:])))
                        for name, family, _, rival, rows in v.fixtures()
                        if family == 'roll' and name.endswith('_0_founder')
                        for x in rows[::2] if x['kits'][3:] != v.c.KITS['roll'][1]]

        current, earlier = draws(v.BASE), draws(643000000)
        self.assertEqual((len(current), len(earlier)), (372, 372))
        self.assertEqual(len({w[3] for w in current}), 366)
        self.assertEqual(len({w[2] for w in current}), 371)
        self.assertEqual(sum(len(set(w[2])) < 3 for w in current), 36)
        for fields, count in [((3,), 19), ((2,), 7), ((0, 1, 3), 0)]:
            previous = {tuple(w[j] for j in fields) for w in earlier}
            self.assertEqual(sum(tuple(w[j] for j in fields) in previous for w in current), count)

    def test_random_denominators(self):
        random = {r: Counter() for r in v.RIVALS}
        for _, family, pilot, rival, rows in v.fixtures():
            if family == 'roll' and pilot == 'standard':
                for row in rows:
                    enemy = row['kits'][:3] if row['side'] else row['kits'][3:]
                    if enemy != v.c.KITS['roll'][1]:
                        random[rival][row['map']] += 1
        for mass in random.values():
            self.assertEqual(sum(mass.values()), 2232)
            self.assertEqual(Counter(mass.values()), {12:62, 24:62})
        self.assertEqual(random['dc']+random['k2'], Counter({m:36 for m in range(124)}))


class SyntheticEndpoints(unittest.TestCase):
    def test_receipt_and_controls(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            ks, ctl = base/'train', base/'controls'
            fixed, ids, paths = {}, {}, {}
            for number, key in enumerate(('founder','student','kc05','mixed','blend','prior','pair','dc','k2'), 1):
                path = base/'previous'/(key+'.bin')
                paths[key] = str(path)
                ids[key] = model(path, number, study='prior', algorithm='origin')
                if key in v.RIVALS:
                    fixed[key] = (str(path), *ids[key])
            previous = dict(paths=paths, models=ids, files={})
            files = {'fixture': 'abc'}
            tables = {arm: [[16,28,14,3,2,10]]*256 for arm in ('mixed', 'ordinary', 'standard')}
            spec = dict(protocol='KS09', proof=dict(kc15=v.RECEIPT), score=v.SCORE, sources=files, tables=tables)
            pin = sha256(v.c.canonical(spec)+b'\n').hexdigest()
            records = {}
            for arm, value in [('mixed',20), ('ordinary',30), ('standard',40)]:
                path = ks/arm/'train/checkpoints/policy-1376256000.bin'
                rate = 2e-5 if arm == 'standard' else 3e-5
                native = dict(seed=165047, learning_rate=rate, anneal_lr=0, adam_lr_scale=.5)
                w, m = model(path, value, seed=165047, adam_lr=rate/2, native=dict(train=native),
                             loadouts=dict(lineups=tables[arm]))
                rec = dict(pin=pin, seed=165047, updates=28000, learner_steps=688128000,
                           physical_steps=1376256000, padded_steps=2064384000,
                           initial=dict(sha256=ids['founder'][0]),
                           path=str(path), endpoint=dict(sha256=w, metadata_sha256=m))
                records[arm] = write(ks/arm/'receipt.json', rec)
            alloc = write(ks/'plan.json', dict(pin=pin, spec=spec))
            seal = write(ks/'complete.json', dict(allocation=alloc, records=records))
            for name, arm, value in [('blend','mixed',10.5), ('stdblend','standard',20.5)]:
                model(ctl/(name+'.bin'), value, study=seal, algorithm='KC16 founder and '+arm)
            with patch.multiple(v, KS=ks, CONTROL=ctl, TRAIN=pin, ALLOCATION=alloc, FILES=(), FIXED=fixed):
                expected, weights = v.actors(previous, seal, files)
                self.assertEqual(set(expected), set(v.ACTORS + v.RIVALS))
                self.assertEqual(weights['previous'], ids['mixed'])
                self.assertEqual(weights['prior'], ids['prior'])
                self.assertEqual(weights['pair'], ids['pair'])
                # Exercise semantic checks even when all supplied hashes match.
                read = v.c.load
                for name in ('ordinary', 'standard', 'mixed'):
                    meta = Path(expected[name]+'.json')
                    side = read(meta)
                    config = side['config']
                    native = config['native']['train']
                    with patch.object(v.c, 'load', lambda p: side if p == meta else read(p)):
                        for obj, change in [(config, dict(adam_lr=2e-5)), (config, dict(seed=156731)),
                                            (native, dict(learning_rate=3e-5 if name == 'standard' else 2e-5)),
                                            (native, dict(anneal_lr=1)), (native, dict(adam_lr_scale=1.)),
                                            (config['loadouts'], dict(lineups=[]))]:
                            with patch.dict(obj, change), self.assertRaises(AssertionError):
                                v.actors(previous, seal, files)
                    receipt = ks/name/'receipt.json'
                    rec = dict(read(receipt), padded_steps=1376256000)
                    with patch.object(v.c, 'load', lambda p: rec if p == receipt else read(p)), \
                            self.assertRaises(AssertionError):
                        v.actors(previous, seal, files)
                for bad, pins in [('0'*64, files), (seal, {}), (seal, dict(files, extra='extra'))]:
                    with self.assertRaises(AssertionError):
                        v.actors(previous, bad, pins)
                for path in [ks/'standard/receipt.json', Path(expected['ordinary']+'.json'),
                             ctl/'stdblend.bin.json', ctl/'blend.bin', Path(expected['prior']),
                             Path(expected['previous']), Path(paths['blend']+'.json')]:
                    data = path.read_bytes()
                    path.write_bytes(b'{}')
                    with self.assertRaises((AssertionError, KeyError)):
                        v.actors(previous, seal, files)
                    path.write_bytes(data)


if __name__ == '__main__':
    unittest.main()

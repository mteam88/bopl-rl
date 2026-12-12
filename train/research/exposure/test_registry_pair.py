"""CPU integration checks. Run with the repository RL venv, no GPU required."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import registry_pair as pair


class RegistryPairTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'pair'
        self.family = 'close-brawl'

    def test_round_trip_both_families(self):
        for family in ('close-brawl', 'magnet-pull'):
            with self.subTest(family=family):
                base = self.out / family
                receipt = pair.prepare(base, family)
                self.assertEqual(pair.prepare(base, family, verify=True), receipt)
                self.assertEqual(receipt, json.loads((base / 'receipt.json').read_text()))
                self.assertEqual(receipt['bank_groups'], ['all']*3 + ['pinned'])
                metrics = receipt['probe']
                self.assertEqual(metrics['teacher_per_update_after_alignment'], 2048)
                self.assertEqual(metrics['learner_per_update'], 24576)
                self.assertEqual(metrics['physical_per_update'], 32768)
                self.assertEqual((metrics['teacher_envs'], metrics['envs']), (16, 128))
                self.assertEqual(metrics['additional_swaps_at_1B'], 0)
                self.assertEqual(metrics['stale_swaps'], 1)
                self.assertEqual(metrics['forced_mirror_rows'], 0)
                self.assertEqual(metrics['bank_delay_install'], 0)
                self.assertEqual({f.name for f in base.iterdir()}, {'receipt.json', 'w4', 's3'})
                for arm in ('s3', 'w4'):
                    row, = pair.reg.load(base / arm / 'registry.json')['members']
                    self.assertEqual(row['name'], 'teacher')
                    self.assertEqual(row['loadouts']['kits'], receipt['kits'])
                    self.assertEqual(len(row['loadouts']['kits']), 4)
                    source = pair.ROOT / receipt['sources'][arm]['path']
                    private = Path(row['path'])
                    self.assertFalse(private.samefile(source))
                    self.assertEqual(pair.reg.trained_delay(source), 9)
                    self.assertEqual(pair.reg.trained_delay(private), 0)
                    self.assertEqual(pair.reg.policy_shape(source), pair.reg.policy_shape(private))
                    self.assertEqual(pair.reg.sha256_file(source), row['id'])
                    meta = json.loads(Path(str(private) + '.json').read_text())
                    self.assertEqual(meta['config']['native']['env']['learner_delay'], 9)
                    self.assertEqual(meta['exposure_bank']['source'], receipt['sources'][arm])

    def test_default_cli_leaves_no_files_or_runtime_changes(self):
        before = dict(os.environ)
        output = io.StringIO()
        with patch('tempfile.tempdir', str(self.out.parent)), redirect_stdout(output), \
                patch.object(sys, 'argv', ['registry_pair.py', '--family', self.family]):
            pair.main()
        self.assertEqual(json.loads(output.getvalue())['family'], self.family)
        self.assertEqual(list(self.out.parent.iterdir()), [])
        self.assertEqual(dict(os.environ), before)

    def test_no_overwrite_or_family_switch(self):
        pair.prepare(self.out, self.family)
        with self.assertRaises(FileExistsError):
            pair.prepare(self.out, self.family)
        with self.assertRaises(ValueError):
            pair.prepare(self.out, 'magnet-pull', verify=True)

    def test_missing_or_replaced_sidecar(self):
        pair.prepare(self.out, self.family)
        sidecar = self.out / 'w4/teacher.bin.json'
        sidecar.unlink()
        with self.assertRaisesRegex(ValueError, 'private files'):
            pair.prepare(self.out, self.family, verify=True)
        sidecar.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'sidecar changed'):
            pair.prepare(self.out, self.family, verify=True)

    def test_same_size_weight_corruption(self):
        pair.prepare(self.out, self.family)
        with (self.out / 'w4/teacher.bin').open('r+b') as f:
            byte = f.read(1)[0]
            f.seek(0)
            f.write(bytes([byte ^ 1]))
        with self.assertRaisesRegex(ValueError, 'weights changed'):
            pair.prepare(self.out, self.family, verify=True)

    def test_even_rehashed_extra_member_is_refused(self):
        pair.prepare(self.out, self.family)
        manifest = self.out / 'w4/registry.json'
        row, = pair.reg.load(manifest)['members']
        pair.reg.write([row, dict(row, name='extra')], {}, path=manifest)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            pair.prepare(self.out, self.family, verify=True)

    def test_probe_rejects_mirror_and_delay_regressions(self):
        for flag, msg in [(['--pinned-mirror'], 'kit/mirror'),
                          (['--learner-delay', '9'], 'runtime settings')]:
            target = self.out / flag[0]
            args = pair.bank_args(target, 'w4')
            with self.subTest(flag=flag), patch.object(pair, 'bank_args', return_value=args + flag):
                with self.assertRaisesRegex(ValueError, msg):
                    pair.prepare(target, self.family)
                self.assertFalse((target / 'receipt.json').exists())


if __name__ == '__main__':
    unittest.main()

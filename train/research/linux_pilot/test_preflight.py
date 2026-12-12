"""Offline evidence joins + negative controls. No personal hardware or private artifacts required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import preflight

HERE = Path(__file__).resolve().parent


class Evidence(unittest.TestCase):
    def test_calibration_does_not_validate_installed_binaries(self):
        local = json.loads((HERE / 'installed.json').read_text())
        hashes = local['sha256']
        for source in ('seat_runtime/roll-beam-platform.json', 'frame_ledger/report.json'):
            probe = json.loads((HERE.parent / source).read_text())
            self.assertIs(probe['synthetic'], True)
            self.assertEqual((hashes['model'], hashes['sidecar']), (probe['weights_sha256'], probe['sidecar_sha256']))
            self.assertNotEqual(hashes['library'], probe['instrumented_shim_sha256'])
            self.assertNotEqual(hashes['assembly'], probe['instrumented_assembly_sha256'])
            self.assertEqual((probe['map'], probe['repeat'], probe['warmup_ticks']), (0, 4, 240))
            legs = [leg for leg in probe['legs'] if leg['delay_ticks'] == 0]
            self.assertCountEqual([(leg['bot_seat'], leg['synthetic_device']) for leg in legs],
                                  [(s, d) for s in (1, 2) for d in ('keyboard', 'pad')])
            for leg in legs:
                self.assertEqual(leg['spawn'], leg['bot_seat'] - 1)
                self.assertEqual(leg['first_encoder_ticks'], [0, 4, 8, 12, 16])
                if source.startswith('seat_runtime'):
                    self.assertEqual(leg['kit_request'], preflight.KIT)
                else:
                    self.assertGreater(leg['frames']['Frames'], 0)

    @patch.object(preflight, 'pads', return_value=[])
    @patch.object(preflight.subprocess, 'check_output', return_value='')
    def test_stale_installed_copies_and_clock(self, _nm, _pads):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            game = root / 'BoplBattle.x86_64'
            game.touch(mode=0o755)
            assembly = preflight.assembly_path(game)
            assembly.parent.mkdir(parents=True)
            assembly.write_bytes('BOPL_LEVEL_SET'.encode('utf-16le'))
            lib = assembly.parent.parent / 'Plugins/x86_64/libbopl_agent.so'
            lib.parent.mkdir(parents=True)
            lib.write_bytes(b'old')
            model = root / 'dummy.bin'
            model.write_bytes(b'weights')
            for delay in (0, 9, False, None):
                cfg = dict(learner_delay_ticks=delay, observation_delay_ticks=0)
                Path(str(model) + '.json').write_text(json.dumps(dict(weights_sha256=preflight.sha256(model), config=cfg)))
                report = preflight.inspect(root, model)
                self.assertEqual(report['sha256']['library'], preflight.sha256(lib))
                errors = report['static_blockers']
                self.assertIn('assembly lacks RlFrameStream', errors)
                self.assertIn('assembly lacks RlDuelSeats', errors)
                self.assertNotIn('assembly lacks BOPL_LEVEL_SET', errors)
                self.assertIn('shim lacks export bopl_agent_set_map', errors)
                self.assertTrue(any('joystick' in e for e in errors))
                self.assertEqual(any(e.startswith('fixed launch:') for e in errors), not (type(delay) is int and delay == 0))


if __name__ == '__main__':
    unittest.main()

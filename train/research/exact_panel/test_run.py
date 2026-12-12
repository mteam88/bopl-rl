"""Real scenarios, synthetic outcomes; no GPU, native library, or panel reads."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exact_panel import run as runner
from mirror_panel.test_fixture import simulate


def mock_bridge(out):
    b = runner.b
    models = {str(b.m.BASE):list(b.m.BASE_ID)}
    models.update({str(k):[str(i),'meta'] for i,(k,_,_) in enumerate(b.candidates())})
    blocks = {}
    for key, label, a, r, kw in b.m.batches():
        rows = b.f.schedule(kw, b.m.FLAGS[label['arm']])[0]
        for row in rows:
            row.update(a=str(a), b=str(r), seed_base=kw['seed_base'], ticks=108, draw_kind=None,
                       outcome='b' if row['side'] else 'a', behavior=dict(chords_a=0,hold_gt0_a=0,latched_a=0))
        data = b''.join(map(runner.canonical,rows))
        (out/f'{key}.jsonl').write_bytes(data)
        blocks[key] = b.t.receipt(data, rows)
    return dict(proof=dict(models=models)), blocks


def mock_mirror(out):
    models = simulate(out)['models']
    for key,actor in models.items():
        actor.update(sha256=key, metadata_sha256=key+'-meta')
    return dict(models=models), runner.read(out/'receipt.json')['blocks']


class TestRun(unittest.TestCase):
    def test_plan(self):
        for name, make, count in [(runner.B, mock_bridge, 15872), (runner.M, mock_mirror, 23808)]:
            with self.subTest(name=name), TemporaryDirectory() as tmp, runner.bindings(name):
                out = Path(tmp)
                evidence, blocks = make(out)
                roster = runner.participants(name, evidence)
                spec = dict(protocol=name,panel=dict(games=count))
                pin = runner.checksum(spec)
                parity = {str(a):dict(a=roster[a][1],b=roster[r][1],seed=seed,steps_per_seat=64,
                            device='cuda',rows=31744,max_abs=0.,gate=runner.lg.VERSION)
                          for a,r,seed in runner.pilots(name, roster)}
                plan = dict(spec=spec,pin=pin,parity=parity,**evidence)
                (out/'plan.json').write_bytes(runner.canonical(plan))
                receipt = dict(allocation=runner.checksum(plan),blocks=blocks)
                (out/'receipt.json').write_bytes(runner.canonical(receipt))
                report = runner.reconstruct(out,plan)
                self.assertEqual((report['protocol'],report['games']),(name,count))
                with patch.object(runner,'folder',return_value=out),patch.object(runner,'upstream',return_value=evidence) as upstream:
                    with self.assertRaisesRegex(ValueError,'not closed'):
                        runner.verify(spec,pin)
                    upstream.assert_not_called()
                    (out/'summary.json').write_bytes(runner.canonical(report))
                    runner.verify(spec,pin)
                    (out/'receipt.json').write_bytes(runner.canonical(dict(receipt,allocation='bad')))
                    with self.assertRaisesRegex(ValueError,'receipt'):
                        runner.verify(spec,pin)
                record = next(iter(parity.values()))
                for bad in (dict(rows=0),dict(gate='legacy'),dict(max_abs=1e-9),dict(a=['wrong'])):
                    with patch.dict(record,bad), self.assertRaisesRegex(ValueError,'layout gate'):
                        runner.reconstruct(out,plan)
                parity.popitem()
                with self.assertRaisesRegex(ValueError,'incomplete pilots'):
                    runner.reconstruct(out,plan)

    def test_legacy_pin_drift(self):
        for name,module in [(runner.B,runner.b),(runner.M,runner.mx)]:
            with runner.bindings(name), patch.object(module,'freeze',return_value=dict(trainer=runner.TRAIN)), \
                    self.assertRaisesRegex(ValueError,'drift'):
                runner.freeze(name)
        self.assertIs(runner.mx.train.plan,runner.repair.mx_plan)

    def test_nested_pause(self):
        with TemporaryDirectory() as tmp, patch.object(runner.b.train,'guard'),patch.object(runner.b.rsp,'preflight') as gpu:
            (Path(tmp)/'PAUSE').touch()
            with self.assertRaisesRegex(ValueError,'paused'):
                runner.ready(Path(tmp),allow_self=True)
            gpu.assert_not_called()


if __name__ == '__main__':
    unittest.main()

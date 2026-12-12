"""CPU-only tests: no game, training, device, or replication reservation."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from br_run import run as r
from br_run.run import panel as p, s, mx
from br_run.panel import ev, f


class TestStudy(unittest.TestCase):
    def test_private_parser_and_inverse(self):
        spec = s.freeze()
        self.assertEqual([j['seed'] for j in spec['trials']], list(f.SEEDS))
        self.assertEqual(spec['canary'][0]['seed'],38315)
        self.assertEqual(len(spec['configs']),7)
        panel = r.prospective(spec)
        self.assertEqual(panel['trainer'], mx.checksum(spec))
        self.assertNotEqual(mx.checksum(panel),spec['panel_design'])
        with patch.object(p,'freeze',return_value=dict(panel,environment={})):
            with self.assertRaisesRegex(ValueError,'panel changed'):
                r.prospective(spec)
        with self.assertRaisesRegex(ValueError,'replication drift'):
            s.check_sources(dict(spec,summary='0'*64))
        self.assertIsNone(ev.gpu._LIB)

    def test_history(self):
        models = p.freeze('0'*64)['historical']
        self.assertEqual(set(models), {'base',*f.RIVALS})
        for k,pair in models.items():
            self.assertEqual(p.load(k,pair,'cpu')['ablate'],f.WRITERS[k])
        with self.assertRaisesRegex(ValueError,'changed weights'):
            p.load('s2',models['70b'],'cpu')
        self.assertIsNone(ev.gpu._LIB)

    def test_no_redirection_leak(self):
        for mod in (r.dc,r.audit,r.engine):
            self.assertIs(mod.s,s.old)
        with self.assertRaises(RuntimeError), r.contract():
            for mod in (r.dc,r.audit,r.engine):
                self.assertIs(mod.s,s)
            raise RuntimeError
        for mod in (r.dc,r.audit,r.engine):
            self.assertIs(mod.s,s.old)

    def test_no_outputs(self):
        with TemporaryDirectory() as tmp, patch.object(s,'folder',return_value=Path(tmp)), \
                patch.object(p,'OUT',Path(tmp)), patch.object(s,'guard'), patch.object(s,'upstream') as proof:
            with self.assertRaisesRegex(ValueError,'missing closure'):
                r.verify_train('fake')
            with self.assertRaisesRegex(ValueError,'output already exists'):
                r.launch({},True)
            with self.assertRaisesRegex(ValueError,'panel not closed'):
                p.verify({},'fake',None)
            proof.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_boundaries(self):
        with patch.object(s,'guard') as guard, patch.object(ev,'ready') as ready, patch.object(ev.time,'sleep'):
            ready.side_effect = [ValueError('low GPU memory'),None,None,None,None,ValueError('paused')]
            p.boundary(time.monotonic()+300, training=True)
            self.assertEqual([x.kwargs['allow_self'] for x in ready.call_args_list],[False]*4)
            p.boundary(time.monotonic()+300, training=False)
            self.assertEqual(ready.call_args.kwargs,{'allow_self':True})
            with self.assertRaisesRegex(ValueError,'paused'):
                p.boundary(time.monotonic()+300, training=True)
            self.assertEqual(guard.call_count,8)

    def test_coverage(self):
        counts = [[1,1] for _ in range(256)]
        with patch.object(r,'read',return_value={'exposure':{'boundary_witnessed':counts}}):
            r.coverage(Path('.'))
            counts[-1][0] = 0
            with self.assertRaisesRegex(ValueError,'missing witnessed'):
                r.coverage(Path('.'))

    def test_parity(self):
        models = {k:[str(i),str(i+100)] for i,k in enumerate(f.PATHS)}
        parity = {a+'/'+b:dict(gate=ev.layout.VERSION, a=models[a], b=models[b], seed=base,
                  device='cuda', steps_per_seat=64, rows=2*248*64, max_abs=0.) for a,b,base in f.pilots()}
        p.validate(models,parity)
        with self.assertRaisesRegex(ValueError,'duplicate'):
            p.validate(dict(models,k2=models['s2']),parity)
        with self.assertRaisesRegex(ValueError,'pilot roster'):
            p.validate(models,dict(parity,extra={}))
        parity['base/r2']['max_abs'] = 1e-9
        with self.assertRaisesRegex(ValueError,'receipt'):
            p.validate(models,parity)


if __name__=='__main__':
    unittest.main()

"""CPU only. Real sealed actor identities, invented game and parity records in a temporary folder."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_kc09
import check_kc10 as audit
import kc10 as q

C = q.T


class Panel(unittest.TestCase):
    def test_schedule(self):
        tasks = q.design()
        self.assertEqual(q.digest(tasks),q.SCHEDULE)
        worlds = set()
        for item,fx in zip(tasks,audit.fixtures(),strict=True):
            self.assertEqual(item,audit.task(*fx))
            worlds.update(row['seed'] for row in fx[-1])
        self.assertEqual(len(worlds),3968)
        self.assertFalse(worlds & {row['seed'] for *_,rows in check_kc09.fixtures() for row in rows})
        with self.assertRaisesRegex(ValueError,'closures'):
            q.paths('wrong')

    def test_controls(self):
        with TemporaryDirectory() as tmp,patch.object(q,'CONTROL',Path(tmp)/'controls'),redirect_stdout(io.StringIO()):
            q.controls(C)
            paths = q.paths(C)
            for key in q.BLENDS:
                self.assertEqual(q.h.identify(paths[key]),q.h.identify(q.A/'kc10-controls'/(key+'.bin')))
            with self.assertRaises(FileExistsError):
                q.controls(C)
            paths['blend'].write_bytes(paths['jointblend'].read_bytes())
            with self.assertRaisesRegex(ValueError,'midpoint'):
                q.paths(C)

    def test_dispatch(self):
        @contextmanager
        def device(out):
            out.mkdir()
            yield

        def parity(h,a,b,seed):
            return dict(a=a,b=b,seed=seed,rows=31744,device='cuda',steps_per_seat=64,
                        max_abs=0.,gate='strided-fp32-exact-v1')

        rng = q.h.np.random.default_rng(108)
        def play(a,b,pa_loaded,pb_loaded,games_out,**kw):
            rows = q.h.schedule(kw)
            for x,z,t in zip(rows,rng.integers(0,3,248),rng.integers(0,6,248),strict=True):
                ticks = [1,600,601,6959,6960,10800][t]
                outcome = 'draw' if ticks==10800 else ('a','b','draw')[z]
                kind = 'timeout' if ticks==10800 else 'both-dead' if outcome=='draw' else None
                n = (ticks+3)//4
                x.update(a=a,b=b,seed_base=kw['seed_base'],ticks=ticks,outcome=outcome,draw_kind=kind,
                         behavior=dict(decisions=n,free_a=n,free_b=n-1,latched_a=0,latched_b=1))
            raw = b''.join(q.p.teacher.canonical(x)+b'\n' for x in rows)
            games_out.write_bytes(raw)
            return q.p.teacher.receipt(raw,rows)

        with TemporaryDirectory() as temp, patch.object(q,'OUT',Path(temp)/'mock'), \
                patch.object(audit,'ROOT',q.OUT),patch.multiple(q.r,device=device,guard=lambda out:None), \
                patch.object(q.s,'load',lambda k,path,device:q.h.identify(path)), \
                patch.object(q.gate,'preflight',parity),patch.object(q.gpu,'evaluate_matchup',play), \
                redirect_stdout(io.StringIO()):
            plan = q.freeze(C,q.TRAIN)
            q.launch(plan)
            seal = q.h.sha(q.OUT/'receipt.json')
            check = audit.verify(q.digest(plan),seal)
            self.assertEqual(check['passed'],q.h.read(q.OUT/'score.json')['passed'])
            with self.assertRaises(FileExistsError):
                q.launch(plan)
            raw = q.OUT/'roll_0_0_founder.jsonl'
            first,rest = raw.read_bytes().split(b'\n',1)
            row = json.loads(first)
            row['behavior']['free_a'] += 1
            raw.write_bytes(json.dumps(row).encode()+b'\n'+rest)
            with self.assertRaisesRegex(ValueError,'clock'):
                q.read(plan)
            with self.assertRaises(AssertionError):
                audit.verify(q.digest(plan),seal)


if __name__=='__main__':
    unittest.main()

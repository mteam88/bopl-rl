"""Exercise reservations and receipts without loading policies or playing games."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import run as r
from run import d


class Synthetic(TestCase):
    def setUp(self):
        self.actors = {k:[d.checksum(k),d.checksum('side:'+k)] for k in ['base',*map(str,d.SEEDS)]}
        self.spec = dict(actors=self.actors)
        self.rows = d.schedule(True)
        self.plan = r.reservation(self.spec,'a'*32,None)
        self.pilot = [self.game(row) for row in self.rows]
        self.controls = [self.game(row,self_test=True) for row in self.rows[:2]]

    def game(self,row,specs=None,actors=None,self_test=False):
        ids = r.identities(row,self.actors,self_test)
        game = dict(trace=d.checksum([row['world'],ids]),ticks=5,sd_tick=None,timeout=False,
                    won=[True,False],overflow_lines=1,max_first_overflow=52)
        return dict(row=row,game=game,actors=ids,events=[[[4,4,0]],[]],warnings=[[52,2,6]])

    def test_capture(self):
        line = b'Bopl policy observation overflow: 52 entities, 2 slimes, 6 slots (truncated)\n'
        with r.capture() as lines:
            os.write(2,line)
        self.assertEqual(lines,[[52,2,6]])
        for data in (line*3,line+b'not a warning'):
            with self.assertRaises(AssertionError), r.capture():
                os.write(2,data)

    def test_unexpected_stderr(self):
        with self.assertRaisesRegex(AssertionError,'shim diagnostic: .*problem') as ctx:
            r.warnings(b'problem'+b'!'*1000)
        self.assertLess(len(str(ctx.exception)),320)

    def test_telemetry(self):
        history = []
        obs = r.np.zeros(8,dtype='float32')
        r.observe(obs,0,history)
        obs[5],obs[7] = 1/48,1
        r.observe(obs,4,history)
        self.assertEqual(history,[[4,1,32]])
        obs[5] = 0.01
        with self.assertRaises(AssertionError):
            r.observe(obs,8,history)

    def test_malformed(self):
        r.receipt(self.plan,self.pilot,self.controls)
        for change in (dict(actors=self.pilot[1]['actors']),dict(warnings=[]),dict(warnings=[[48,2,6]]),
                       dict(events=[[],[[5,1,0]]]),dict(events=[[[0,1,0],[0,1,0]],[]]),
                       dict(events=[[[False,1,0]],[]]),dict(events=[[],[[0,49,0]]]),
                       dict(row=dict(self.rows[0],seat=False))):
            with self.subTest(change=change),self.assertRaises(AssertionError):
                r.receipt(self.plan,[dict(self.pilot[0],**change),*self.pilot[1:]],self.controls)
        bad = deepcopy(self.controls)
        bad[1]['game']['trace'] = 'f'*64
        with self.assertRaises(AssertionError):
            r.receipt(self.plan,self.pilot,bad)

    def test_launch(self):
        with TemporaryDirectory() as tmp, patch.multiple(r,PILOT=Path(tmp)/'short',OUT=Path(tmp)/'long',
                freeze=lambda:self.spec,play=self.game,guard=lambda:None), patch.dict(os.environ,INVOCATION_ID='a'*32):
            def zero(model,tmp):
                base = tmp/'base'
                base.write_bytes(d.canonical('base'))
                (tmp/'base.json').write_bytes(d.canonical('side:base'))
                return base,self.actors['base'][0]
            with patch.object(r.f,'zero',zero), patch.object(r,'D0',self.actors['base'][1]):
                r.launch(self.spec,None,None)
                sha = r.c.digest(r.PILOT/'receipt.json')
                prior = r.verify(r.PILOT,self.spec,sha)
                with self.assertRaises(FileExistsError):
                    r.launch(self.spec,None,None)
                with self.assertRaises(AssertionError):
                    r.launch(self.spec,sha,prior)
                os.environ['INVOCATION_ID'] = 'b'*32
                r.launch(self.spec,sha,prior)
                final = r.OUT/'receipt.json'
                digest = r.c.digest(final)
                result = r.verify(r.OUT,self.spec,digest,sha,prior)
                self.assertEqual(result['summary']['pooled']['games'],d.N)
                for wrong in (None, dict(prior, pilot=[])):
                    with self.assertRaises(AssertionError):
                        r.verify(r.OUT,self.spec,digest,sha,wrong)
                with self.assertRaises(AssertionError):
                    r.launch(self.spec,sha,prior)
                final.write_bytes(final.read_bytes()+b' ')
                with self.assertRaises(AssertionError):
                    r.verify(r.OUT,self.spec,digest,sha,prior)
                with self.assertRaises(AssertionError):
                    r.verify(r.OUT,self.spec,r.c.digest(final),sha,prior)


if __name__ == '__main__':
    main()

"""Synthetic X01 end-to-end receipts; never load a simulator or a trial directory."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import xpanel as x
import fit
import seat
import verify


def save(p, obj):
    p.write_text(json.dumps(obj, sort_keys=True, allow_nan=False))


def fake_game(f, side):
    return dict(level=f['level'], side=side, seed=f['seed'], opponent=f['opponent'],
                kits=[f['mine'], f['theirs']][::1-2*side], ticks=5, delay=0, decisions=2,
                forward_rows=2, rival_forwards=4, rollouts=0, history='a'*64, prefix_ok=True,
                flags=1, player_flags=[0,2], score=float(side), eligible=1, triggers=0,
                overrides=0, choices=[], requested=[0]*3, activated=[0]*3, overflow=0,
                deaths=1-side, kills=side)


class Trial(unittest.TestCase):
    def test_slots_and_geometry(self):
        obs = np.zeros(seat.layout.V4_OBS_TOTAL, np.float32)
        slots = obs[seat.layout.V4_SLOT_OFFSET:seat.layout.V4_ENTITY_OFFSET].reshape(24,18)
        slots[:4, [0,1,3,6,7,-1]] = [[1,1,1,0,1,4],[1,1,0,1,0,4],[1,0,.5,1,1,33],[1,1,.5,1,1,5]]
        self.assertEqual(seat.own_slots(obs), ([4,0,4], [[1,0],[0,0],[0,1]]))
        slots[2,1], slots[2,3] = 1, 0  # duplicate slot / clone
        self.assertEqual(seat.own_slots(obs)[0], [4,0,4])
        slots[0,0] = 0
        self.assertEqual(seat.own_slots(obs)[0], [0,0,0])
        obs[:] = 1
        obs[seat.TRUTH] = 0
        self.assertEqual(np.flatnonzero(obs==0).tolist(), list(range(4764,4812)))
        self.assertEqual(obs[4812:].sum(), 24)

    def test_assignments_reservoir(self):
        dev = list(x.fixtures(x.DEV,32))
        test = list(x.fixtures(x.TEST,124))
        self.assertEqual(len({f['level'] for f in dev[:48]}),24)
        self.assertFalse({f['level'] for f in dev[:48]} & {f['level'] for f in dev[48:]})
        self.assertEqual({f['level'] for f in test},set(range(124)))
        for field in ('policy','seed'):
            self.assertEqual(len({f[field] for f in dev+test}),312)
        for f in dev+test:
            self.assertFalse({1,12,15} & set(f['mine']+f['theirs']))
        roots = list(range(0,1200,3))
        self.assertEqual(verify.reservoir(dev[0],0,roots[:128]),roots[:128])
        sample = verify.reservoir(dev[0],0,roots)
        self.assertEqual(len(set(sample)),128)
        self.assertEqual(sample,sorted(set(sample)&set(roots)))
        self.assertNotEqual(sample,verify.reservoir(dev[0],1,roots))
        self.assertEqual(sample,verify.reservoir(dev[0],0,roots))

    def test_invalid_games(self):
        f = next(x.fixtures(x.DEV,1))
        r = fake_game(f,1)
        verify.check_game(r,f,1)
        for change in [dict(delay=9),dict(rollouts=1),dict(forward_rows=4),dict(score=0),
                       dict(flags=3),dict(prefix_ok=False),dict(triggers=1,choices=[[2,0]])]:
            with self.assertRaises(AssertionError):
                verify.check_game(dict(r,**change),f,1)

    def test_complete_ledger_and_tamper(self):
        data = dict(dev=list(x.fixtures(x.DEV,32)),test=list(x.fixtures(x.TEST,124)))
        with tempfile.TemporaryDirectory() as tmp, patch.object(x,'lock',return_value=data):
            p = Path(tmp)
            save(p/'inputs.json',data)
            dev = [dict(seed=f['seed'],level=f['level'],side=side,history='a'*64,
                        eligible=[1],selected=[1],decisions=2) for f in data['dev'] for side in (0,1)]
            save(p/'development.json',dev)
            splits = []
            for split, part in [('train',dev[:96]),('valid',dev[96:])]:
                n = len(part)
                z = {k:np.array([r[k] for r in part]) for k in ('seed','level','side')}
                z.update(n=np.ones(n,int),logp=np.zeros((n,4,3)),ready=np.ones((n,3,2)),
                         y=np.zeros((n,512)),kit=np.tile([2,3,4],(n,1)),
                         menu=np.tile([[a,0,0] for a in range(4)],(n,1,1)),
                         adv=np.tile([0.,1.,1.,1.],(n,2,1)))
                np.savez(p/f'{split}.npz',**z)
                splits.append(z)
            model, report = fit.fit(*splits)
            save(p/'model.json',model)
            save(p/'diagnostics.json',report)
            key, rows = {}, []
            for f in data['test']:
                for side in (0,1):
                    for arm in 'SPR':
                        token = str(len(key))
                        key[token] = arm
                        r = dict(fake_game(f,side),id=token)
                        if arm!='R':
                            idx = seat.placebo(model,(f['policy']<<32)|(side<<6)) if arm=='P' else 1
                            r.update(choices=[[0,idx]],triggers=1,overrides=1,history='b'*64)
                        rows.append(r)
            save(p/'key.json',key)
            save(p/'freeze.json',dict(files=verify.evidence(p),order=list(key)))
            def seal():
                (p/'games.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                save(p/'done.json',dict(cpu_seconds=1,freeze=x.digest(p/'freeze.json'),records=x.digest(p/'games.jsonl')))
            seal()
            result = verify.validate(p,x.pin(data))
            self.assertEqual(result['all']['arms']['S']['games'],496)
            self.assertFalse(any(result['screen']['advance'].values()))
            rows[1]['choices'][0][1] = 1+rows[1]['choices'][0][1]%3
            seal()
            with self.assertRaises(AssertionError): verify.validate(p,x.pin(data))
            dev[0]['selected'] = []
            save(p/'development.json',dev)
            with self.assertRaises(AssertionError): verify.validate_dev(p,data['dev'])


if __name__ == '__main__':
    unittest.main()

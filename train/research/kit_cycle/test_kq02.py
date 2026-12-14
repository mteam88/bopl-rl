"""Offline KQ02 integration tests with invented games and temporary model files."""
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kq02 as q
import check_kq02 as oracle
import kq02_effects as effects


class Schedule(unittest.TestCase):
    def test_tasks(self):
        tasks = q.design()
        self.assertEqual(q.digest(tasks),'c76ffdfc3bb652a1bd7a165e4d1d75a51c75695c22c7642734071e78b1a5a5ac')
        worlds = defaultdict(set)
        counters = Counter()
        by_rival = Counter()
        for task,fixture in zip(tasks,oracle.fixtures(),strict=True):
            self.assertEqual(task,oracle.task(*fixture))
            _,family,pilot,rival,rows = fixture
            if pilot!='founder':
                continue
            for row in rows[::2]:
                a,b = row['kits'][:3],row['kits'][3:]
                worlds[row['seed']].add((row['map'],rival,tuple(b),family))
                if family=='other':
                    self.assertNotIn(sorted(a),[sorted(kit) for kit in q.r.FILM])
                else:
                    by_rival[family,rival,tuple(a),row['map']] += 1
                    if b==oracle.KITS[family][1]:
                        counters[family,row['map']] += 1
                        continue
                self.assertNotIn(tuple(sorted(b)),oracle.exclusions())
        self.assertEqual(len(worlds),1984)
        self.assertEqual({len(x) for x in worlds.values()},{1})
        self.assertEqual(len(counters),248)
        self.assertEqual(set(counters.values()),{6})
        self.assertEqual(len(by_rival),2*2*6*124)
        self.assertEqual(set(by_rival.values()),{2})

    def test_selection(self):
        def cell():
            return dict(score=.65,minus_pp=dict(founder=[4.,2.],ordinary=[3.,5.]),
                        late_minus_pp=dict(founder=[1.,3.]))
        labels = ['roll','roll/seat0','roll/seat1','roll/dc','roll/r2','roll/random']
        labels.extend(f'roll/order{i}' for i in range(6))
        groups = {label:{k:cell() for k in ('joint','tilted','specialist')} for label in labels}
        groups['roll/order0']['joint']['minus_pp']['founder'][0] = -5.
        self.assertEqual(q.nominate(groups,'roll'),'joint')
        for label,field,ref,value in [('roll','minus_pp','ordinary',2.99),
                                      ('roll','minus_pp','founder',2.),
                                      ('roll','late_minus_pp','founder',0.),
                                      ('roll/order0','minus_pp','founder',-5.01),
                                      *((k,'minus_pp','founder',0.) for k in labels[1:6])]:
            bad = deepcopy(groups)
            bad[label]['joint'][field][ref][0] = value
            self.assertIsNone(q.nominate(bad,'roll'))
        groups['roll']['joint']['score'] = .64
        self.assertEqual(q.nominate(groups,'roll'),'tilted')
        groups['roll']['specialist']['score'] = .7
        self.assertEqual(q.nominate(groups,'roll'),'specialist')

    def test_zero_and_pairing(self):
        # Non-binary fractions in individual map means must not perturb a pooled tie.
        rows = [dict(seed=i,map=i//3,side=i%2,b='dc',kits=[],ticks=5,draw_kind=None,outcome='b')
                for i in range(372)]
        cell = {k:deepcopy(rows) for k in q.SHARED}
        for i in (0,1,2):
            cell['joint'][i]['outcome'] = 'a'
        for i in (0,3,6):
            cell['founder'][i]['outcome'] = 'a'
        delta,half = q.summaries(cell)['joint']['minus_pp']['founder']
        self.assertEqual(delta,0.)
        self.assertGreater(half,0)
        cell['ordinary'][0]['side'] = 1
        with self.assertRaisesRegex(ValueError,'unmatched start'):
            q.summaries(cell)


def write_model(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data.encode())
    q.h.save(path.with_suffix('.bin.json'),dict(weights_sha256=q.h.sha(path)))
    return q.h.identify(path)


@contextmanager
def synthetic():
    # No live training or panel path is accessed. Only actor inference, guards
    # and device setup are stubbed. Use the actual plan, dispatcher and scorer.
    with TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        train,out = root/'ks04',root/'panel'
        founder = root/'founder.bin'
        fid = write_model(founder,'founder')
        rivals = dict(dc=root/'dc01/broad_12881/train/checkpoints/policy-491520000.bin',r2=root/'r2.bin')
        ids = {k:write_model(path,k) for k,path in rivals.items()}
        train.mkdir()
        q.h.save(train/'plan.json',dict(pin=q.TRAIN))
        allocation = q.h.sha(train/'plan.json')
        records = {}
        for arm,n in q.ks.ARMS.items():
            path = train/arm/'train/checkpoints'/f'policy-{n*49152:09d}.bin'
            weights,meta = write_model(path,arm)
            rec = dict(path=str(path),pin=q.TRAIN,seed=q.ks.SEED,updates=n,learner_steps=n*24576,
                       initial=dict(sha256=fid[0]),endpoint=dict(sha256=weights,metadata_sha256=meta))
            q.h.save(train/arm/'receipt.json',rec)
            records[arm] = q.h.sha(train/arm/'receipt.json')
        q.h.save(train/'complete.json',dict(allocation=allocation,records=records))
        stack.enter_context(patch.multiple(q,A=root,OUT=out,RIVALS=ids,ALLOCATION=allocation))
        stack.enter_context(patch.object(q.ks,'OUT',train))
        stack.enter_context(patch.multiple(q.ks.o,PARENT=founder,IDENTITY=dict(sha256=fid[0],metadata_sha256=fid[1])))
        stack.enter_context(patch.object(q.h,'OPP',rivals))
        stack.enter_context(patch.object(q.r,'inputs',lambda:{}))
        yield q.freeze(q.h.sha(train/'complete.json'),q.TRAIN)


class Dispatch(unittest.TestCase):
    def test_full_panel(self):
        @contextmanager
        def device(out):
            out.mkdir()
            yield

        def parity(h,a,b,seed):
            return dict(a=a,b=b,seed=seed,rows=31744,device='cuda',steps_per_seat=64,
                        max_abs=0.,gate='strided-fp32-exact-v1')

        batches = []
        rng = q.h.np.random.default_rng(107)
        def play(a,b,pa_loaded,pb_loaded,games_out,**kw):
            name = games_out.stem
            family,_,_,pilot = name.split('_')
            rival = 'r2' if b.endswith('r2.bin') else 'dc'
            rows = q.h.schedule(kw)
            for x,z,t in zip(rows,rng.integers(0,3,248),rng.integers(0,6,248),strict=True):
                ticks = [1,600,601,6959,6960,10800][t]
                outcome = 'draw' if ticks==10800 else ('a','b','draw')[z]
                kind = 'timeout' if ticks==10800 else 'both-dead' if outcome=='draw' else None
                n = (ticks+3)//4
                x.update(a=a,b=b,seed_base=kw['seed_base'],ticks=ticks,outcome=outcome,draw_kind=kind,
                         behavior=dict(decisions=n,free_a=n,free_b=n-1,latched_a=0,latched_b=1,
                                       buttons_a=[0,n,n//2,1]))
            raw = b''.join(q.p.teacher.canonical(x)+b'\n' for x in rows)
            games_out.write_bytes(raw)
            batches.append((family,pilot,rival,rows))
            return q.p.teacher.receipt(raw,rows)

        with synthetic() as plan,patch.multiple(q.r,device=device,guard=lambda out:None), \
                patch.object(q.s,'load',lambda k,path,device:q.h.identify(path)), \
                patch.object(q.gate,'preflight',parity),patch.object(q.gpu,'evaluate_matchup',play), \
                redirect_stdout(io.StringIO()):
            q.launch(plan)
            self.assertEqual(len(batches),272)
            score = q.h.read(q.OUT/'score.json')
            oracle.compare(score,oracle.reconstruct(batches[::-1]))
            effects.checked_contrasts(batches[::-1],score)
            with self.assertRaises(FileExistsError):
                q.launch(plan)
            late = q.OUT/'other_7_0_tilted.jsonl'
            old = late.read_bytes()
            row = json.loads(old.splitlines()[0])
            row['behavior']['latched_b'] = 99
            late.write_bytes(json.dumps(row).encode()+b'\n'+old.split(b'\n',1)[1])
            with self.assertRaisesRegex(ValueError,'clock'):
                q.read(plan)
            late.write_bytes(old)
            (q.OUT/'extra.jsonl').touch()
            with self.assertRaisesRegex(ValueError,'batch set'):
                q.read(plan)
            Path(plan['paths']['joint']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'wrong weights'):
                q.paths(plan['ks'])


if __name__=='__main__':
    unittest.main()

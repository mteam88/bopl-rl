"""Exercise paired release boundaries on invented receipts and a fake device only."""
from contextlib import redirect_stderr, redirect_stdout
import json
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mix_run import run as r, worker as w
from mix_run.run import s, mx, ev, f, panel, canonical, digest


class Supervisor(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(redirect_stdout(StringIO()))
        for mod in (s,r,w):
            self.enterContext(patch.object(mod,'A',self.root))
        self.enterContext(patch.object(r.rsp, 'preflight'))
        self.enterContext(patch.object(ev,'ready'))
        self.enterContext(patch.object(s.br,'guard'))
        self.enterContext(patch.object(r.signal,'alarm'))
        self.enterContext(patch.object(s,'sources',return_value={'synthetic':'v1'}))
        self.enterContext(patch.object(s,'br_seals',return_value={'summary':'s'}))
        self.models = {k:[f'{i:064x}',f'{100+i:064x}'] for i,k in enumerate(f.PATHS,1)}
        upstream = self.root/'br'/'panel'
        upstream.mkdir(parents=True)
        self.enterContext(patch.object(s.br,'folder',return_value=upstream.parent))
        mx.save(upstream/'plan.json',dict(models=self.models))
        mx.save(upstream/'receipt.json',dict(allocation=digest(upstream/'plan.json')))
        mx.save(upstream/'summary.json',dict(pin=s.BR_PANEL,decision=dict(review_mix=True),
                                            receipt_sha256=digest(upstream/'receipt.json')))
        self.proof = dict(summary='s',allocation=digest(upstream/'plan.json'),receipt=digest(upstream/'receipt.json'),
                          models={k:self.models[k] for k in ('base',*f.RIVALS,*f.br.G)})
        self.assertEqual(s.worker_proof(),self.proof)
        self.up = self.enterContext(patch.object(s,'upstream',side_effect=self.proof.copy))
        self.enterContext(patch.object(s,'resolve',side_effect=lambda:{j.key:j.contract()['config_sha256']
                                                                    for b in (True,False) for j in s.jobs(b)}))
        self.enterContext(patch.object(f,'fingerprint',return_value={'schedule_sha256':panel.SCHEDULE}))
        self.enterContext(patch.object(ev.teacher,'check_pins',return_value='fake'))
        self.spec = s.freeze()
        self.test = s.prospective(self.spec)
        self.started = []
        self.enterContext(patch.object(mx,'supervise',side_effect=self.supervise))
        self.enterContext(patch.object(r.audit,'receipt',side_effect=self.receipt))
        self.enterContext(patch.object(w.dc,'trainer',return_value=('mock',None)))
        self.enterContext(patch.object(w.engine,'train',side_effect=self.train))
        self.enterContext(patch.object(s,'runtime'))
        self.enterContext(patch.dict(f.PATHS,{j.arm.lower()+str(j.seed):Path(j.final) for j in s.jobs(False)}))
        by_path = {v:self.models[k] for k,v in f.PATHS.items()}
        self.enterContext(patch.object(f.h,'identify',side_effect=by_path.__getitem__))

    def train(self, t, job, contract):
        self.assertEqual((t,sys.argv,contract), ('mock',contract['argv'][3:],job.contract()))
        self.started.append(job.key)

    def supervise(self, cmd, limit, *, fds, log, check):
        self.assertEqual(cmd[:4],[s.PYTHON,'-B','-u',s.HERE/'worker.py'])
        self.assertEqual(fds,(int(cmd[-1]),))
        self.assertEqual(limit,360 if cmd[4]=='canary' else 7200)
        self.assertEqual(mx.ENV,s.TRAIN_ENV)
        self.assertIs(mx.guard,s.guard)
        with patch.dict(os.environ,mx.ENV,clear=True):
            with patch.dict(os.environ,BOPL_EXTRA='1'), self.assertRaisesRegex(ValueError,'mode or env'):
                w.worker(*cmd[4:])
            with self.assertRaisesRegex(ValueError,'GPU lock'):
                w.worker(*cmd[4:-1],log.fileno())
            with self.assertRaisesRegex(ValueError,'allocation'):
                w.worker(*cmd[4:6],'0'*64,*cmd[-2:])
            with self.assertRaisesRegex(ValueError,'seal'):
                w.worker(*cmd[4:-2],'0'*64,cmd[-1])
            w.worker(*cmd[4:])

    def receipt(self, job, contract):
        key = job.arm.lower()+str(job.seed)
        pair = self.models.get(key,[key,'excluded'])
        return dict(path=job.final,arm=job.arm,seed=job.seed,endpoint=dict(sha256=pair[0],metadata_sha256=pair[1]))

    def test_train_and_seal(self):
        with self.assertRaisesRegex(ValueError,'seal'):
            r.launch(self.spec,False,None)
        self.assertFalse(s.folder(False).exists())
        ca = digest(r.launch(self.spec,True,None))
        with self.assertRaisesRegex(ValueError,'existing'):
            r.launch(self.spec,True,None)
        tr = digest(r.launch(self.spec,False,ca))
        self.assertEqual(self.started,[j.key for b in (True,False) for j in s.jobs(b)])
        self.assertEqual(r.participants(self.spec,self.test,ca,tr),self.models)
        for a,b in [(None,tr),(ca,'0'*64)]:
            with self.assertRaisesRegex(ValueError,'seal'):
                r.participants(self.spec,self.test,a,b)
        with patch.object(f.h,'identify',return_value=self.models['base']), self.assertRaisesRegex(ValueError,'actor'):
            r.participants(self.spec,self.test,ca,tr)
        for short in (True,False):
            receipt = s.jobs(short)[-1].dest/'receipt.json'
            data = receipt.read_bytes()
            receipt.write_bytes(data+b' ')
            with self.assertRaisesRegex(ValueError,'changed receipt'):
                r.participants(self.spec,self.test,ca,tr)
            receipt.write_bytes(data)

    def test_prospective_allocations(self):
        with patch.dict(os.environ,{},clear=True), patch.object(sys,'argv',['run.py','check']), \
                redirect_stdout(StringIO()) as out:
            r.main()
        pins = json.loads(out.getvalue())
        self.assertFalse(s.folder(True).exists())
        ca = digest(r.launch(self.spec,True,None))
        self.assertEqual(pins['canary_allocation'],digest(s.folder(True)/'plan.json'))
        argv = ['run.py','verify-canary','--pin',pins['training'],'--canary-sha256',ca]
        with patch.dict(os.environ,{},clear=True), patch.object(sys,'argv',argv), \
                redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            r.main()
        self.assertEqual(set(json.loads(out.getvalue())),{j.key for j in s.jobs(True)})
        self.assertFalse(s.folder(False).exists())
        r.launch(self.spec,False,ca)
        self.assertEqual(err.getvalue(),'training_allocation='+digest(s.folder(False)/'plan.json')+'\n')

    def test_lock_inheritance(self):
        path = self.root/'research-gpu.lock'
        with path.open('a') as fresh:
            with self.assertRaisesRegex(ValueError,'not held exclusively'):
                w.inherited_lock(fresh.fileno())
            with r.exclusive(10) as (fd,_):
                with self.assertRaises(BlockingIOError):
                    w.inherited_lock(fresh.fileno())
                # Exercise real Linux fork+exec descriptor inheritance on a private file.
                code = ('import sys;sys.path.insert(0,"train/research");from mix_run import worker as w;'
                        'w.A=w.Path(sys.argv[1]);w.inherited_lock(int(sys.argv[2]))')
                subprocess.run([sys.executable,'-B','-c',code,self.root,str(fd)],env=mx.cpu(),
                               pass_fds=(fd,),check=True,timeout=30)

    def test_worker_no_reentry(self):
        job = s.jobs(True)[0]
        job.dest.mkdir(parents=True)
        path = job.dest.parent/'plan.json'
        plan = mx.allocation(self.spec,self.proof)
        mx.save(path,plan)
        log = job.dest/'train.log'
        log.write_bytes(b'failed')
        with patch.dict(os.environ,s.TRAIN_ENV,clear=True), r.exclusive(10) as (fd,_):
            args = 'canary',job.key,plan['pin'],digest(path),fd
            with self.assertRaisesRegex(ValueError,'existing attempt'):
                w.worker(*args)
            log.unlink()
            log.symlink_to(self.root/'research-gpu.lock')
            with self.assertRaisesRegex(ValueError,'existing attempt'):
                w.worker(*args)
            log.unlink()
            log.touch()
            with patch.object(w.dc,'trainer',side_effect=RuntimeError('setup')), self.assertRaises(RuntimeError):
                w.worker(*args)
            self.assertEqual(s.read(job.dest/'attempt.json'),s.attempt(job,digest(path)))
            with self.assertRaisesRegex(ValueError,'existing attempt'):
                w.worker(*args)
        self.assertEqual(self.started,[])

    def test_wrong_stage_and_proof(self):
        with patch.dict(os.environ,s.TRAIN_ENV,clear=True), r.exclusive(10) as (fd,_):
            for short,proof,reason in ((False,self.proof,'seal'),(True,dict(self.proof,canary='x'),'allocation')):
                job = s.jobs(short)[0]
                job.dest.mkdir(parents=True)
                (job.dest/'train.log').touch()
                plan = mx.allocation(self.spec,proof)
                mx.save(job.dest.parent/'plan.json',plan)
                with self.assertRaisesRegex(ValueError,reason):
                    w.worker('canary' if short else 'run',job.key,plan['pin'],mx.checksum(plan),fd)
                self.assertFalse((job.dest/'attempt.json').exists())
        self.assertEqual(self.started,[])

    def test_attempt_tamper(self):
        ca = digest(r.launch(self.spec,True,None))
        (s.jobs(True)[0].dest/'attempt.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError,'seal'):
            r.launch(self.spec,False,ca)
        self.assertFalse(s.folder(False).exists())

    def test_reaudit_before_closure(self):
        first,last = s.jobs(True)
        def corrupt(t,job,contract):
            self.train(t,job,contract)
            if job == last:
                (first.dest/'receipt.json').write_bytes(b'{}')
        with patch.object(w.engine,'train',side_effect=corrupt), self.assertRaisesRegex(ValueError,'changed receipt'):
            r.launch(self.spec,True,None)
        self.assertEqual(self.started,[first.key,last.key])
        self.assertFalse((s.folder(True)/'complete.json').exists())

    def test_runtime(self):
        with patch.object(s,'A',Path(sys.prefix).parent), patch.dict(os.environ,mx.cpu(NVIDIA_TF32_OVERRIDE='0'),clear=True):
            RUNTIME(False)
            for name in ('LD_PRELOAD','LD_LIBRARY_PATH','LD_AUDIT','PYTHONHOME','PYTHONPATH'):
                with patch.dict(os.environ,{name:'other'}), self.assertRaisesRegex(ValueError,'loader'):
                    RUNTIME(False)
            with patch.dict(os.environ,s.TRAIN_ENV,clear=True):
                RUNTIME(True,worker=True)
                with self.assertRaisesRegex(ValueError,'loader'):
                    RUNTIME(True)

    def test_no_restart(self):
        with patch.object(mx,'supervise',side_effect=RuntimeError('aborted')), self.assertRaises(RuntimeError):
            r.launch(self.spec,True,None)
        self.assertFalse((s.folder(True)/'complete.json').exists())
        with self.assertRaisesRegex(ValueError,'existing'):
            r.launch(self.spec,True,None)
        with self.assertRaisesRegex(ValueError,'seal'):
            r.launch(self.spec,False,'a'*64)
        self.assertFalse(s.folder(False).exists())

    def test_guard_and_assignment(self):
        with patch.object(s,'sources',return_value={}), self.assertRaisesRegex(ValueError,'source'):
            r.launch(self.spec,True,None)
        self.assertFalse(s.folder(True).exists())
        with self.assertRaisesRegex(ValueError,'assignment'):
            r.group(dict(self.spec,trials=self.spec['trials'][::-1]),False)
        with self.assertRaisesRegex(ValueError,'panel drift'):
            s.prospective(dict(self.spec,panel_design='a'*64))
        with patch.object(ev.time,'sleep'), patch.object(ev,'ready',side_effect=[ValueError('low GPU memory')]+[None]*4) as ready:
            r.boundary(time.monotonic()+500,True)
            r.boundary(time.monotonic()+500,False)
            self.assertEqual([x.kwargs['allow_self'] for x in ready.call_args_list],[False]*4+[True])
        s.folder(True).mkdir()
        (s.folder(True)/'PAUSE').touch()
        with self.assertRaisesRegex(ValueError,'paused'):
            r.boundary(time.monotonic()+500,True)

    def test_panel_chain(self):
        ca = digest(r.launch(self.spec,True,None))
        tr = digest(r.launch(self.spec,False,ca))
        root = s.folder(False)/'panel'
        def dispatch(folder,spec,pin,models,guard):
            self.assertFalse(any(folder.iterdir()))
            guard()
            self.assertEqual((folder,spec,pin,models),(root,self.test,mx.checksum(self.test),self.models))
            plan = dict(spec=spec,pin=pin,models=models,parity={'fake':True})
            mx.save(root/'plan.json',plan)
            return plan,{'fake':'block'}
        def reconstruct(folder,plan,sha):
            self.assertEqual((root/'plan.json').read_bytes(),canonical(plan))
            self.assertEqual(sha,digest(root/'receipt.json'))
            return dict(pin=plan['pin'],receipt_sha256=sha)
        with patch.object(panel,'dispatch',side_effect=dispatch), patch.object(panel,'reconstruct',side_effect=reconstruct), \
                patch.object(ev.layout,'_precision'),patch.object(ev.gpu.torch.cuda,'device_count',return_value=1), \
                patch.object(ev.gpu.torch,'set_float32_matmul_precision'):
            args = self.spec,self.test,ca,tr
            path = r.launch_panel(*args)
            seals = digest(root/'receipt.json'),digest(path)
            self.assertEqual(r.verify_panel(*args,*seals),path)
            with self.assertRaisesRegex(ValueError,'existing'):
                r.launch_panel(*args)
            with self.assertRaisesRegex(ValueError,'seal'):
                r.verify_panel(*args,'b'*64,seals[1])
            path.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'summary drift'):
                r.verify_panel(*args,seals[0],digest(path))

    def test_negative_gate(self):
        from br_run import run as br
        path = self.root/'plan.json'
        mx.save(path,dict(models=self.models))
        with patch.object(s,'upstream',ORIGINAL), patch.object(s.br,'freeze',return_value={}), \
                patch.object(br,'prospective',return_value={}), patch.object(s,'BR_TRAIN',mx.checksum({})), \
                patch.object(s,'BR_PANEL',mx.checksum({})), patch.object(br.panel,'OUT',self.root), \
                patch.object(br.panel,'verify',return_value=dict(decision=dict(review_mix=False))):
            with self.assertRaisesRegex(ValueError,'did not authorize'):
                r.launch(self.spec,True,None)
        self.assertFalse(s.folder(True).exists())

    def test_worker_imports(self):
        code = ('import sys;sys.path.insert(0,"train/research");from mix_run import worker;'
                'assert not {"gpu_eval","torch","pufferlib._C"}.intersection(sys.modules)')
        subprocess.run([sys.executable,'-B','-c',code],env=mx.cpu(),check=True,timeout=30)


RUNTIME = s.runtime
ORIGINAL = s.upstream
if __name__ == '__main__':
    unittest.main()

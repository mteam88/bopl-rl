"""No GPU, no games, no production writes. Run from repo root in the RL venv."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mirror_train import trial as m, deals
sys.path.pop(0)
MAPS = m.read(m.ROOT/'native/data/map-sets.json')['training-111']


class Trial(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),'')
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_cpu_configs_pair_and_clock(self):
        spec = m.plan()
        private = m.A/'exposure01-fp32-build/dependency'
        self.assertEqual(spec['environment']['PYTHONPATH'], str(private))
        self.assertEqual(spec['build'], m.digest(private.parent/'receipt.json'))
        for key, value in dict(BOPL_GPU_SPLIT='0', BOPL_BATCHED_FWD='1', BOPL_TF32='0', BOPL_ROLLOUT_BF16='0',
                               BOPL_TRAIN_BF16='0', NVIDIA_TF32_OVERRIDE='0').items():
            self.assertEqual(spec['environment'][key], value)
        self.assertEqual([j['name'] for j in spec['trials']],
                         ['ordinary_14017','mirror_14017','mirror_14273','ordinary_14273'])
        self.assertEqual([j['name'] for j in spec['canary']],['ordinary_14529','mirror_14529'])
        for j in spec['trials']:
            self.assertEqual(j['endpoint'],str(m.OUT/j['name']/m.FINAL))
            self.assertEqual(j['updates']*m.LEARNER,393216000)
            self.assertEqual(j['updates']*m.PHYSICAL,524288000)
        self.assertEqual(len({j['config_sha256'] for j in spec['trials']+spec['canary']}),6)

    def test_mock_canary_loop_and_receipt(self):
        subprocess.run([m.PYTHON,'-B',m.HERE/'mock_loop.py'],env=m.cpu(PYTHONPATH=str(m.PRIVATE)),
                       check=True,timeout=90)

    def test_no_implicit_launch(self):
        with patch.object(m,'plan',return_value={}), patch.object(m,'launch') as launch:
            for mode in ('run','canary'):
                for extra in ([],['--pin','bad']):
                    with patch.object(sys,'argv',['trial.py',mode,*extra]), self.assertRaisesRegex(ValueError,'pin'):
                        m.main()
            launch.assert_not_called()

    def test_against_actual_c_sampler(self):
        binary = self.tmp/'draw'
        subprocess.run(['cc','-O2','-Itrain','-Isim/abi',m.HERE/'draw.c','-o',binary,'-lm'],check=True,timeout=30)
        n = 128
        for seed in (*m.SEEDS,m.CANARY):
            for arm,share in m.ARMS.items():
                args = [seed,n,int(1e6*share),*MAPS]
                raw = subprocess.check_output([binary],input=' '.join(map(str,args)).encode(),timeout=10)
                actual = np.frombuffer(raw,np.uint8).reshape(128,n,8).transpose(1,0,2)
                expected = deals.stream(seed,arm,MAPS,n)
                np.testing.assert_array_equal(actual,expected[:,:,:8])
                if share:
                    self.assertTrue(.46 < expected[:,:,8].mean() < .54)
                else:
                    self.assertFalse(expected[:,:,8].any())

    def test_deal_ledger(self):
        path = self.tmp/'trace'
        seed = m.CANARY
        workers = np.arange(128)
        for arm in m.ARMS:
            draws = deals.stream(seed,arm,MAPS,10)
            counts = np.array([2,2,3,6,7])[:,None]+np.zeros(128,dtype=int)
            trace = np.empty((5,128,10),dtype=deals.DTYPE)
            trace[:,:,0] = counts
            trace[:,:,1:9] = draws[counts-1,workers,:8]
            trace[:,:,9] = np.where(workers%2,(workers//2)%4,-1)
            trace.tofile(path)
            maps = Counter(map(str,draws[1:6,:,0].ravel()))
            def audit(maps=maps,hist=[80]*4):
                return deals.audit(path,seed,arm,4,MAPS,maps,hist)
            result = audit()
            self.assertEqual(result['observed_worker_rows'],640)
            self.assertEqual(result['completed']['games'],640)
            self.assertEqual(result['completed']['forced'],int(draws[1:6,:,8].sum()))
            self.assertEqual(result['within_rollout_unobserved_setups'],256)
            self.assertEqual(result['learner_decisions'],4*m.LEARNER)
            self.assertEqual(sum(result['completed']['slots_by_id'].values()),640*6)
            with self.assertRaises(ValueError): audit(hist=[81,79,80,80])
            with self.assertRaises(ValueError): audit(maps={})
            for column in range(10):
                changed = trace.copy()
                changed[2,3,column] += 1
                changed.tofile(path)
                with self.assertRaises(ValueError): audit()
            path.write_bytes(b'')
            with self.assertRaises(ValueError): audit()

    def test_no_adoption_pause_and_log_gates(self):
        path = self.tmp/'record.json'
        m.save(path,{'ok':1})
        with self.assertRaises(FileExistsError): m.save(path,{'ok':0})
        self.assertEqual(m.read(path),{'ok':1})
        with patch.object(m,'SMOKE',self.tmp), patch.object(m.rsp,'guard'):
            (self.tmp/'PAUSE').touch()
            with self.assertRaisesRegex(ValueError,'paused'): m.guard()
        for failure in ('','cuda error','NaN','non-finite','pufferl_load_frozen_bank:','Traceback (most recent call last)'):
            path.write_text(failure)
            with self.assertRaises(ValueError): m.check_log(path)
        path.write_text('healthy inference, CUBLAS_STATUS_SUCCESS')
        self.assertEqual(m.check_log(path),m.digest(path))


if __name__=='__main__':
    unittest.main()

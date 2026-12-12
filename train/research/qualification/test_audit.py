from hashlib import sha256
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import audit


class TestAudit(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'manifest.json'
        self.store = self.path.parent/'evidence'
        self.store.mkdir()
        self.data = dict(as_of='2026-01-01', identity_review=self.proof('identity'),
                         exposure_review=self.proof('exposures'), development=[], training_pairs=[],
                         aliases={f'p{i}':f'u{i}' for i in range(30)}, sources=[])
        self.data['aliases']['other'] = 'u1'

    def proof(self, name):
        h = sha256(name.encode()).hexdigest()
        (self.store/h).write_text(name)
        return h

    def source(self, kind, ranks):
        src = dict(id=kind, kind=kind, mode='standard-vanilla-singles', patch='test',
                   status='snapshot' if kind == 'ladder' else 'completed', rules=self.proof('rules'),
                   log=self.proof(kind), through='2025-12-31', reviewed='2026-01-01',
                   standings={f'p{i}':r for i,r in enumerate(ranks)}, series=[], final=None)
        self.data['sources'].append(src)
        return src

    def add(self, src, a, b, result='a'):
        mid = src['id']+str(len(src['series']))
        src['series'].append(dict(id=mid, date=src['through'], a=f'p{a}',
                                  b=None if b is None else f'p{b}', result=result))
        return mid

    def bracket(self):
        src = self.source('bracket',[1,2,3,3]+[5]*4+[9]*8)
        for size in (8,4,2,1):
            for i in range(size):
                src['final'] = self.add(src, i, i+size)
        return src

    def ladder(self, n=10, played=20, rivals=8):
        src = self.source('ladder',list(range(n,0,-1)))
        for i in range(played):
            self.add(src,0,1+i%rivals,'draw' if i%2 else 'b')
        for i in range(1,n-1):
            self.add(src,i,i+1)
        return src

    def check(self):
        raw = json.dumps(self.data).encode()
        self.path.write_bytes(raw)
        return audit(self.path,sha256(raw).hexdigest())

    def test_full_knockout_and_alias_exclusions(self):
        self.bracket()
        result = self.check()
        self.assertEqual(result['finalist_count'],2)
        self.assertEqual(set(result['candidates']),{'u0','u1','u2','u3'})
        self.assertEqual(result['candidates']['u2']['evidence'][0]['worst_rank'],4)
        self.data.update(development=['other'],training_pairs=[['p2','p0']])
        result = self.check()
        self.assertEqual(result['excluded_supported'],3)
        self.assertEqual(list(result['candidates']),['u3'])
        self.assertEqual(result['finalist_count'],0)

    def test_actual_starters(self):
        s = self.bracket()
        s['series'][0]['result'] = 'forfeit'
        self.assertEqual(self.check()['active_fields'],{'bracket':15})
        self.assertFalse(self.check()['candidates'])

    def test_nonplayed_series_never_qualify(self):
        s = self.bracket()
        s['series'][10].update(result='bye',b=None)
        self.add(s,2,6,'forfeit')
        self.add(s,2,6,'void')
        self.assertNotIn('u2',self.check()['candidates'])

    def test_final_must_be_played_and_consistent(self):
        s = self.bracket()
        for change in ({'result':'b'},{'result':'forfeit'},{'date':'2025-12-30'},{'result':'draw'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                s['series'][-1].update(result='a',date=s['through'])
                s['series'][-1].update(change)
                self.check()

    def test_ladder_threshold_and_ties(self):
        s = self.ladder()
        self.assertEqual(list(self.check()['candidates']),['u0'])
        s['standings']['p1'] = 10
        self.assertFalse(self.check()['candidates'])
        s['standings']['p1'] = 9
        s['series'][0]['result'] = 'void'
        self.assertFalse(self.check()['candidates'])

    def test_ladder_rivals_and_inactive(self):
        self.ladder(rivals=7)
        self.assertFalse(self.check()['candidates'])
        self.data['sources'].clear()
        self.ladder(n=9)['standings']['p9'] = -100
        self.assertFalse(self.check()['candidates'])

    def test_multiple_routes_one_person(self):
        self.bracket()
        self.ladder()
        r = self.check()
        self.assertEqual(len(r['candidates']),4)
        self.assertEqual(len(r['candidates']['u0']['evidence']),2)
        self.assertEqual(r['finalist_count'],2)

    def test_duplicate_id_and_seats(self):
        s = self.ladder()
        for change in ({'id':'ladder1'},{'b':'p0'},{'b':'missing'},{'result':'unknown'}):
            old = s['series'][0].copy()
            s['series'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()
            s['series'][0] = old
        s['standings']['other'] = 9
        with self.assertRaises(ValueError):
            self.check()

    def test_window_and_stale_snapshot(self):
        s = self.ladder()
        s['series'][0]['date'] = '2025-07-05'
        self.assertTrue(self.check()['candidates'])
        for bad in ('2025-07-04','2026-01-01'):
            s['series'][0]['date'] = bad
            with self.assertRaises(ValueError):
                self.check()
        s['series'][0]['date'] = s['through']
        s['through'] = '2025-12-30'
        with self.assertRaisesRegex(ValueError,'full window'):
            self.check()

    def test_digests(self):
        s = self.bracket()
        self.check()
        with self.assertRaisesRegex(ValueError,'manifest digest'):
            audit(self.path,'0'*64)
        (self.store/s['log']).write_text('changed')
        with self.assertRaisesRegex(ValueError,'changed evidence'):
            self.check()
        (self.store/s['log']).unlink()
        with self.assertRaisesRegex(ValueError,'missing'):
            self.check()

    def test_finalist_requires_two_played_wins_in_that_event(self):
        s = self.bracket()
        for row in s['series']:
            if row['a'] == 'p1' and row['b'] != 'p9':
                row['result'] = 'forfeit'
        result = self.check()
        self.assertEqual(result['active_fields']['bracket'],16)
        self.assertNotIn('u1',result['candidates'])
        self.assertEqual(result['finalist_count'],1)
        ladder = self.ladder()
        ladder['standings']['p1'] = 11
        for i in range(20):
            self.add(ladder,1,2+i%8)
        self.assertFalse(self.check()['candidates']['u1']['finalist'])

    def test_alias_chains_and_cycles(self):
        self.bracket()
        for dest in ('u2','p1','other'):
            self.data['aliases']['u1'] = dest
            with self.subTest(dest=dest), self.assertRaisesRegex(ValueError,'alias chain'):
                self.check()

    def test_deduplicate_sources_and_series(self):
        b, l = self.bracket(), self.ladder()
        for k in ('log','id'):
            old, l[k] = l[k], b[k]
            with self.subTest(k=k), self.assertRaisesRegex(ValueError,'duplicate source'):
                self.check()
            l[k] = old
        l['series'][3]['id'] = b['final']
        with self.assertRaisesRegex(ValueError,'duplicate series'):
            self.check()

    def test_no_rank_inflation_or_invalid_inactive_places(self):
        b = self.bracket()
        b['standings']['p16'] = 3
        for i in range(4,16):
            b['standings'][f'p{i}'] += 1
        self.assertEqual(set(self.check()['candidates']),{'u0','u1'})
        b['standings']['p17'] = 19
        with self.assertRaisesRegex(ValueError,'noncompetition'):
            self.check()

    def test_cli_fails_closed_duplicate_key(self):
        self.bracket()
        raw = ('{"training_pairs":[], '+json.dumps(self.data)[1:]).encode()
        self.path.write_bytes(raw)
        result = subprocess.run([sys.executable,'-B',Path(__file__).with_name('audit.py'),self.path,
                                 '--sha256',sha256(raw).hexdigest()],capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertEqual(result.stdout,'')
        self.assertIn('duplicate JSON key',result.stderr)

    def test_reject_partial_or_wrong_scope(self):
        s = self.bracket()
        for change in ({'reviewed':'2026-01-02'},{'status':'pending'},{'mode':'doubles'},
                       {'final':True},{'patch':''},{'exhibition_score':1}):
            old = s.copy()
            s.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()
            s.clear()
            s.update(old)
        self.data['training_pairs'] = [['p1','other']]
        with self.assertRaisesRegex(ValueError,'replay seats'):
            self.check()


if __name__ == '__main__':
    unittest.main()

from hashlib import sha256
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from audit import audit


class TestAudit(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'manifest.json'
        self.store = self.path.parent/'evidence'
        self.store.mkdir()
        self.data = dict(as_of='2026-01-01',
                         development=['p29'], training_rosters={},
                         aliases={f'p{i}':f'u{i}' for i in range(30)}, sources=[])
        self.data['aliases']['other'] = 'u1'
        self.identity()
        self.inventory(['u29'], {})

    def identity(self):
        obj = dict(as_of=self.data['as_of'], aliases=self.data['aliases'], review=self.proof('identity notes'))
        self.data['identity_review'] = self.proof(json.dumps(obj))

    def order(self, src, aliases, **kw):
        obj = dict(source=src['id'],through=src['through'],aliases=aliases)
        obj.update(kw)
        src['snapshot_order'] = self.proof(json.dumps(obj))

    def inventory(self, dev, seats, index=None):
        if index is None:
            index = dict(as_of=self.data['as_of'],replay_players={h:len(v) for h,v in seats.items()},
                         all_bot=sorted(h for h,v in seats.items() if set(v) == {'@bot'}))
        obj = dict(as_of=self.data['as_of'],review=self.proof('exposure notes'), development_people=dev,
                   replay_seats=seats,training_index=self.proof(json.dumps(index)))
        self.data['exposure_review'] = self.proof(json.dumps(obj))

    def proof(self, name):
        h = sha256(name.encode()).hexdigest()
        (self.store/h).write_text(name)
        return h

    def source(self, kind, ranks):
        src = dict(id=kind, kind=kind, mode='standard-vanilla-singles', patch='test',
                   status='snapshot' if kind == 'ladder' else 'completed', rules=self.proof('rules'),
                   log=self.proof(kind), through='2025-12-31', reviewed='2026-01-01',
                   series=[], final=None)
        board = {f'p{i}':r for i,r in enumerate(ranks)}
        if kind == 'ladder':
            src.update(ratings_higher_better=board, method=self.proof('rating scheme'))
            self.order(src,list(board))
        else:
            src.update(places=board, starts='2025-12-30')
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
            self.add(src,0,1+i%rivals)
        for i in range(1,n):
            for j in range(i+1,n):
                for _ in range(3):
                    self.add(src,i,j,'draw')
        return src

    def check(self, historical=True):
        raw = json.dumps(self.data).encode()
        self.path.write_bytes(raw)
        return audit(self.path,sha256(raw).hexdigest(),historical=historical)

    def test_full_knockout_and_alias_exclusions(self):
        self.bracket()
        result = self.check()
        self.assertEqual(result['finalist_count'],2)
        self.assertEqual(set(result['historical_candidates']),{'u0','u1','u2','u3'})
        self.assertEqual(result['historical_candidates']['u2']['evidence'][0]['worst_rank'],4)
        self.data.update(development=['other'],training_rosters={'a'*64:['p2','p0']})
        self.inventory(['u1'], {'a'*64:['u2','u0']})
        result = self.check()
        self.assertEqual(result['excluded_supported'],3)
        self.assertEqual(list(result['historical_candidates']),['u3'])
        self.assertEqual(result['finalist_count'],0)

    def test_actual_starters(self):
        s = self.bracket()
        s['series'][0]['result'] = 'forfeit'
        self.assertEqual(self.check()['active_fields'],{'bracket':15})
        self.assertFalse(self.check()['historical_candidates'])

    def test_nonplayed_series_never_qualify(self):
        s = self.bracket()
        s['series'][10].update(result='bye',b=None)
        self.add(s,2,6,'forfeit')
        self.add(s,2,6,'void')
        self.assertNotIn('u2',self.check()['historical_candidates'])

    def test_final_must_be_played_and_consistent(self):
        s = self.bracket()
        for change in ({'result':'b'},{'result':'forfeit'},{'date':'2025-12-30'},{'result':'draw'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                s['series'][-1].update(result='a',date=s['through'])
                s['series'][-1].update(change)
                self.check()

    def test_ladder_threshold_and_ties(self):
        s = self.ladder()
        self.assertEqual(list(self.check()['historical_candidates']),['u0'])
        s['ratings_higher_better']['p1'] = 10
        self.assertFalse(self.check()['historical_candidates'])
        s['ratings_higher_better']['p1'] = 9
        s['series'][0]['result'] = 'void'
        self.assertFalse(self.check()['historical_candidates'])

    def test_ladder_rivals_and_inactive(self):
        self.ladder(rivals=7)
        self.assertFalse(self.check()['historical_candidates'])
        self.data['sources'].clear()
        s = self.ladder(n=9)
        s['ratings_higher_better']['p9'] = -100
        self.order(s,list(s['ratings_higher_better']))
        self.assertFalse(self.check()['historical_candidates'])

    def test_multiple_routes_one_person(self):
        self.bracket()
        self.ladder()
        r = self.check()
        self.assertEqual(len(r['historical_candidates']),4)
        self.assertEqual(len(r['historical_candidates']['u0']['evidence']),2)
        self.assertEqual(r['finalist_count'],2)

    def test_duplicate_id_and_seats(self):
        s = self.ladder()
        for change in ({'id':'ladder1'},{'b':'p0'},{'b':'missing'},{'result':'unknown'}):
            old = s['series'][0].copy()
            s['series'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()
            s['series'][0] = old
        s['ratings_higher_better']['other'] = 9
        with self.assertRaises(ValueError):
            self.check()

    def test_window_and_stale_snapshot(self):
        s = self.ladder()
        s['series'][0]['date'] = '2025-07-05'
        self.assertTrue(self.check()['historical_candidates'])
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
        self.assertNotIn('u1',result['historical_candidates'])
        self.assertEqual(result['finalist_count'],1)
        ladder = self.ladder()
        ladder['ratings_higher_better']['p1'] = 11
        self.order(ladder,['p1','p0',*list(ladder['ratings_higher_better'])[2:]])
        for i in range(20):
            self.add(ladder,1,2+i%8)
        self.assertFalse(self.check()['historical_candidates']['u1']['finalist'])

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
        b['places']['p16'] = 3
        for i in range(4,16):
            b['places'][f'p{i}'] += 1
        self.assertEqual(set(self.check()['historical_candidates']),{'u0','u1'})
        b['places']['p17'] = 19
        with self.assertRaisesRegex(ValueError,'noncompetition'):
            self.check()

    def test_cli_fails_closed_duplicate_key(self):
        self.bracket()
        raw = ('{"training_rosters":[], '+json.dumps(self.data)[1:]).encode()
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
        self.data['training_rosters'] = {'b'*64:['p1','other']}
        with self.assertRaisesRegex(ValueError,'replay seats'):
            self.check()

    def test_no_driveby_inflation(self):
        s = self.ladder()
        for i in range(10,100):
            self.data['aliases'][f'p{i}'] = f'u{i}'
            s['ratings_higher_better'][f'p{i}'] = 0
            self.add(s,i%10,i)
        self.identity()
        self.order(s,list(s['ratings_higher_better']))
        r = self.check()
        self.assertEqual(r['active_fields'], {'ladder':10})
        self.assertEqual(list(r['historical_candidates']), ['u0'])

    def test_inactive_champion_does_not_promote_third(self):
        s = self.ladder(n=20)
        for i in range(5):
            self.add(s,1,2)
        self.assertEqual(set(self.check()['historical_candidates']), {'u0','u1'})
        s['ratings_higher_better']['p20'] = 21
        self.order(s,['p20',*list(s['ratings_higher_better'])[:-1]])
        r = self.check()
        self.assertEqual(r['active_fields'], {'ladder':20})
        self.assertEqual(list(r['historical_candidates']), ['u0'])
        self.assertEqual(r['historical_candidates']['u0']['evidence'][0]['worst_rank'], 2)

    def test_ladder_direction_and_record(self):
        s = self.ladder()
        for outcome in ('b','draw'):
            for row in s['series'][:20]:
                row['result'] = outcome
            self.assertEqual(self.check()['active_fields'], {'ladder':10})
            self.assertFalse(self.check()['historical_candidates'])
        for row in s['series'][:10]:
            row['result'] = 'a'
        for row in s['series'][10:20]:
            row['result'] = 'b'
        self.assertIn('u0',self.check()['historical_candidates'])
        s['series'][0]['result'] = 'b'
        self.assertFalse(self.check()['historical_candidates'])
        s['standings'] = s.pop('ratings_higher_better')
        with self.assertRaisesRegex(ValueError, 'ratings_higher_better'):
            self.check()

    def test_position_instead_of_rating_and_incomplete_order(self):
        s = self.ladder(n=20)
        board = list(s['ratings_higher_better'])
        old = s['snapshot_order']
        for order in (['p0']*20, board[:-1], list(reversed(board))):
            self.order(s,order)
            with self.assertRaisesRegex(ValueError,'snapshot coverage'):
                self.check()
            s['snapshot_order'] = old
        s['ratings_higher_better'] = {f'p{i}':i+1 for i in range(20)}
        with self.assertRaisesRegex(ValueError,'rating direction'):
            self.check()

    def test_account_exact_within_source(self):
        s = self.ladder()
        s['series'][0]['b'] = 'other'
        with self.assertRaisesRegex(ValueError,'exact ranked'):
            self.check()

    def test_pre_event_and_premature_review(self):
        b = self.bracket()
        b['series'][0]['date'] = '2025-07-05'
        with self.assertRaisesRegex(ValueError,'out of window or event'):
            self.check()
        b['series'][0]['date'] = b['starts']
        self.assertTrue(self.check()['historical_candidates'])
        l = self.ladder()
        l['reviewed'] = l['through']
        with self.assertRaisesRegex(ValueError,'stale or future'):
            self.check()

    def test_evidence_roles_disjoint(self):
        b, l = self.bracket(), self.ladder()
        for name, digest in [('method',b['rules']), ('rules',self.data['identity_review']),
                             ('method',b['log']), ('log',l['rules'])]:
            prev, l[name] = l[name], digest
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.check()
            l[name] = prev
        self.data['identity_review'] = self.data['exposure_review']
        with self.assertRaisesRegex(ValueError,'distinct identity'):
            self.check()

    def test_inventory_reject_unknown_incomplete_and_substitution(self):
        self.bracket()
        self.data['development'] = []
        with self.assertRaisesRegex(ValueError,'known development'):
            self.check()
        self.data['development'] = ['p28']
        with self.assertRaisesRegex(ValueError,'development inventory'):
            self.check()
        self.data['development'] = ['p29']
        self.inventory(['u29'], {'e'*64:['u1','@bot','u2','@bot']})
        with self.assertRaisesRegex(ValueError,'training inventory'):
            self.check()
        for seats in (['p1',None],['@bot','@bot'],['p1'],['p1','other'],['p1','@bot'],
                      ['p1','@bot','p2','p3'],['p1','@bot','p2','p3','p4'],['p0','@bot','p2','@bot']):
            self.data['training_rosters'] = {'e'*64:seats}
            with self.subTest(seats=seats), self.assertRaises(ValueError):
                self.check()
        self.data['training_rosters'] = {'e'*64:['other','@bot','p2','@bot']}
        r = self.check()
        self.assertEqual(set(r['historical_candidates']), {'u0','u3'})
        self.assertEqual(r['exposure'],dict(development_people=1,training_people=2,training_rosters=1,all_bot_replays=0,
                                            human_seats=2,bot_seats=2,excluded_people=3,absent_from_sources=1))

    def test_age_fails_closed_and_historical_flag(self):
        self.bracket()
        with patch('audit.datetime') as clock:
            clock.now.return_value = datetime(2026,1,1,tzinfo=timezone.utc)
            self.assertFalse(self.check(historical=False)['historical_only'])
            clock.now.assert_called_with(timezone.utc)
            clock.now.return_value = datetime(2026,1,2,tzinfo=timezone.utc)
            with self.assertRaisesRegex(ValueError,'stale freeze'):
                self.check(historical=False)
            self.assertEqual(self.check()['as_of_age_days'],1)
            self.assertTrue(self.check()['historical_only'])
            clock.now.return_value = datetime(2025,12,31,tzinfo=timezone.utc)
            with self.assertRaisesRegex(ValueError,'future'):
                self.check()

    def test_historical_cli(self):
        self.bracket()
        self.check()
        args = [sys.executable,'-B',Path(__file__).with_name('audit.py'),self.path,
                '--sha256',sha256(self.path.read_bytes()).hexdigest()]
        r = subprocess.run(args+['--historical'],capture_output=True,text=True,check=True)
        self.assertTrue(json.loads(r.stdout)['historical_only'])
        self.assertNotIn('candidates',json.loads(r.stdout))

    def test_redated_bracket(self):
        self.bracket()
        self.check()
        self.data['as_of'] = '2026-01-31'
        with patch('audit.datetime') as clock:
            clock.now.return_value = datetime(2026,1,31,tzinfo=timezone.utc)
            with self.assertRaisesRegex(ValueError,'identity review'):
                self.check(historical=False)
            self.identity()
            with self.assertRaisesRegex(ValueError,'stale exposure'):
                self.check(historical=False)
            self.inventory(['u29'],{},dict(as_of='2026-01-01',replay_players={},all_bot=[]))
            with self.assertRaisesRegex(ValueError,'stale training'):
                self.check(historical=False)
            self.inventory(['u29'],{})
            self.assertEqual(self.check(historical=False)['finalist_count'],2)

    def test_training_index(self):
        self.bracket()
        h, b = '1'*64, '2'*64
        index = dict(as_of=self.data['as_of'],replay_players={h:3,b:2},all_bot=[b])
        for roster in ({}, {h:['p0','@bot','p2']}, {h:['p0','p2'],b:['@bot','@bot']},
                       {h:['p0','@bot','p2'],b:['@bot','@bot'],'3'*64:['p4','p5']}):
            self.data['training_rosters'] = roster
            seats = {k:[self.data['aliases'].get(a,a) for a in v] for k,v in roster.items()}
            self.inventory(['u29'],seats,index)
            with self.assertRaisesRegex(ValueError,'index mismatch'):
                self.check()
        del self.data['training_rosters']['3'*64],seats['3'*64]
        self.inventory(['u29'],seats,index)
        r = self.check()
        self.assertEqual(r['exposure']['all_bot_replays'],1)
        index['all_bot'] = []
        self.inventory(['u29'],seats,index)
        with self.assertRaisesRegex(ValueError,'all-bot classification'):
            self.check()
        self.assertEqual(set(r['historical_candidates']),{'u1','u3'})

    def test_identity_binding(self):
        self.bracket()
        for alias,person in [('P0','x'),('x','U0'),('Bot','x'),('x','bot')]:
            self.data['aliases'][alias] = person
            with self.assertRaisesRegex(ValueError,'case-ambiguous'):
                self.check()
            del self.data['aliases'][alias]
        self.data['aliases']['other'] = 'u2'
        with self.assertRaisesRegex(ValueError,'identity review'):
            self.check()

    def test_order_binding(self):
        src = self.ladder()
        for patch in [dict(source='other'),dict(through='2025-12-30')]:
            self.order(src,list(src['ratings_higher_better']),**patch)
            with self.assertRaisesRegex(ValueError,'snapshot source or date'):
                self.check()

    def test_malformed_source(self):
        for src in ({}, None, {'kind':'ladder'}):
            self.data['sources'] = [src]
            with self.assertRaises(ValueError):
                self.check()


if __name__ == '__main__':
    unittest.main()

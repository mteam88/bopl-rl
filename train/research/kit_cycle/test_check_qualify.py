from collections import Counter
from hashlib import sha256
import json
import unittest

import qualify as q
import check_qualify as c


class Oracle(unittest.TestCase):
    def test_independent_reconstruction(self):
        excluded = {tuple(sorted(x[3:])) for x in q.o.rows({'name':'joint'})}
        schedule = {name:(f,p,r,rows) for name,f,p,r,rows in c.fixtures(excluded)}
        self.assertEqual(len(schedule),66)
        data,batches = {},[]
        rng = c.np.random.default_rng(802)
        for name,f,p,r,kw in q.scenarios():
            rows = [dict(x,seed_base=kw['seed_base']) for x in q.h.schedule(kw)]
            self.assertEqual(schedule.pop(name),(f,p,r,rows))
            for row in rows:
                outcome = str(rng.choice(['a','b','draw']))
                late = bool(rng.integers(2))
                row.update(b=r,outcome=outcome,ticks=10800 if late and outcome=='draw' else 6960 if late else 6959,
                           draw_kind=('timeout' if late else 'both-dead') if outcome=='draw' else None)
            data[f,p,r,kw['seed_base']] = rows
            batches.append((f,p,r,rows[::-1] if p=='joint' else rows))
        report = q.score(data)
        expected = c.reconstruct(batches[::-1])
        c.compare(report,expected)
        report['bow/counter']['specialist']['minus_pp']['ordinary'][1] += .01
        with self.assertRaises(AssertionError):
            c.compare(report,expected)
        batches[0][3][0]['seed'] += 5
        with self.assertRaises(AssertionError):
            c.reconstruct(batches)

    def test_raw_checks(self):
        rows = next(c.fixtures(set()))[-1]
        actual = [dict(x,a='A',b='B',outcome='a',ticks=5,draw_kind=None,
                       behavior=dict(decisions=2,free_a=2,latched_a=0,free_b=2,latched_b=0))
                  for x in rows]

        def check():
            raw = b''.join(json.dumps(x).encode()+b'\n' for x in actual)
            n = Counter(x['outcome'] for x in actual)
            rec = dict(games=248,pairs=124,delay_a=0,delay_b=0,wins=n['a'],losses=n['b'],
                       draws=n['draw'],sha256=sha256(raw).hexdigest())
            return c.validate(raw,rows,'A','B',rec)
        self.assertEqual(check(),actual)
        for key,value in [('ticks',4),('ticks',10800),('outcome','draw'),('seed',5),('b','A'),
                          ('a_kit',[14,16,12]),('side',0)]:
            old = actual[-1][key]
            actual[-1][key] = value
            with self.assertRaises(AssertionError):
                check()
            actual[-1][key] = old

    def test_rule(self):
        def record():
            return {p:dict(minus_pp={ref:[3.,2.] for ref in c.REFS}) for p in ('specialist','joint')}
        report = {k:record() for k in ('roll','roll/founder','roll/k2','roll/random')}
        self.assertEqual(c.nominate(report,'roll'),'specialist')
        report['roll/k2']['specialist']['minus_pp']['founder'][0] = 0.
        self.assertIsNone(c.nominate(report,'roll'))
        report['roll']['specialist']['minus_pp']['joint'][0] = 0.
        self.assertEqual(c.nominate(report,'roll'),'joint')
        report['roll']['joint']['minus_pp']['founder'][0] = 2.
        self.assertIsNone(c.nominate(report,'roll'))


if __name__=='__main__':
    unittest.main()

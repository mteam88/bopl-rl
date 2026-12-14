from collections import Counter,defaultdict
from itertools import permutations
import unittest
import qualify as q


class Qualification(unittest.TestCase):
    def test_tables(self):
        excluded = {tuple(sorted(x[3:])) for x in q.o.rows({'name':'roll'})}
        maps = defaultdict(list)
        counts = Counter()
        seeds = set()
        for name,t,m,v,kw in q.scenarios():
            if m!='founder':
                continue
            rows = q.h.schedule(kw)
            self.assertEqual(len(rows),248)
            for x in rows[::2]:
                self.assertNotIn(x['seed'],seeds)
                seeds.add(x['seed'])
                kit,other = x['kits'][:3],x['kits'][3:]
                if t=='other':
                    self.assertNotIn(sorted(kit),[sorted(z) for z,c in q.o.k.FILM])
                else:
                    maps[t,x['map']].append(tuple(kit))
                    counts[t,v,tuple(kit)] += 1
                if t!='other' and x['pair']<31:
                    self.assertEqual(other,q.o.k.FILM[q.TARGET.index(t)][1])
                else:
                    self.assertNotIn(tuple(sorted(other)),excluded)
        self.assertEqual(len(seeds),18*124)
        self.assertEqual(len(maps),248)
        for (t,m),kits in maps.items():
            self.assertEqual(set(kits),set(permutations(q.o.k.FILM[q.TARGET.index(t)][0])))
        self.assertEqual(len(counts),24)
        self.assertTrue(all(60<=n<=64 for n in counts.values()))

    def test_scoring(self):
        groups = {}
        for _,t,m,v,kw in q.scenarios():
            win = m=='roll'
            groups[t,m,v,kw['seed_base']] = [dict(x,b=v,ticks=4,outcome='a' if win else 'draw',
                draw_kind=None if win else 'both-dead') for x in q.h.schedule(kw)]
        score = q.score(groups)
        self.assertEqual(score['combined']['specialist']['minus_pp']['joint'],[25.,0.])
        self.assertEqual(score['roll/random']['specialist']['minus_pp']['ordinary'],[50.,0.])
        self.assertEqual(score['other']['ordinary']['games'],1488)
        next(iter(groups.values()))[0]['map'] = 999
        with self.assertRaises(ValueError):
            q.score(groups)


if __name__=='__main__':
    unittest.main()

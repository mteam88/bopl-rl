import unittest
import check_cross as c
import cross as s


class TestOracle(unittest.TestCase):
    def test_rebuild(self):
        tasks = []
        data = {}
        rng = c.np.random.default_rng(4546)
        for _,t,m,v,kw in s.scenarios():
            rows = s.h.schedule(kw)
            self.assertEqual([dict(x,seed_base=kw['seed_base']) for x in rows],list(c.generate(c.V.index(v),t)))
            for x in rows:
                x.update(b=v,outcome=str(rng.choice(['a','draw','b'])),ticks=int(rng.integers(1,10800)),draw_kind=None)
            tasks.append((v,t,m,rows))
            data[v,t,m] = rows
        score = s.score(data)
        c.compare(tasks,score)
        score['relative_swap_pp']['prior'][1] += .1
        with self.assertRaises(AssertionError):
            c.compare(tasks,score)


if __name__=='__main__':
    unittest.main()

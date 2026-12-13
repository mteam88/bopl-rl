"""Synthetic checks; run with the same environment and CPU pin as measure.py."""
import unittest


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global m, np
        import measure as m
        np = m.np

    @staticmethod
    def row(decision=(1,0,0)):
        return np.zeros(4836,'f'), np.ones(277,'B'), np.zeros(277,'f'), decision

    def test_actor(self):
        a,b = self.row(),self.row()
        b[0][4764:4812] = 1
        self.assertEqual(m.compare(a,b)['actor_fields'],0)
        b[0][4812] = 1
        d = m.compare(a,b)
        self.assertEqual((d['actor_fields'],d['critic_fields'],d['geometry_obs_max']),(1,48,1))

    def test_hold_not_packet(self):
        d = m.compare(self.row(),self.row((1,0,1)))
        self.assertTrue(d['decision'] and d['hold_draw'] and not d['packet'])

    def test_aim(self):
        d = m.compare(self.row(), self.row((255,0,0)))
        self.assertAlmostEqual(d['aim_flip_degrees'],360/255)
        neutral = m.compare(self.row(), self.row((0,0,0)))
        self.assertTrue(neutral['aim_neutral_flip'])
        self.assertNotIn('aim_flip_degrees',neutral)
        self.assertNotIn('aim_tv',m.compare(self.row(),self.row((1,1,0))))

    def test_mask(self):
        a,b = self.row(), self.row()
        a[1][8] = b[1][8] = 0
        b[2][8] = 1000
        d = m.compare(a,b)
        self.assertEqual((d['aim_max'],d['aim_tv'],d['aim_shared_uniform_gap']),(1000,0,0))
        with self.assertRaises(AssertionError):
            m.probabilities(a[2],np.zeros_like(a[1]))

    def test_coupling_is_not_tv(self):
        # TV = 1/8, but both interior cuts move by 1/8 without overlapping.
        p,q = [.25,.50,.25],[.375,.50,.125]
        self.assertEqual(m.shared_draw_gap(p,q),.25)
        self.assertEqual(m.shared_draw_gap(p,p),0.)
        self.assertEqual(m.shared_draw_gap([0.,1.],[1.,0.]),1.)

    def test_entity_reordering(self):
        a,b = self.row(),self.row()
        a[0][1116] = b[0][1116+48] = 1
        self.assertEqual(m.compare(a,b)['entity_permutation_floor'],0.)
        b[0][1116+48] = .75
        self.assertEqual(m.compare(a,b)['entity_permutation_floor'],.25)

    def test_control(self):
        a,b = self.row(),self.row()
        m.duplicate(a,b)
        b[0][0] = -0.
        with self.assertRaises(AssertionError):
            m.duplicate(a,b)
        with self.assertRaises(AssertionError):
            m.duplicate(a,self.row((1,0,1)))

    def test_warmup_boundary(self):
        players = [dict(agent=i==1, keyboard=False, abilities=[1,2,3], team=i, id=i+1) for i in range(2)]
        r = dict(failed=False, agent_index=1, warmup_ticks=240, ticks=1, level_ticks=241, seed=41,
                 players=players, replay_sha256='a', catalog_hash='b', source_hash='c', map=7, game_mode=0, stocks=0)
        meta = dict(players=players, ticks=241, sha256='a', catalog='b', source='c', level=7, mode=0, stocks=0)
        x = np.zeros((241,2),dtype=[('angle','B'),('buttons','H'),('delay','B')])
        x[240]['buttons'] = 1
        m.validate(r,meta,x)
        for field in x.dtype.names:
            for side in (0,1):
                bad = x.copy()
                bad[field][239,side] = 1
                with self.assertRaises(AssertionError):
                    m.validate(r,meta,bad)


if __name__ == '__main__':
    unittest.main()

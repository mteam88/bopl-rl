"""Synthetic checks; no game, checkpoint or archive dependencies."""
import unittest

from train.research.slot_projection.project import (BITS, JUMP, REQUEST, SINGLE, joint, measure, np, outcome,
                                                    project, project_uniform, s0_actor, s0_row, single_mask, slot_choice, target)

FULL = np.ones(16, bool)


class ProjectionTest(unittest.TestCase):
    def test_edit_touches_sixty_rows_and_equals_the_logit_gather(self):
        rng = np.random.default_rng(1)
        actor, y = rng.normal(size=(165, 7)), rng.normal(size=7)
        edited, changed = s0_actor(actor)
        self.assertEqual((len(changed), int((changed >= 144).sum()), int((changed >= 160).sum())), (60, 6, 0))
        for s in BITS:
            np.testing.assert_array_equal(edited[144+s], actor[158])
            np.testing.assert_array_equal(edited[144+s+1], actor[159])
            np.testing.assert_array_equal(edited[9*s:9*s+18], actor[126:144])
        np.testing.assert_array_equal(edited[[144, 145, 150, 158, 159]], actor[[144, 145, 150, 158, 159]])
        np.testing.assert_allclose(edited @ y, s0_row(actor @ y))

    def test_single_mask_follows_the_native_order(self):
        self.assertEqual(np.flatnonzero(single_mask(FULL)).tolist(), [0, 1, 2, 3, 4, 5, 8, 9])
        release = FULL & ((np.arange(16) & 4) == 0)        # Bow slot 2 must be released
        self.assertEqual(np.flatnonzero(single_mask(release)).tolist(), [0, 1, 2, 3, 8, 9])
        locked = np.zeros(16, bool)
        locked[14] = True                                  # a committed chord hold survives the flag
        np.testing.assert_array_equal(single_mask(locked), locked)

    def test_target_is_the_ready_first_slot(self):
        self.assertEqual(target(15, (4, 8)), 5)
        self.assertEqual(target(14, (2, 4, 8)), 2)
        self.assertEqual(target(12, (2,)), 4)              # covers no ready slot: lowest pressed, still a dud
        self.assertEqual(target(9, ()), 9)
        self.assertEqual(target(1, (2, 4, 8)), 1)

    def test_projection_preserves_request_jump_aim_and_slot(self):
        rng = np.random.default_rng(2)
        for _ in range(40):
            row = rng.normal(scale=4, size=165)
            ready = tuple(b for b in BITS if rng.random() < .6)
            b = joint(row, FULL)
            t = project(b, ready)
            self.assertFalse(t[~SINGLE].any())
            for cell in (REQUEST & JUMP, REQUEST & ~JUMP, ~REQUEST & JUMP, ~REQUEST & ~JUMP):
                np.testing.assert_allclose(t[cell].sum(0), b[cell].sum(0), atol=1e-12)
            np.testing.assert_allclose(outcome(t.sum(1), ready), outcome(b.sum(1), ready), atol=1e-12)
            m = measure(row, FULL, ready)[0]
            self.assertGreaterEqual(m['joint_kl'] + 1e-12, m['button_kl'])

    def test_s0_triples_the_donor_and_thins_by_readiness(self):
        row = np.zeros(165)
        row[144:160] = -50
        row[[144, 158]] = 0                                # B: idle or the ground all-slots chord, 50/50
        m = measure(row, FULL, (2,))[0]
        self.assertAlmostEqual(m['req_b'], .5, places=9)
        self.assertAlmostEqual(m['req_s'], .75, places=9)   # three copies of one logit
        self.assertAlmostEqual(m['req_logit_shift'], np.log(3), places=6)
        self.assertAlmostEqual(m['cast_b'], .5, places=9)   # the chord always reaches the one ready slot
        self.assertAlmostEqual(m['cast_s'], .25, places=9)  # a uniform single reaches it one time in three
        self.assertAlmostEqual(m['dud_s'], .5, places=9)
        self.assertAlmostEqual(m['aim_req_tv'], 0, places=9)
        m = measure(row, FULL, BITS)[0]
        self.assertAlmostEqual(m['slot_entropy_b'], 0, places=9)
        self.assertAlmostEqual(m['slot_entropy_s'], np.log(3), places=9)
        self.assertAlmostEqual(m['slot_lowest_b'], 1, places=9)
        self.assertAlmostEqual(m['mass_b_multi_ready'], .5, places=9)
        pairs = [(measure(row, FULL, BITS)[i], BITS) for i in (2, 3)]
        self.assertAlmostEqual(slot_choice(pairs[:1])['lowest_ready_share'], 1, places=9)
        self.assertAlmostEqual(slot_choice(pairs[1:])['lowest_ready_share'], 1/3, places=9)
        self.assertAlmostEqual(slot_choice(pairs[1:])['mean_entropy_nats'], np.log(3), places=9)

    def test_other_chords_are_dropped_and_their_aim_replaced(self):
        row = np.zeros(165)
        row[144:160] = -60
        row[144+12] = 0                                    # B always presses slots 2+3, never 14 or 15
        row[9*12] = 9                                      # its aim block prefers the neutral bin
        m = measure(row, FULL, BITS)[0]
        self.assertAlmostEqual(m['req_b'], 1, places=9)
        self.assertAlmostEqual(m['req_s'], .75, places=6)   # eight equal dead logits: six of them request
        self.assertGreater(m['aim_req_tv'], .9)
        self.assertGreater(m['aim_slot_tv'], .9)
        self.assertGreater(m['joint_kl'], 1)

    def test_uniform_target_only_differs_from_s0_by_unintended_drift(self):
        row = np.zeros(165)
        row[144:160] = -50
        row[[144, 158]] = 0
        m = measure(row, FULL, BITS)[0]                     # all ready: S0 is uniform too, but requests more
        self.assertAlmostEqual(m['uniform_button_tv'], .25, places=9)
        self.assertAlmostEqual(m['priority_vs_uniform_tv'], 1/3, places=9)
        u = project_uniform(joint(row, FULL), (2, 8), FULL)
        np.testing.assert_allclose(u.sum(1)[[0, 2, 4, 8]], [.5, .25, 0, .25], atol=1e-12)
        release = FULL & ((np.arange(16) & 8) == 0)
        row[144+14] = -50
        row[144+6] = 0                                      # slot 3 is ready but must be released: never chosen
        u = project_uniform(joint(row, release), (2, 8), release)
        np.testing.assert_allclose(u.sum(1)[[0, 2, 8]], [.5, .5, 0], atol=1e-12)

    def test_latched_decision_is_identical(self):
        mask = np.zeros(16, bool)
        mask[14] = True
        m = measure(np.random.default_rng(3).normal(size=165), mask, BITS)[0]
        self.assertEqual((m['joint_tv'], m['outcome_tv'], m['req_jump_tv']), (0., 0., 0.))


if __name__ == '__main__':
    unittest.main()

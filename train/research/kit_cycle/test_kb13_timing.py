"""Boundary and attribution tests for the exploratory timing split."""
import unittest

import numpy as np

from kb13_timing import classify, free_roll, initial_angles, silent_by_rival, FIELDS, audit

KIT = (16, 28, 14)


def opening(t=60, slot=0):
    rows = np.zeros((t+1, 24), np.int32)
    rows[:, 6:9] = KIT
    rows[:, 22] = 65535
    rows[t, 1] = 2 << slot
    rows[t, 9+slot] = rows[t, 12+slot] = 1
    return rows


class Timing(unittest.TestCase):
    def test_free_roll(self):
        x = opening(3)
        x[:, 9] = 1
        x[0, 6] = -1
        x[1, 22] = 1
        x[2, 9] = 0
        self.assertEqual(free_roll(x, KIT).tolist(), [False, False, False, True])

    def test_angle_wrap_and_neutral(self):
        rows = [([1, 0, 0], [255, 0, 0]), ([0, 0, 0], [1, 0, 0]),
                ([1, 0, 0], [2, 1, 0]), ([1, 0, 0], [2, 0, 1])]
        result = initial_angles(rows)
        self.assertEqual(result['same_buttons_hold'], 2)
        self.assertEqual(result['changed_angle_same_buttons_hold'], 2)
        self.assertEqual(result['both_directional_same_buttons_hold'], 1)
        self.assertEqual(result['directional_quartiles_deg'], [360/255]*3)
        self.assertIsNone(initial_angles(rows[1:])['directional_quartiles_deg'])

    def test_rivals(self):
        x = np.zeros((2, 2, 3, 124, len(FIELDS)), np.int64)
        key = 'no_request_ongoing'
        x[1, 0, audit.PILOTS.index('mixed'), ::2, FIELDS.index(key)] = 12
        result = silent_by_rival(x)
        self.assertEqual(result['dc']['mixed'][key]['random'], 0)
        row = result['r2']['mixed'][key]
        self.assertEqual((row['random'], row['counter']), (744, 0))
        mean, width = row['counter_minus_random_pp']
        self.assertEqual(mean, -50)
        self.assertAlmostEqual(width, 1.96*50/123**.5)

    def test_clock(self):
        for t in (0, 29, 30, 59, 60, 149):
            events = classify(opening(t), KIT)
            self.assertEqual(events['request_through120'], t < 30)
            self.assertEqual(events['activated_through120'], t < 30)
            self.assertEqual(events['request_through240'], t < 60)
            self.assertEqual(events['roll_before241'], t < 60)
            self.assertEqual(events['roll_from241'], t >= 60)
            self.assertEqual(events['roll_new'], 1)
            self.assertEqual(events['roll_only_ready'], 1)

    def test_transition(self):
        x = opening(slot=2)
        x[-2, 1] = 9
        self.assertEqual(classify(x, KIT)['platform_repeated'], 1)
        self.assertEqual(classify(x, KIT)['platform_locked'], 0)
        x[-1, 1] = 9
        x[-1, 22] = 1 << 9
        self.assertEqual(classify(x, KIT)['platform_locked'], 1)
        x[-2, 7] = -1
        self.assertEqual(classify(x, KIT)['platform_previous_unknown'], 1)
        x[-1, 1] = 1
        x[-1, 22] = 65535
        e = classify(x, KIT)
        self.assertEqual(e['platform_unpressed'], 1)
        self.assertEqual(e['platform_only_ready'], 0)

    def test_timers(self):
        x = opening(slot=1)
        x[-1, 9:12] = 1
        self.assertEqual(classify(x, KIT)['beam_others_unpressed'], 1)
        x[-1, 1] = 13
        self.assertEqual(classify(x, KIT)['beam_contest_first'], 1)
        x[-1, 1] = 15
        self.assertEqual(classify(x, KIT)['beam_contest_later'], 1)
        x[-1, 10] = 0
        self.assertEqual(classify(x, KIT)['beam_not_ready'], 1)

    def test_ambiguous_and_blank(self):
        x = opening()
        x[-1, 12] = 2
        self.assertEqual(classify(x, KIT)['multiple'], 1)
        x[-1, 6] = -1
        self.assertEqual(classify(x, KIT)['unknown'], 1)
        x[-1, 12] = 0
        x[29, 1] = 14
        self.assertEqual(classify(x, KIT)['none'], 1)
        self.assertEqual(classify(x, KIT)['request_through120'], 1)
        self.assertEqual(classify(x, KIT)['activated_through120'], 0)


if __name__ == '__main__':
    unittest.main()

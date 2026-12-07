import unittest

import numpy as np

from horizon_parkour.research.arrival_disturbance import ArrivalDisturbance


class ArrivalDisturbanceTest(unittest.TestCase):
    def test_scoped_reset_selects_only_future_obstacle_approaches(self):
        setup = ArrivalDisturbance(4, seed=11, probability=1., stages=[1, 4])
        setup.reset(np.ones(4, dtype=bool), np.array([0, 1, 3, 4]), depth=5)
        self.assertIn(setup.stage[0], (1, 4))
        np.testing.assert_array_equal(setup.stage[1:], [4, 4, -1])
        setup.reset(np.ones(4, dtype=bool), np.array([0, 0, 1, 1]), depth=4)
        np.testing.assert_array_equal(setup.stage, [1, 1, -1, -1])

    def test_reset_schedules_only_future_nonterminal_landings(self):
        setups = [ArrivalDisturbance(4, seed=27, probability=1.) for _ in range(2)]
        mask = np.array([True, True, True, False])
        for setup in setups:
            setup.reset(mask, np.array([0, 2, 4, 0]), depth=5)
        left, right = setups
        self.assertTrue(1 <= left.stage[0] < 5)
        self.assertTrue(3 <= left.stage[1] < 5)
        np.testing.assert_array_equal(left.stage[2:], [-1, -1])
        for attribute in ("stage", "delay", "axis", "value"):
            np.testing.assert_array_equal(getattr(left, attribute), getattr(right, attribute))
        scheduled = left.stage[1]
        left.reset(np.array([True, False, False, False]), np.array([4, 0, 0, 0]), depth=5)
        self.assertEqual(-1, left.stage[0])
        self.assertEqual(scheduled, left.stage[1])

    def test_apply_changes_only_scheduled_active_controls_for_two_ticks(self):
        setup = ArrivalDisturbance(2, seed=0, probability=1.)
        setup.stage[:] = [1, 1]
        setup.delay[:] = [1, 0]
        setup.axis[:] = [5, 3]
        setup.value[:] = [6, 0]
        actions = np.array([[1, 0, 0, 1, 0, 3, 0], [1, 0, 0, 1, 0, 3, 0]])
        active = np.array([True, False])
        passed = np.array([1, 1])
        for yaw in (3, 6, 6, 3):
            executed = setup.apply(actions, active, passed)
            self.assertEqual(yaw, executed[0, 5])
            self.assertEqual(3, actions[0, 5])
            np.testing.assert_array_equal(executed[1], actions[1])
            setup.advance(active, np.array([False, False]))
        self.assertEqual(2, setup.changed_ticks)
        self.assertIs(type(setup.changed_ticks), int)
        np.testing.assert_array_equal(setup.age, [4, 0])
        setup.advance(active, np.array([True, False]))
        np.testing.assert_array_equal(setup.age, [0, 0])


if __name__ == "__main__":
    unittest.main()

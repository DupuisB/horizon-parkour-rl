import json
import os
import unittest

import numpy as np

from horizon_parkour import Resources
from horizon_parkour.research.route_policy import RoutePolicyBatch, support_topology


NEUTRAL = np.array([[0, 0, 0, 0, 0, 3, 0]])
JUMP = np.array([[0, 0, 1, 0, 0, 3, 0]])
BEAM = [(-4, 63, z) for z in (-4, -3, -2)]
ELBOW = [(-4, 63, -4), (-4, 63, -3), (-3, 63, -3), (-3, 63, -2)]
LANDING = [(-4, 63, 2), (-4, 63, 3), (-3, 63, 2)]
GOAL = (-1, 63, 6)


def course(*, pad=BEAM, spawn=(-3.5, 64., -2.5), angle=0):
    def block_transform(position):
        x, y, z = position
        if angle == 90:
            x, z = -z - 1, x
        if angle == "mirror":
            x = -x - 1
        return dict(zip("xyz", (x, y, z), strict=True))

    x, y, z = spawn
    if angle == 90:
        x, z = -z, x
    if angle == "mirror":
        x = -x
    return json.dumps({
        "id": "route-clearance", "format_version": 1,
        "spawn": {"position": [x, y, z], "yaw": 90 if angle == 90 else 0, "pitch": 0},
        "blocks": [{"position": block_transform(point), "id": "minecraft:stone"}
                   for point in [*pad, *LANDING, GOAL]],
        "route": {"version": 1, "targets": [block_transform(LANDING[0])]},
        "goal": {"min": block_transform(GOAL), "max": block_transform(GOAL)},
    })


class SupportTopologyTest(unittest.TestCase):
    def test_beam_elbow_and_blocked_support_are_distinct(self):
        beam = BEAM
        elbow = [(x + 10, y, z) for x, y, z in ELBOW]
        covered = [(-5, 63, -4), (-5, 64, -4)]
        diagonal = [(-3, 63, -1)]
        raised_neighbor = [(-3, 64, -3)]
        shapes = support_topology([*beam, *elbow, *covered, *diagonal, *raised_neighbor])
        self.assertEqual({shapes[point] for point in beam}, {(True, False)})
        self.assertEqual({shapes[point] for point in elbow}, {(False, True)})
        for point in [*covered, *diagonal, *raised_neighbor]:
            self.assertNotIn(point, shapes)


class ClearanceRouteLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batch(self, definition, layout="clearance_3d_route", slots=1):
        batch = RoutePolicyBatch(definition, slots, layout=layout, resources=self.resources,
                                 variable_holds=False, hop_ticks=80, fall_below_y=60.)
        self.addCleanup(batch.close)
        return batch

    def test_native_prefix_transition_and_airborne_topology(self):
        definition = course()
        base = self.batch(definition, "clearance_3d", slots=2)
        transition = self.batch(definition, "transition", slots=2)
        route = self.batch(definition, slots=2)
        active = np.array([True, False])
        old, _ = base.reset(seed=7, mask=active)
        legacy_transition, _ = transition.reset(seed=7, mask=active)
        obs, _ = route.reset(seed=7, mask=active)
        np.testing.assert_array_equal(obs[:, :89], old)
        np.testing.assert_array_equal(obs[:, 89:101], legacy_transition[:, 44:])
        np.testing.assert_array_equal(obs[:, 101:], 0)
        np.testing.assert_allclose(obs[0, 89:101], [.5, 0., 2 / 3, 1., 1., 1., 1., 1., 1., 1., 0., 0.])

        batches = (base, transition, route)
        for batch in batches:
            batch.reset(seed=7)
        neutral = np.concatenate((NEUTRAL, NEUTRAL))
        controls = (neutral, neutral, np.concatenate((JUMP, NEUTRAL)))
        for control, topology in zip(controls, ([0, 0], [1, 0], [0, 0]), strict=True):
            old, legacy_transition, obs = [batch.step(control, active=active)[0] for batch in batches]
            np.testing.assert_array_equal(obs[:, :89], old)
            np.testing.assert_array_equal(obs[:, 89:101], legacy_transition[:, 44:])
            np.testing.assert_array_equal(obs[0, 101:], topology)
            np.testing.assert_array_equal(obs[1, 101:], 0)
            self.assertTrue(route.observation_space.contains(obs))

        route.passed[:] = route.platform_count
        final_target = route._transition(np.zeros(2, np.float32))
        np.testing.assert_array_equal(final_target[:, :4], 0)

    def test_native_support_uses_overlapping_feet_at_a_negative_cell_edge(self):
        edge = self.batch(course(spawn=(-4.15, 64., -2.5)))
        off_edge = self.batch(course(spawn=(-4.35, 64., -2.5)))
        elbow = self.batch(course(pad=ELBOW, spawn=(-2.5, 64., -2.5)))
        for batch in (edge, off_edge, elbow):
            batch.reset(seed=13)
            batch.step(NEUTRAL)
        row, *_, info = edge.step(NEUTRAL)
        self.assertEqual(int(np.floor(info["position"][0, 0])), -5)
        self.assertTrue(info["supported"][0])
        np.testing.assert_array_equal(row[0, 101:], [1, 0])
        row, *_, info = off_edge.step(NEUTRAL)
        self.assertFalse(info["supported"][0])
        np.testing.assert_array_equal(row[0, 101:], [0, 0])
        row, *_ = elbow.step(NEUTRAL)
        np.testing.assert_array_equal(row[0, 101:], [0, 1])

    def test_native_rotation_and_reflection_preserve_route_features(self):
        rows = []
        for angle in (0, 90, "mirror"):
            batch = self.batch(course(angle=angle))
            batch.reset(seed=31)
            batch.step(NEUTRAL)
            rows.append(batch.step(NEUTRAL)[0][0, 89:])
        baseline, rotated, reflected = rows
        np.testing.assert_allclose(rotated, baseline, atol=1e-6)
        expected = baseline.copy()
        expected[0] *= -1
        expected[[5, 7, 9, 11]] = baseline[[7, 5, 11, 9]]
        np.testing.assert_allclose(reflected, expected, atol=1e-6)

    def test_indexed_transition_matches_legacy_across_headings_and_landing_edges(self):
        definition = json.loads(course())
        # The final footprint has an integer X center and a half-integer Z center.
        second_goal_block = {"x": 0, "y": 63, "z": 6}
        definition["goal"]["max"] = second_goal_block
        definition["blocks"].append({"position": second_goal_block, "id": "minecraft:cobblestone"})
        definition = json.dumps(definition)
        length = 8
        original = self.batch(definition, "transition", slots=length)
        route = self.batch(definition, slots=length)
        heading = np.array([-180., -90., -45., -6., 0., 45., 90., 179.], np.float32)
        for stage in range(route.stage_count):
            original.passed[:] = route.passed[:] = stage
            np.testing.assert_array_equal(route._transition(heading), original._transition(heading))


if __name__ == "__main__":
    unittest.main()

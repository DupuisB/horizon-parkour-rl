import importlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

courses = importlib.import_module("v3_campaign_courses")


class ScaledCourseTests(unittest.TestCase):
    def sample(self, split, family, index):
        for attempt in range(30):
            seed = (courses.NAMESPACES[split], courses.COURSE_FAMILIES.index(family), index, attempt)
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            sampled = courses.construct(split, family, index, rng)
            if sampled is not None:
                return sampled
        self.fail(f"no structurally valid template for {split}/{family}/{index}")

    def test_split_sources_are_disjoint_and_neo_sides_share_template_groups(self):
        split_sources = {}
        for split in courses.NAMESPACES:
            split_sources[split] = set()
            for index in range(12):
                slots = {family: self.sample(split, family, index) for family in courses.COURSE_FAMILIES}
                self.assertEqual(slots["neo_left"][2], slots["neo_right"][2])
                split_sources[split].update(sample[2] for sample in slots.values())
            self.assertEqual(len(split_sources[split]), 12 * 6)
        self.assertFalse(split_sources["train"] & split_sources["dev"])
        self.assertNotIn("final", courses.NAMESPACES)

    def test_witness_blueprints_cover_long_courses_and_multiple_obstacles(self):
        lengths = set()
        for family in courses.COURSE_FAMILIES:
            for index in range(18):
                course, waypoints, _, length, challenge = self.sample("train", family, index)
                blocks = {courses.cell(row["position"]) for row in course["blocks"]}
                self.assertEqual(len(waypoints), length + 1)
                self.assertEqual([courses.cell(row) for row in course["route"]["targets"]],
                                 [pad[0] for pad in waypoints[1:-1]])
                self.assertEqual(courses.cell(course["goal"]["min"]), waypoints[-1][0])
                self.assertTrue(all(point in blocks for pad in waypoints for point in pad))
                sequence = courses.challenge_sequence(challenge)
                self.assertEqual(len(sequence), {"ordinary": 0, "low_ceiling": 2, "connected_strange": 3,
                                                 "wall_wrap": 2 if index % 4 == 2 else 1}.get(family, 1))
                for entry in sequence:
                    self.assertEqual(tuple(entry["takeoff"]), waypoints[entry["jump"] - 1][-1])
                    self.assertEqual(tuple(entry["landing"]), waypoints[entry["jump"]][0])
                    self.assertTrue(all(tuple(point) in blocks for point in entry["obstacle"]))
                if family == "ordinary":
                    lengths.add(length)
                else:
                    self.assertIn(length, range(6, 13))
        self.assertEqual(lengths, set(range(6, 15)))

    def test_development_contains_opening_walls_beam_roofs_and_four_neo_entries(self):
        wall = self.sample("dev", "wall_wrap", 0)[-1]
        self.assertEqual(wall["jump"], 1)
        lateral_axis = wall["side_axis"]
        forward_axis = wall["forward_axis"]
        x, _, z = wall["takeoff_pad"][0]
        self.assertTrue(any((bx - x) * lateral_axis[0] + (bz - z) * lateral_axis[1] == -1
                            and (bx - x) * forward_axis[0] + (bz - z) * forward_axis[1] == 0
                            for bx, _, bz in wall["obstacle"]))
        for index in range(4):
            beam = self.sample("dev", "beam_takeoff", index)[-1]
            self.assertGreaterEqual(len(beam["takeoff_pad"]), 4)
            self.assertIn([beam["takeoff"][0], beam["takeoff"][1] + 4, beam["takeoff"][2]], beam["obstacle"])
        entries = []
        for index in range(4, 8):
            _, waypoints, _, _, neo = self.sample("train", "neo_left", index)
            departure = waypoints[neo["jump"] - 2][-1]
            arrival = waypoints[neo["jump"] - 1][0]
            dx, dy, dz = (end - start for start, end in zip(departure, arrival, strict=True))
            side_x, side_z = neo["side_axis"]
            entries.append((dx * side_x + dz * side_z, dy))
        self.assertEqual(entries, [(1, 0), (0, 0), (-1, -1), (1, 1)])

    def test_canonical_geometry_groups_all_horizontal_symmetries_and_palette(self):
        original = self.sample("train", "neo_left", 3)[0]
        counterpart = json.loads(json.dumps(original))
        for block in counterpart["blocks"]:
            x, y, z = courses.cell(block["position"])
            block["position"] = courses.point((-z + 20, y - 3, -x + 10))
            block["id"] = courses.COBBLESTONE
        self.assertEqual(courses.canonical_geometry(json.dumps(original).encode()),
                         courses.canonical_geometry(json.dumps(counterpart).encode()))

    def test_supplement_keeps_disjoint_provenance_and_adds_turns(self):
        for family in courses.COURSE_FAMILIES:
            past = {self.sample("train", family, index)[2] for index in range(4)}
            first = courses.QUOTAS["train"][family]
            axes = set()
            for index in range(first, first + 4):
                _, waypoints, source, _, challenge = self.sample("train", family, index)
                self.assertNotIn(source, past)
                displacements = [(following[0][0] - previous[-1][0], following[0][2] - previous[-1][2])
                                 for previous, following in zip(waypoints, waypoints[1:])]
                axes.update(abs(dx) > abs(dz) for dx, dz in displacements if abs(dx) != abs(dz))
                if family == "beam_takeoff":
                    x, y, z = challenge["takeoff"]
                    self.assertIn([x, y + 4, z], challenge["obstacle"])
                elif family == "wall_wrap":
                    self.assertEqual(challenge["jump"], 1)
                    self.assertGreaterEqual(len(challenge["obstacle"]), 16)
            self.assertEqual(axes, {False, True}, family)
        connected_sources = [self.sample("train", "connected_strange",
                                         courses.QUOTAS["train"]["connected_strange"] + index)[-1]
                             for index in range(4)]
        annotated = [{entry["family"] for entry in courses.challenge_sequence(challenge)}
                     for challenge in connected_sources]
        self.assertTrue(any(family.startswith("neo_") for names in annotated for family in names))
        self.assertTrue(any("beam_takeoff" in names for names in annotated))

    def test_turning_layout_rejects_a_goal_obstructed_by_an_earlier_platform(self):
        family = "wall_wrap"
        index = 311
        seed = (courses.NAMESPACES["train"], courses.COURSE_FAMILIES.index(family), index, 0)
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        self.assertIsNone(courses.construct("train", family, index, rng))
        course, _, _, _, _ = self.sample("train", family, index)
        self.assertEqual(course["id"], "v3-train-wall-wrap-0312-j12")


if __name__ == "__main__":
    unittest.main()

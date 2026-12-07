import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from v3_campaign_courses import COURSE_FAMILIES, NAMESPACES, cell, construct, point, rotate_cell
from v3_campaign_obstacle_drills import canonical_geometry, crop, eligible


def blueprint(family, index):
    for attempt in range(25):
        rng = np.random.default_rng(np.random.SeedSequence((NAMESPACES["train"],
                                                            COURSE_FAMILIES.index(family), index, attempt)))
        sampled = construct("train", family, index, rng)
        if sampled is not None:
            course, pads, source, length, challenge = sampled
            return course, {"id": course["id"], "source_template": source, "jump_count": length,
                            "solver_waypoints": pads, "challenge": challenge}
    raise ValueError(f"no structurally valid test parent for {family}/{index}")


class ObstacleDrillTests(unittest.TestCase):
    def test_short_courses_rebase_the_critical_jump_and_keep_parent_group(self):
        course, parent = blueprint("neo_left", 0)
        plans = list(eligible(parent))
        self.assertEqual({plan["placement"] for plan in plans}, {"opening", "interior"})
        for plan in plans:
            child, pads, source, length, feature = crop(parent, course, plan)
            with self.subTest(placement=plan["placement"]):
                interior = plan["placement"] == "interior"
                self.assertEqual(length, 3 if interior else 2)
                self.assertEqual(feature["jump"], 2 if interior else 1)
                self.assertEqual(source, parent["source_template"])
                self.assertTrue(child["id"].startswith("v3-drill-"))
                self.assertEqual(len(child["route"]["targets"]), length - 1)
                self.assertEqual(cell(child["goal"]["min"]), pads[-1][0])
                self.assertEqual(set(map(tuple, feature["obstacle"])) | {block for pad in pads for block in pad},
                                 {cell(block["position"]) for block in child["blocks"]})

    def test_straight_neo_arrival_cannot_enter_the_interior_flank_group(self):
        _, parent = blueprint("neo_left", 5)
        self.assertEqual([plan["placement"] for plan in eligible(parent)], ["opening"])

    def test_neighboring_annotation_prevents_a_multi_obstacle_drill(self):
        course, parent = blueprint("connected_strange", 0)
        self.assertNotIn("connected_strange", {plan["family"] for plan in eligible(parent)})
        forged = {"parent_id": parent["id"], "source_jump": parent["challenge"]["jump"],
                  "family": "connected_strange", "placement": "opening", "entry_lateral_blocks": None}
        with self.assertRaisesRegex(ValueError, "ineligible obstacle crop"):
            crop(parent, course, forged)

    def test_rotated_parent_produces_the_same_canonical_child_and_source_group(self):
        course, parent = blueprint("neo_left", 0)
        plan = next(iter(eligible(parent)))
        child, _, source, _, _ = crop(parent, course, plan)
        turned_course = json.loads(json.dumps(course))
        turned_parent = json.loads(json.dumps(parent))
        for block in turned_course["blocks"]:
            block["position"] = point(rotate_cell(cell(block["position"]), 1))
        turned_parent["solver_waypoints"] = [[rotate_cell(block, 1) for block in pad]
                                             for pad in turned_parent["solver_waypoints"]]
        feature = turned_parent["challenge"]
        for field in ("takeoff_pad", "obstacle"):
            feature[field] = [rotate_cell(block, 1) for block in feature[field]]
        for field in ("takeoff", "landing"):
            feature[field] = rotate_cell(feature[field], 1)
        for field in ("forward_axis", "side_axis"):
            x, z = feature[field]
            feature[field] = [-z, x]
        turned, _, turned_source, _, _ = crop(turned_parent, turned_course, plan)
        self.assertEqual(source, turned_source)
        self.assertEqual(canonical_geometry(json.dumps(child)), canonical_geometry(json.dumps(turned)))


if __name__ == "__main__":
    unittest.main()

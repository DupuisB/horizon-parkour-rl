"""Frozen positive and adversarial examples for the diverse course publication oracle."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

from horizon_parkour import Resources


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from parkour_course_oracle import Rejected, assess, course_schema, coverage, require_coverage  # noqa: E402
from parkour_probe_cases import AXES, Obstacle, course_json, specimens  # noqa: E402


class ParkourOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        cls.cases = {case.name: case for case in specimens()}
        table = json.loads((ROOT / "research/data/parkour_feasibility_v1.json").read_text(encoding="utf-8"))
        cls.actions = {entry["case"]: entry["witness"]["actions"] for entry in table["cells"] if "witness" in entry}

    def certify(self, name, *, plan=None, actions=None):
        plan = plan or self.cases[name]
        return assess(course_json(plan), plan, self.actions[name] if actions is None else actions, self.resources)

    def test_rust_schema_rejects_duplicates_bounds_spawn_and_route(self):
        source = course_json(self.cases["tiered-switchback-x0"])
        for alteration in ("duplicate", "bounds", "spawn", "route", "goal", "palette"):
            with self.subTest(alteration=alteration):
                broken = deepcopy(source)
                if alteration == "duplicate":
                    broken["blocks"].append(broken["blocks"][0])
                elif alteration == "bounds":
                    broken["blocks"][0]["position"]["x"] = 30_000_000
                elif alteration == "spawn":
                    broken["spawn"]["position"][1] -= 1
                elif alteration == "route":
                    broken["route"]["targets"].append(broken["route"]["targets"][0])
                elif alteration == "goal":
                    broken["goal"]["max"]["z"] += 2
                else:
                    broken["blocks"][0]["id"] = "minecraft:oak_slab"
                with self.assertRaisesRegex(Rejected, "schema"):
                    course_schema(broken, self.resources)

    def test_native_replay_and_geometry_check_all_mechanic_classes(self):
        names = ("2bc-beam-z2-dyp0", "2bc-landing-z2-dyp1", "3bc-landing-z2-dyp0", "neo-1-straight", "neo-2-diagonal",
                 "neo-3-drop-offset", "neo-1-3bc", "2bc-beam-corridor", "doorway-straight", "doorway-diagonal",
                 "back-walled-pad", "backstop-wall", "flanking-wall", "blind-landing")
        for name in names:
            with self.subTest(name=name):
                receipt = self.certify(name)
                self.assertEqual(receipt.constrained, 2 if name in ("2bc-beam-corridor", "neo-1-3bc") else 1)

    def test_switchback_cannot_skip_and_stacked_elevation_can_separate_it(self):
        with self.assertRaisesRegex(Rejected, "shortcut"):
            self.certify("switchback-180")
        self.assertIn("switchback", self.certify("tiered-switchback-x0").buckets["turn_rhythm"])

    def test_full_control_screen_catches_edge_contact_on_fast_to_stop(self):
        # The bounded fast controller missed this 26-tick, toe-first bypass in batch-v1 slot 33.
        with self.assertRaisesRegex(Rejected, "shortcut.*Horizon reached"):
            self.certify("fast-to-stop")

    def test_independent_evaluator_rejects_a_decorative_roof_and_post(self):
        for baseline, kind in (("3bc-beam-z2-dyp0", "3bc-beam"), ("neo-1-straight", "neo-1-straight")):
            case = self.cases[baseline]
            moved = tuple((x + 8, y, z) for x, y, z in case.obstacles[0][0].cells)
            fake = replace(case, obstacles=((Obstacle(kind, moved),),))
            open_name = "gap-1x0-dyp0-1x3" if kind.startswith("3bc") else "gap-2x0-dy-1-1x3"
            fake = replace(fake, pads=self.cases[open_name].pads, yaw=self.cases[open_name].yaw)
            with self.subTest(kind=kind), self.assertRaisesRegex(Rejected, "must-matter"):
                self.certify(baseline, plan=fake, actions=self.actions[open_name])

    def test_a_corridor_without_opposing_walls_and_a_sealed_door_fail(self):
        case = self.cases["corridor"]
        one_wall = tuple(p for p in case.obstacles[0][0].cells if p[0] < 0)
        with self.assertRaisesRegex(Rejected, "must-matter"):
            self.certify(case.name, plan=replace(case, obstacles=((Obstacle("corridor", one_wall),),)))
        door = self.cases["doorway-straight"]
        sealed = door.obstacles[0][0].cells + ((0, 64, 1), (0, 65, 1))
        with self.assertRaisesRegex(Rejected, "replay"):
            self.certify(door.name, plan=replace(door, obstacles=((Obstacle("doorway-straight", sealed),),)))

    def test_coverage_requires_all_seven_axes_and_both_scales(self):
        receipts = [self.certify("gap-1x0-dyp0-1x3")]
        self.assertEqual(tuple(coverage(receipts)), AXES)
        with self.assertRaisesRegex(Rejected, "coverage"):
            require_coverage(receipts * 100)

    def test_clutter_rejects_reachable_stepping_stones(self):
        case = self.cases["gap-1x0-dyp0-1x3"]
        with self.assertRaisesRegex(Rejected, "clutter"):
            self.certify(case.name, plan=replace(case, clutter=((1, 63, 1),)))
        clean = replace(case, clutter=((2, 57, 1),), mixed=True)
        self.assertEqual(self.certify(case.name, plan=clean).buckets["clutter_palette"], {"safe-clutter", "mixed-palette"})


if __name__ == "__main__":
    unittest.main()

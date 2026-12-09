"""Regressions for the initial V2 batch's independently reproduced shortcuts."""

import json
from pathlib import Path
import sys
import unittest

from horizon_parkour import Resources


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from diverse_parkour_v2 import TUNNEL_TWO, recipes  # noqa: E402
from diverse_v2_oracle import certify, publication_shortcuts, studio_bounds  # noqa: E402
from parkour_course_oracle import Rejected  # noqa: E402
from parkour_feasibility import HARD_TABLE  # noqa: E402
from parkour_probe_cases import course_json, hard_followup, point  # noqa: E402


class V2PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        cls.bank = recipes()

    def test_narrow_roof_cannot_earn_a_three_gap_2bc_quota(self):
        plan = next(case for case in hard_followup() if case.name == TUNNEL_TWO)
        table = json.loads(HARD_TABLE.read_text(encoding="utf-8"))
        actions = next(row["witness"]["actions"] for row in table["cells"] if row["case"] == TUNNEL_TWO)
        course = course_json(plan)
        receipt = certify(course, plan, actions, self.resources)
        with self.assertRaisesRegex(Rejected, "roof-bypass"):
            publication_shortcuts(course, plan, actions, receipt, self.resources)
        covered = self.bank[TUNNEL_TWO]
        course = course_json(covered.plan)
        receipt = certify(course, covered.plan, covered.actions, self.resources)
        publication_shortcuts(course, covered.plan, covered.actions, receipt, self.resources)

    def test_witnessed_jump_through_a_walkable_doorway_is_rejected(self):
        door = self.bank["doorway-straight"]
        course = course_json(door.plan)
        receipt = certify(course, door.plan, door.actions, self.resources)
        with self.assertRaisesRegex(Rejected, "walking-bridge"):
            publication_shortcuts(course, door.plan, door.actions, receipt, self.resources)

    def test_studio_rejects_too_many_blocks_inside_a_valid_bounding_box(self):
        cells = [(x, y, z) for y in range(3) for x in range(64) for z in range(64)]
        blocks = [{"position": point(cell)} for cell in cells[:8_193]]
        self.assertEqual(studio_bounds({"blocks": blocks[:-1]}), (64, 2, 64))
        with self.assertRaisesRegex(Rejected, "8,192"):
            studio_bounds({"blocks": blocks})

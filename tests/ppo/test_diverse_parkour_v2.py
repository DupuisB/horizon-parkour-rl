"""Freeze the V2 publication requirements and replay certified batch files when supplied."""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest

from horizon_parkour import Resources


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from diverse_parkour_generator import restore_plan, rotate_actions, transform  # noqa: E402
from diverse_v2_oracle import (  # noqa: E402
    ALIGNED_QUOTAS, HARD_QUOTAS, V2Receipt, certify, require_density, require_quotas, sparse_shortcut_cuts, studio_bounds,
)
from parkour_course_oracle import Receipt, Rejected, assess  # noqa: E402
from parkour_native_search import search_stage  # noqa: E402
from parkour_probe_cases import STONE, Obstacle, Specimen, course_json, hard_followup, point  # noqa: E402


class DiverseV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        cls.cases = {case.name: case for case in hard_followup()}
        table = json.loads((ROOT / "research/data/parkour_feasibility_v2.json").read_text(encoding="utf-8"))
        cls.actions = {row["case"]: row["witness"]["actions"] for row in table["cells"] if "witness" in row}

    def test_hard_geometry_and_native_quota_receipts(self):
        names = ("hard-4x0-dyp0-r4", "hard-3x0-dyp1-r2", "hard-4x1-dyp0-corner1",
                 "hard-2bc-tunnel-z4-dy-2", "hard-3bc-tunnel-z4-dyp0")
        for name, label in zip(names, HARD_QUOTAS, strict=True):
            with self.subTest(name=name):
                plan = self.cases[name]
                receipt = certify(course_json(plan), plan, self.actions[name], self.resources)
                self.assertIn(label, receipt.mechanics[0])
                self.assertEqual(len(receipt.native.jumps), 1)

    def test_transformed_aligned_neos_and_false_level_label(self):
        names = ("neo-1-aligned-dyp0-r2", "neo-2-aligned-dyp0-r2", "neo-3-aligned-dy-2-r3-corner1")
        for name, label in zip(names, ALIGNED_QUOTAS, strict=True):
            for turn, mirror in ((0, False), (1, True), (2, False), (3, True)):
                with self.subTest(name=name, turn=turn, mirror=mirror):
                    plan = transform(self.cases[name], turn, mirror, (-12, 2, 17))
                    actions = rotate_actions(self.actions[name], mirror)
                    receipt = certify(course_json(plan), plan, actions, self.resources)
                    self.assertEqual(receipt.mechanics, ((label,),))
                    post = plan.obstacles[0][0]
                    if name.startswith("neo-3"):
                        mislabeled = replace(plan, obstacles=((Obstacle("neo-3-aligned-dyp0", post.cells, post.side),),))
                        with self.assertRaisesRegex(Rejected, "aligned-neo"):
                            certify(course_json(mislabeled), mislabeled, actions, self.resources)
                    else:
                        removed = {**course_json(plan), "blocks": [
                            b for b in course_json(plan)["blocks"] if b["position"] not in [point(p) for p in post.cells]
                        ]}
                        with self.assertRaisesRegex(Rejected, "layout"):
                            certify(removed, plan, actions, self.resources)

    def test_dense_courses_require_distinct_stages_in_each_third(self):
        valid = (("4+0",), (), (), ("3bc-gap3",), (), (), ("3+1",), ())
        require_density(valid)
        for invalid in (
            (("4+0", "3+1", "corridor"), *[()] * 7),
            (("4+0",), ("corridor",), ("3+1",), (), (), (), (), ()),
            tuple(("4+0",) if stage in (0, 3, 6) else () for stage in range(8)),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(Rejected, "density"):
                require_density(invalid)

    def test_one_and_two_unmarked_elevation_cuts_and_indirect_bypass(self):
        plan = Specimen("sparse-test", "gap_elevation", "rise",
                        (((0, 63, 0),), ((0, 63, 3),), ((1, 64, 6),), ((0, 65, 9),), ((0, 66, 12),)),
                        ((), (), (), ()))
        for omitted in ((2,), (2, 3)):
            with self.subTest(omitted=omitted):
                course = course_json(plan)
                course["route"]["targets"] = [point(pad[0]) for i, pad in enumerate(plan.pads[1:-1], 1) if i not in omitted]
                actions = []
                for source, target in zip(plan.pads, plan.pads[1:]):
                    found = search_stage(course, source, target[0], actions, self.resources, fast=True)
                    self.assertTrue(found)
                    actions.extend(found[0])
                self.assertEqual(len(assess(course, plan, actions, self.resources, omitted=omitted).jumps), 4)
                cuts = sparse_shortcut_cuts(course, plan, omitted)
                self.assertEqual(tuple(cut.pad for cut in cuts), omitted)
                self.assertEqual(cuts[0].previous_landmark, 1)
                alternate = {"position": point((2, 64, 7)), "id": STONE}
                unsafe = {**course, "blocks": [*course["blocks"], alternate]}
                with self.assertRaisesRegex(Rejected, "sparse-shortcut.*bridge"):
                    sparse_shortcut_cuts(unsafe, plan, omitted)
                with self.assertRaisesRegex(Rejected, "layout"):
                    assess(course_json(plan), plan, actions, self.resources, omitted=omitted)

    def test_batch_quotas_count_courses_not_repeated_stages(self):
        native = Receipt((), 0, 0, {})
        all_labels = (*HARD_QUOTAS, *ALIGNED_QUOTAS)
        repeat = V2Receipt(native, (all_labels,) * 8, (), (1, 1, 1))
        self.assertRaisesRegex(Rejected, "coverage.*4\\+0", require_quotas, [repeat])

    def test_studio_axis_and_volume_are_inclusive(self):
        course = {"blocks": [{"position": point(p)} for p in ((-1, 0, 0), (62, 15, 15))]}
        self.assertEqual(studio_bounds(course), (64, 16, 16))
        for cell in ((63, 0, 0), (62, 16, 15)):
            with self.assertRaisesRegex(Rejected, "studio-bounds"):
                studio_bounds({"blocks": [*course["blocks"], {"position": point(cell)}]})

    @unittest.skipUnless(os.environ.get("PARKOUR_V2_BATCH"), "set PARKOUR_V2_BATCH to replay a generated full batch")
    def test_generated_batch_meets_frozen_v2_contract(self):
        folder = Path(os.environ["PARKOUR_V2_BATCH"])
        rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        receipts = []
        for row in rows:
            raw = (folder / row["course"]).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), row["sha256"])
            receipt = certify(json.loads(raw), restore_plan(row["plan"]), row["actions"], self.resources,
                              omitted=tuple(row["omitted"]))
            receipts.append(receipt)
        require_quotas(receipts)
        self.assertGreaterEqual(len({row["sha256"] for row in rows}), len(rows))

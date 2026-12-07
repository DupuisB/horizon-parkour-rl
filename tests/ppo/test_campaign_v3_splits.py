"""Exercise the split audit and sealed release gate without instantiating reserved courses."""

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

import v3_campaign_splits as splits
from multicourse_policy import geometry
from v3_sealed_recipes import RECIPES


class CampaignV3SplitTests(unittest.TestCase):
    def test_geometry_overlap_includes_rotations_reflections_and_translations(self):
        blocks = [(0, 0, 0), (0, 1, 0), (-1, 0, 2), (-4, 1, 3)]

        def shape(positions):
            return geometry(json.dumps({"blocks": [
                {"position": dict(zip("xyz", position)), "id": "minecraft:stone"} for position in positions
            ]}))

        first = splits.CourseIdentity("train", shape(blocks), "training-source")
        other = splits.CourseIdentity("dev", shape([(z + 5, y + 63, x - 7) for x, y, z in blocks]), "dev-source")
        with self.assertRaisesRegex(ValueError, "overlap in canonical_geometry"):
            splits.disjoint("training", [first], "development", [other])

    def test_template_leak_is_rejected_even_with_distinct_geometry_and_course_ids(self):
        first = splits.CourseIdentity("first", "111", "shared-recipe")
        other = splits.CourseIdentity("second", "222", "shared-recipe")
        with self.assertRaisesRegex(ValueError, "overlap in source_template"):
            splits.disjoint("training", [first], "development", [other])

    def test_reserved_manifest_cannot_be_used_as_development(self):
        with TemporaryDirectory() as directory, patch.object(splits, "OUT", Path(directory).resolve()):
            path = splits.OUT / "sealed" / "suite.json"
            with self.assertRaisesRegex(ValueError, "sealed or regression file entered training or development"):
                splits.suite_identities(path, "development")

    def test_generate_and_verify_require_freeze_before_reading_recipes(self):
        with TemporaryDirectory() as directory, patch.object(splits, "OUT", Path(directory).resolve()):
            for command in ("generate", "verify"):
                stderr = StringIO()
                with (patch.object(sys, "argv", ["splits", command, "--out", str(splits.OUT)]),
                      patch.object(splits, "recipe_keys") as recipes,
                      patch.object(splits, "read_exposure") as exposure,
                      redirect_stderr(stderr), self.assertRaises(SystemExit) as error):
                    splits.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("require --freeze", stderr.getvalue())
                recipes.assert_not_called()
                exposure.assert_not_called()
            self.assertFalse((splits.OUT / "sealed.pending").exists())

    def test_reserved_recipes_cover_seven_families_and_pair_neo_source_templates(self):
        self.assertEqual(len(splits.recipe_keys()), 28)
        self.assertEqual(set(RECIPES), {
            "ordinary", "beam_takeoff", "wall_wrap", "low_ceiling", "neo_left", "neo_right", "connected_strange",
        })
        self.assertEqual([item.name for item in RECIPES["neo_left"]], [item.name for item in RECIPES["neo_right"]])
        self.assertEqual(len({item.name for variants in RECIPES.values() for item in variants}), 24)
        for family, recipes in RECIPES.items():
            for recipe in recipes:
                self.assertTrue(6 <= recipe.length <= 14)
                self.assertTrue(all(0 <= stage < recipe.length - 1 for stage, _ in recipe.stages))
                if family != "ordinary":
                    self.assertIn(family, {feature for _, feature in recipe.stages})


if __name__ == "__main__":
    unittest.main()

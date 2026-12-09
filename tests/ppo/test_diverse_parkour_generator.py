"""End-to-end generation and replay from the public batch format."""

from hashlib import sha256
from dataclasses import asdict
from pathlib import Path
import sys
import unittest

from horizon_parkour import Resources


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from diverse_parkour import course_bytes, receipt_data, verify_row  # noqa: E402
from diverse_parkour_generator import Bank, Slot, candidate  # noqa: E402


class DiverseParkourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Bank()
        cls.resources = Resources(str(ROOT / "minecraft/resources/26.3"))

    def test_seed_is_byte_reproducible_and_imports_as_v1(self):
        slot = Slot("stacked", "neo-1-3bc", 1, preview=True)
        results = [candidate(slot, seed, 0, 0, self.bank, self.resources, fast=True) for seed in (39, 39, 40)]
        raw = [course_bytes(course) for _, course in results]
        self.assertEqual(raw[0], raw[1])
        self.assertNotEqual(raw[0], raw[2])
        first, _ = results[0]
        row = {"course": "fixture.json", "sha256": sha256(raw[0]).hexdigest(), "plan": asdict(first.plan),
               "actions": first.actions, "receipt": receipt_data(first.receipt)}
        self.assertEqual(verify_row(row, raw[0], self.resources), first.receipt)
        self.assertEqual(first.receipt.constrained, 2)
        with self.assertRaisesRegex(ValueError, "digest changed"):
            verify_row(row, raw[2], self.resources)

    def test_dual_scale_slots_and_frozen_witness_sources(self):
        slots = self.bank.slots(140, 70119, fast=False)
        self.assertEqual(len(slots), 140)
        self.assertEqual(len([s for s in slots if s.preview]), 44)
        self.assertGreaterEqual(sum(6 <= s.jumps <= 12 for s in slots), 35)
        self.assertGreaterEqual(sum(1 <= s.jumps <= 2 for s in slots), 35)
        self.assertTrue(all(s.recipe in self.bank.recipes for s in slots))
        self.assertLessEqual(set(self.bank.gap_recipes.values()), {s.recipe for s in slots})


if __name__ == "__main__":
    unittest.main()

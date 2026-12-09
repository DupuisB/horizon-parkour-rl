"""Check the diverse PPO window's goal-only and grouped feedback contracts."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from horizon_parkour import Resources
from horizon_parkour.research.route_policy import RUNWAY_LAYOUT


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from diverse_parkour import course_bytes  # noqa: E402
from diverse_parkour_v2 import OPEN_FOUR, recipes  # noqa: E402
import diverse_ppo  # noqa: E402
import diverse_ppo_aux as aux  # noqa: E402
import diverse_splits as splits  # noqa: E402
from diverse_ppo import DiverseVecEnv, full_route_batch, learning_potential  # noqa: E402
from diverse_splits import digest  # noqa: E402
from evaluate_diverse_ppo import aggregate, episode_key, sealed_v3, verify_results  # noqa: E402
from evaluate_campaign import derived_seed  # noqa: E402
from multicourse_policy import batch_for  # noqa: E402
from parkour_probe_cases import course_json  # noqa: E402


class DiversePPOTests(unittest.TestCase):
    def test_certified_goal_only_drill_uses_original_spawn_and_goal(self):
        resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        recipe = recipes()[OPEN_FOUR]
        raw = course_bytes(course_json(recipe.plan))
        with self.assertRaisesRegex(ValueError, "requires authored route.targets"):
            batch_for(raw, 1, resources, RUNWAY_LAYOUT)
        with closing(full_route_batch(raw, 1, resources, RUNWAY_LAYOUT)) as batch:
            self.assertEqual(batch.stage_count, 1)
            batch.reset(seed=42)
            for controls in recipe.actions:
                _, _, terminal, truncated, info = batch.step(np.asarray([(*controls, 0)]))
            self.assertTrue(terminal[0])
            self.assertFalse(truncated[0])
            self.assertEqual(info["passed"].tolist(), [1])
            self.assertEqual(batch.policy_ticks, len(recipe.actions))
            self.assertEqual(batch.native_ticks, batch.policy_ticks)

    def test_duplicate_draws_aggregate_feedback_and_discount_mastered_levels(self):
        batch = SimpleNamespace(
            groups=[SimpleNamespace(policy_ticks=128, native_ticks=128) for _ in range(3)],
            slices=[slice(start, start + 2) for start in (0, 2, 4)],
        )
        env = object.__new__(DiverseVecEnv)
        env.batch = batch
        env.outcomes = [Counter(episodes=2, solves=1, progress_sum=1.5), Counter(episodes=3, progress_sum=1),
                        Counter(episodes=2, solves=2, progress_sum=2)]
        feedback = SimpleNamespace(abs_gae_by_slot=np.array([1., 3., 5., 7., 1., 3.]))
        result = env.observations_by_level(["frontier", "frontier", "solved"], feedback)
        self.assertEqual(result["frontier"], Counter(draws=2, ticks=256, episodes=5, solves=1,
                                                     progress_sum=2.5, gae_sum=1024))
        self.assertAlmostEqual(learning_potential(result["frontier"]), 3.28)
        self.assertAlmostEqual(learning_potential(result["solved"]), 0.2)
        self.assertEqual(learning_potential(result["frontier"], "absolute_gae"), 4)
        self.assertEqual(learning_potential(result["solved"], "absolute_gae"), 2)

    def test_witness_loader_rejects_nontrain_manifests_and_fingerprint_substitution(self):
        with TemporaryDirectory() as temp, patch.object(splits, "COUNTS", {"v1": 1}):
            root = Path(temp)
            frozen_path = root / "frozen.json"
            frozen = json.loads(diverse_ppo.DEFAULT_FREEZE.read_bytes())
            meta = frozen["splits"]["train"]
            course = json.loads((ROOT / "fixtures/courses/two-platform-gap.json").read_bytes())
            course["id"] = f"diverse-{meta['seed']:x}-000-example"
            raw = json.dumps(course).encode()
            row = {"split": "train", "seed": meta["seed"], "slot": 0, "generator": "v1", "receipt": {}}
            row.update(splits.course_metadata(raw, row))
            course_path = root / "train" / row["course"]
            course_path.parent.mkdir(parents=True)
            course_path.write_bytes(raw)
            manifest = root / "train/manifest.jsonl"

            def save_manifest():
                manifest.write_bytes(json.dumps(row).encode())

            def freeze_manifest():
                meta.update(manifest_sha256=digest(manifest.read_bytes()), count=1)
                frozen_path.write_bytes(json.dumps(frozen).encode())

            save_manifest()
            freeze_manifest()
            with self.assertRaisesRegex(ValueError, "committed diverse split freeze"):
                diverse_ppo.load_train_witnesses(root, frozen_path)
            with patch.object(diverse_ppo, "DEFAULT_FREEZE", frozen_path):
                self.assertEqual(diverse_ppo.load_train_witnesses(root, frozen_path)[0], [(row, raw)])
                for split in ("dev", "held-out", "final"):
                    row["split"] = split
                    save_manifest()
                    with self.assertRaisesRegex(ValueError, "manifest digest changed"):
                        diverse_ppo.load_train_witnesses(root, frozen_path)
                row.update(split="train", fingerprint="substituted-fingerprint")
                save_manifest()
                freeze_manifest()
                with self.assertRaisesRegex(ValueError, "course metadata changed"):
                    diverse_ppo.load_train_witnesses(root, frozen_path)

    def test_initial_kl_uses_frozen_temperature_and_has_deterministic_gradients(self):
        prior = torch.nn.Linear(2, 2, bias=False).double()
        prior.temperature = 2.0
        prior.weight.data.copy_(torch.tensor([[2., 0.], [0., 2.]]))
        prior.requires_grad_(False)
        states = torch.eye(2, dtype=torch.float64)
        expected = (prior(states) / 2).softmax(-1)
        logits = torch.zeros_like(expected, requires_grad=True)
        first = aux.divergence_from_prior(logits, states, prior)
        second = aux.divergence_from_prior(logits, states, prior)
        self.assertEqual(first.item(), second.item())
        self.assertAlmostEqual(first.item(), (expected * (expected * 2).log()).sum().item() / 2)
        self.assertAlmostEqual(aux.divergence_from_prior(prior(states) / 2, states, prior).item(), 0.0)
        first.backward()
        torch.testing.assert_close(logits.grad, (0.5 - expected) / 2)
        self.assertIsNone(prior.weight.grad)

    def test_v3_rehearsal_excludes_all_28_sealed_geometries_and_diverse_eval(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            sealed = [{"id": f"sealed-{i}", "canonical_geometry_sha256": f"sealed-geometry-{i}"} for i in range(28)]
            suite = root / "sealed/suite.json"
            suite.parent.mkdir()
            suite.write_bytes(json.dumps({"courses": sealed}).encode())
            path = root / "train/manifest.jsonl"
            path.parent.mkdir()
            rows = [{"id": f"train-{family}-{i}", "canonical_geometry_sha256": f"train-geometry-{family}-{i}",
                     "split": "train", "status": "success", "family": family}
                    for family in aux.FAMILIES for i in range(3)]
            frozen = {"splits": {}}
            for split in ("dev", "held-out"):
                manifest = root / split / "manifest.jsonl"
                manifest.parent.mkdir()
                data = json.dumps({"id": f"diverse-{split}", "occupancy_sha256": f"diverse-geometry-{split}"}).encode()
                manifest.write_bytes(data)
                frozen["splits"][split] = {"manifest_sha256": digest(data)}

            def select():
                with patch.object(aux, "V3_TRAIN_SHA256", digest(path.read_bytes())):
                    return aux.v3_rehearsal_rows(path, root, frozen, [], seed=19, per_family=2)

            def save(candidate_rows):
                path.write_bytes(b"\n".join(json.dumps(row).encode() for row in candidate_rows))

            with patch.dict(aux.BENCHMARKS, {"v3-sealed": (str(suite), digest(suite.read_bytes()))}):
                save(rows)
                selected = select()
                self.assertEqual(selected, select())
                self.assertEqual(len(selected), 14)
                self.assertFalse(aux.identities(selected) & aux.identities(sealed))
                for excluded in (*[row["canonical_geometry_sha256"] for row in sealed],
                                 "diverse-geometry-dev", "diverse-geometry-held-out"):
                    save([{**rows[0], "canonical_geometry_sha256": excluded}, *rows[1:]])
                    with self.assertRaisesRegex(ValueError, "overlaps an exclusion"):
                        select()

    def test_evaluation_verifies_attempt_seeds_even_with_recomputed_digest(self):
        row = {"id": "example", "fingerprint": "example-sha", "buckets": ["v1_general"],
               "occupancy_sha256": "example-occupancy"}
        raw = json.dumps({"route": {"targets": [{}]}}).encode()
        cases = [(row, raw)]
        seed = derived_seed(12, row["fingerprint"], 0)
        attempts = [
            {"mode": "greedy", "index": 0, "world_seed": seed, "stages": 2, "landings": 1,
             "status": "fell", "ticks": 41},
            {"mode": "sampled", "index": 0, "world_seed": seed, "stages": 2, "landings": 2,
             "status": "success", "ticks": 64},
        ]
        protocol = {"samples": 1, "seed": 12}
        aggregate_result = aggregate(cases, {"example": attempts})
        self.assertEqual(aggregate_result["all"]["greedy"]["mean_progress"], 0.5)
        self.assertEqual(aggregate_result["v1_general"]["sampled"]["solve_rate"], 1)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "audit.json").write_text("{}", encoding="utf-8")

            def write():
                episodes = json.dumps({**episode_key("dev", "uniform", row), "attempts": attempts}).encode()
                (root / "episodes.jsonl").write_bytes(episodes)
                summary = {**protocol, "episodes_sha256": digest(episodes),
                           "results": {"dev": {"uniform": aggregate_result}}}
                (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

            write()
            verify_results(root, {"dev": cases}, ["uniform"], {}, protocol)
            attempts[1]["world_seed"] += 1
            write()
            with self.assertRaisesRegex(ValueError, "invalid evaluation attempts"):
                verify_results(root, {"dev": cases}, ["uniform"], {}, protocol)

    def test_v3_suite_rejects_substitution_before_accepting_sidecars(self):
        with TemporaryDirectory() as temp:
            suite = Path(temp) / "suite.json"
            suite.write_text('{"schema":1,"split":"final","courses":[]}', encoding="utf-8")
            suite.with_name("verification.json").write_text(
                json.dumps({"suite_sha256": digest(suite.read_bytes())}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "committed benchmark digest"):
                sealed_v3(suite)

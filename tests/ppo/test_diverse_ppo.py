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
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.route_policy import RUNWAY_LAYOUT
from horizon_parkour.research.voxel_observation import VOXEL_LAYOUT
from horizon_parkour.staged import ArrivalArchive


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from diverse_parkour import course_bytes  # noqa: E402
from diverse_parkour_v2 import OPEN_FOUR, recipes  # noqa: E402
import diverse_ppo  # noqa: E402
import diverse_ppo_aux as aux  # noqa: E402
import diverse_ppo_resume as resume_source  # noqa: E402
import diverse_splits as splits  # noqa: E402
import diverse_train_pool as pool  # noqa: E402
from diverse_ppo import DiverseVecEnv, full_route_batch, learning_potential  # noqa: E402
from diverse_splits import digest  # noqa: E402
from evaluate_diverse_ppo import aggregate, audit_best_dev, audit_curve, episode_key, run_checkpoint, sealed_v3, verify_results  # noqa: E402
from evaluate_campaign import derived_seed  # noqa: E402
from multicourse_policy import batch_for  # noqa: E402
from parkour_probe_cases import course_json  # noqa: E402


class DiversePPOTests(unittest.TestCase):
    def test_resume_rejects_changes_to_plr_source_even_with_matching_settings(self):
        source_path = "python/horizon_parkour/research/plr.py"

        def recorded_source(command, **_):
            path = command[-1].split(":", 1)[1]
            text = (ROOT / path).read_text(encoding="utf-8")
            return text.replace("reverse=True", "reverse=False") if path == source_path else text

        with patch.object(resume_source, "check_output", side_effect=recorded_source):
            with self.assertRaisesRegex(ValueError, "resume training source differs.*plr.py"):
                resume_source.check_resume_sources(ROOT, "1" * 40, expanded_pool=True)

    def test_runway_variants_retain_hard_mechanics_and_exclude_seen_occupancy(self):
        resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        bank = pool.v2.recipes()
        for slot, mechanic in ((48, "4x1"), (50, "neo-1-aligned-dyp0")):
            first, first_raw = pool.runway_variant(70129, slot, mechanic, bank, resources, set(), set())
            second, second_raw = pool.runway_variant(70129, slot, mechanic, bank, resources, set(),
                                                     {first["occupancy_sha256"]})
            self.assertNotEqual(first["occupancy_sha256"], second["occupancy_sha256"])
            for row, raw in ((first, first_raw), (second, second_raw)):
                self.assertIn(mechanic, row["buckets"])
                self.assertEqual(row["split"], "train")
                pool.v2.verify_row(row, raw, resources)

    def test_resume_reproduces_policy_optimizer_auxiliary_and_plr(self):
        self.check_resume(RUNWAY_LAYOUT)

    def test_voxel_cosine_resume_evaluation_and_best_dev(self):
        self.check_resume(VOXEL_LAYOUT, "cosine")

    def test_cosine_schedule_uses_global_training_progress(self):
        self.assertEqual(diverse_ppo.window_lr(0.004, "constant", 8, 8), 0.004)
        for ticks, expected in ((0, 0.004), (2, 0.003414213562373095), (4, 0.002), (8, 0.0)):
            self.assertAlmostEqual(diverse_ppo.window_lr(0.004, "cosine", ticks, 8), expected)

    def check_resume(self, layout, schedule=None):
        recipe = recipes()[OPEN_FOUR]
        raw = course_bytes(course_json(recipe.plan))
        row = {"id": json.loads(raw)["id"], "split": "train", "fingerprint": "fixture", "sha256": digest(raw),
               "occupancy_sha256": "shape", "actions": recipe.actions, "buckets": ["frontier"]}
        dev_raw = (ROOT / "fixtures/courses/two-platform-gap.json").read_bytes()
        dev = [({"id": "dev-fixture", "fingerprint": "dev-fixture", "occupancy_sha256": "dev-shape", "buckets": []}, dev_raw)]
        frozen = {"splits": {"train": {"manifest_sha256": "fixture-manifest"}}}
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as temp, patch.object(
            diverse_ppo, "load_train_witnesses", return_value=([(row, raw)], frozen, "fixture-freeze")
        ), patch.object(diverse_ppo, "benchmark_identities", return_value={"dev": dev}), patch.object(
            resume_source, "check_resume_sources"
        ):
            root = Path(temp)
            source = root / "source.pt"
            vocabulary = torch.tensor(sorted({(*action, 0) for action in recipe.actions}))
            JointPolicy(diverse_ppo.LAYOUT_WIDTHS[layout], vocabulary, hidden_width=16,
                        voxel_encoder="compact" if layout == VOXEL_LAYOUT else None).save(source)
            options = dict(dataset=root, freeze=root / "frozen.json", v3_suite=None, checkpoint=source, train_pool=None,
                           sampler="plr", layout=layout, seed=70122, groups=2, slots=2, rollout_steps=16,
                           batch_size=16, checkpoint_every=1, dev_samples=2, lr=0.000035, entropy=0.001,
                           gae_lambda=0.95, rho=0.3, beta=1.0, prior_mode="none", frontier_weight=3.0,
                           bc_weight=0.3, bc_hard_weight=4.0, live_kl_weight=0.0, v3_kl_weight=0.0,
                           v3_train_manifest=None, v3_courses_per_family=16, aux_batches=2, staged_start_prob=0.5)
            runs = (("continuous", 128, None), ("first", 64, None), ("resumed", 128, root / "first/final"))
            if schedule:
                options["lr_schedule"] = schedule
                runs = (("continuous", 128, None), ("resumed", 128, root / "continuous/window-00001"))
            for name, steps, resume in runs:
                diverse_ppo.train(SimpleNamespace(**options, out=root / name, steps=steps, resume=resume))
            continuous, resumed = (root / name / "final" for name in ("continuous", "resumed"))
            receipt = lambda folder: json.loads((folder / "checkpoint.json").read_bytes())
            self.assertEqual(receipt(continuous)["policy_sha256"], receipt(resumed)["policy_sha256"])
            self.assertEqual((continuous / "sampler.json").read_bytes(), (resumed / "sampler.json").read_bytes())
            runs = [[json.loads(line) for line in (folder.parent / "rollouts.jsonl").read_bytes().splitlines()]
                    for folder in (continuous, resumed)]
            for rolls in runs:
                for roll in rolls:
                    for key in ("seconds", "training_ticks_per_second", "environment_ticks_per_second",
                                "environment_step_seconds", "environment_reset_seconds", "policy_forward_seconds",
                                "optimization_seconds"):
                        del roll[key]
            self.assertEqual(*runs)
            states = [torch.load(folder / "resume.pt", weights_only=True) for folder in (continuous, resumed)]
            torch.testing.assert_close(states[0]["auxiliary"], states[1]["auxiliary"], rtol=0, atol=0)
            for folder in (continuous, resumed):
                config = json.loads((folder.parent / "config.json").read_bytes())
                audit_curve(folder.parent, config, {row["fingerprint"]: (row, raw)}, dev)
            self.assertEqual((continuous / "dev-episodes.jsonl").read_bytes(), (resumed / "dev-episodes.jsonl").read_bytes())
            if schedule:
                expected_lr = [options["lr"], options["lr"] / 2]
                self.assertEqual([roll["last_update"]["learning_rate"] for roll in runs[0]], expected_lr)
                best = [audit_best_dev(folder.parent, 128, 64) for folder in (continuous, resumed)]
                self.assertEqual(best[0], best[1])
                curve = [json.loads(line) for line in (continuous.parent / "learning-curve.jsonl").read_bytes().splitlines()]
                self.assertEqual(best[0]["window"], max(curve, key=lambda entry: entry["dev"]["all"]["sampled"]["solve_rate"])["window"])
                with patch("evaluate_diverse_ppo.checked_freeze", return_value=(frozen, "fixture-freeze")), \
                        patch("evaluate_diverse_ppo.benchmark_identities", return_value={"dev": dev}), \
                        patch("evaluate_diverse_ppo.read_manifest", return_value=[(row, raw)]):
                    args = SimpleNamespace(dataset=root, freeze=None, v3_suite=source, checkpoint=source,
                                           layout=VOXEL_LAYOUT, suites=("dev",), slots=2, samples=2, seed=70123,
                                           out=root / "evaluation", verify_only=False)
                    run_checkpoint(args)
                    args.verify_only = True
                    run_checkpoint(args)

    def test_zero_live_kl_never_reads_live_observations(self):
        policy = torch.nn.Linear(2, 2)
        prior = torch.nn.Linear(2, 2)
        prior.temperature = 1.0
        args = SimpleNamespace(seed=70122, lr=0.001, aux_batches=2, bc_weight=0.0,
                               live_kl_weight=0.0, v3_kl_weight=3.0)
        updater = aux.ActorAuxiliary(policy, prior, None, (torch.eye(2), torch.ones(2)), args)
        updater.logits = policy
        before = updater.live_rng.get_state().clone()
        self.assertEqual(set(updater.update(None)), {"v3_kl"})
        torch.testing.assert_close(updater.live_rng.get_state(), before)

    def test_frozen_witness_starts_are_train_only_and_restore_native_state(self):
        resources = Resources(str(ROOT / "minecraft/resources/26.3"))
        recipe = recipes()[OPEN_FOUR]
        raw = course_bytes(course_json(recipe.plan))
        row = {"id": json.loads(raw)["id"], "split": "train", "fingerprint": "train-course",
               "sha256": digest(raw), "occupancy_sha256": "train-shape", "actions": recipe.actions, "buckets": []}
        for foreign in ("dev", "held-out", "final"):
            with self.assertRaisesRegex(ValueError, "train witness"):
                aux.checked_witnesses([({**row, "split": foreign}, raw)], set(), set())
        self.assertEqual(aux.checked_witnesses([(row, raw)], {"train-course"}, set()), [])
        self.assertEqual(aux.checked_witnesses([(row, raw)], set(), {"train-shape"}), [])
        archive = ArrivalArchive()
        with closing(full_route_batch(raw, 1, resources, RUNWAY_LAYOUT)) as batch:
            aux.replay_witness(row, batch, archive)
        self.assertTrue(archive.at(0), "a goal-only drill needs a pre-takeoff checkpoint")
        starts = tuple((stage, arrival) for stage in archive.stages for arrival in archive.at(stage))
        with closing(full_route_batch(raw, 2, resources, RUNWAY_LAYOUT, witness_starts=starts,
                                      practice_probability=1.0)) as batch:
            obs, info = batch.reset(seed=71)
            self.assertTrue(np.all(info["tick"] > 0))
            self.assertEqual(batch.practice_starts, 2)
            self.assertEqual(batch.prefix_ticks, int(info["tick"].sum()))
            self.assertEqual(batch.policy_ticks, 0)
            replayed, _ = batch.reset(seed=71)
            np.testing.assert_array_equal(obs, replayed)
            self.assertEqual(archive.at(0), tuple(entry for _, entry in starts))
        with closing(full_route_batch(raw, 1, resources, RUNWAY_LAYOUT, witness_starts=starts,
                                      practice_probability=0.0)) as batch:
            _, info = batch.reset(seed=71)
            self.assertEqual(int(info["tick"][0]), 0)
            self.assertEqual(batch.practice_starts, 0)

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

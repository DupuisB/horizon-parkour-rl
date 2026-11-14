"""Scripted native contacts through the real history, replay, report and index paths.

The course is existing flat-platform geometry with an airborne unit-test spawn.
Checkpoint creation uses random weights; no learning is performed in these tests.
"""

from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from horizon_parkour import Resources
from horizon_parkour.experimental_rewards import (
    GOAL_POTENTIAL, GUIDED_POTENTIAL, ORDERED_LANDING, SCORED_DEADLINE, SPARSE,
)
from horizon_parkour.full_map import AUTONOMOUS_TASK, GUIDED_TASK, POLICY_VERSION, FullMapBatch
from horizon_parkour.six_jump import rank

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import index_runs
import overnight_train as worker
from overnight_report import read_json, read_rows, report_contents, write_json, write_report
from replay_retention import ManagedRecordings, POLICY
from resume_ppo import make_model

NEUTRAL = [0, 0, 0, 0, 0, 3]


def definition():
    course = json.loads((ROOT / "fixtures/courses/flat-platform.json").read_text())
    course["spawn"]["position"] = [.5, 65, 1.5]
    course["route"] = {"version": 1, "targets": [dict(x=0, y=63, z=1), dict(x=1, y=63, z=1)]}
    return course


def ordered_actions(tick):
    # Actual native landings at ticks 6 and 18; the completed target is revisited at 31.
    return [0, int(7 <= tick <= 10), int(tick in (7, 20)), 0, 0, 3]


class ExperimentalReportingTest(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])

    def batch(self, course, reward, task=GUIDED_TASK, cap=36):
        batch = FullMapBatch(json.dumps(course), 2, task=task, reward_version=reward,
                             termination_version=SCORED_DEADLINE, resources=self.resources,
                             record=True, max_ticks=cap, fall_below_y=59)
        self.addCleanup(batch.close)
        return batch

    def test_ranking_uses_pending_target_approach_instead_of_finish_proximity(self):
        course = definition()
        for reward in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING):
            with self.subTest(reward=reward):
                batch = self.batch(course, reward, cap=12)
                batch.reset()
                for tick in range(1, 13):
                    actions = [NEUTRAL, NEUTRAL] if tick <= 6 else [
                        [1, 0, 0, 0, 0, 3],  # Walk toward finish, away from pending target.
                        [0, 1, 0, 0, 0, 3],  # Walk toward pending target; this cannot credit it.
                    ]
                    _, _, _, _, info = batch.step(actions)
                finish, pending = (info["finished"][slot][0] for slot in range(2))
                for row in (finish, pending):
                    self.assertEqual(row["highest_landed"], 1)
                    self.assertEqual(row["first_landed_ticks"], [6, None])
                    self.assertIsNone(row["highest_reached"])
                self.assertGreater(finish["closest_to_next"], pending["closest_to_next"])
                self.assertGreater(rank(pending), rank(finish))
                self.assertLess(info["position"][1, 2], 2)
                self.assertGreaterEqual(info["position"][0, 2], 2)
                # Completion still ranks first, regardless of intermediate count.
                self.assertGreater(rank({**finish, "status": "success", "highest_landed": 0}), rank(pending))

    def native_pipeline(self, reward, task=GUIDED_TASK):
        temporary = TemporaryDirectory(prefix="pr5-report-", dir=ROOT / ".local")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        run = root / "run"
        run.mkdir()
        (run / "worker.lock").touch()
        course = definition()
        data = json.dumps(course).encode()
        (run / "course.json").write_bytes(data)
        config = {
            "schema": 1, "course_id": course["id"], "seed": 42, "resume": None,
            "task_version": task, "reward_version": reward, "policy_version": POLICY_VERSION,
            "resources": os.environ["HORIZON_RESOURCES"], "replay_retention": POLICY,
            "evaluation": {"sampled_episodes": 2},
            "ppo": {"n_steps": 2, "batch_size": 4, "n_epochs": 1, "gamma": .995,
                    "policy_kwargs": {"net_arch": [128, 128]}},
        }
        write_json(run / "config.json", config)
        write_json(run / "provenance.json", {"course_sha256": sha256(data).hexdigest()})
        publisher = ManagedRecordings(run, course, sha256(data).hexdigest(), POLICY, record_attempts=True)
        with ExitStack() as stack:
            history = worker.History(run, stack, monotonic(), publisher, 7, reached_available=False)
            self.assertIsNone(history.highest_reached)
            batch = self.batch(course, reward, task)
            env = worker.TrainingEnv(batch, history, 42)
            env.reset()
            for tick in range(1, 37):
                env.step(np.asarray([NEUTRAL, ordered_actions(tick)]))
            rows = env.episodes.copy()
            stats = worker.statistics(rows, batch.platform_count)
            history.log("training-updates", **stats, seconds=history.seconds, env_ticks=history.ticks,
                        trained_ticks=0, ticks_per_second=1, elapsed_ticks_per_second=1, ppo={})
            self.assertEqual(history.best_training["id"], "train-00000002" if task == GUIDED_TASK else "train-00000001")
            self.assertEqual(history.highest_landed, 2 if task == GUIDED_TASK else 0)
            self.assertIsNone(history.highest_reached)
            self.assertEqual(rows[1]["first_reached_simulation_seconds"], None)
            if task == GUIDED_TASK:
                self.assertEqual(rows[1]["first_landed_simulation_seconds"], [.3, .9])
                self.assertEqual(read_json(run / "latest-best.json")["episode"], 2)
                self.assertEqual(stats["landed_rates"], [1, .5])
                self.assertEqual(stats["reached_rates"], [None, None])
                self.assertEqual(worker.statistics([], 2)["landed_rates"], [None, None])
            evaluation = self.batch(course, reward, task)
            model = make_model(config, env)
            checkpoint = history.checkpoint(model)  # Persist valid, untrained PPO weights.

            def predict(obs, **kwargs):
                tick = evaluation.attempts[0].frames[-1]["tick"] + 1
                return np.tile(ordered_actions(tick), (len(obs["player"]), 1)), None

            with patch.object(model, "predict", side_effect=predict):
                worker.evaluate(model, evaluation, {"policy_seed": 42, "world_seed": 7},
                                history, checkpoint, initial=True)
            history.state("completed")
            self.assertIsNone(read_json(run / "state.json")["highest_reached"])
            write_report(run, ROOT)
        return root, run, rows, stats

    def test_native_landings_reach_history_statistics_report_and_index(self):
        for reward in (SPARSE, GUIDED_POTENTIAL, ORDERED_LANDING):
            with self.subTest(reward=reward):
                root, run, rows, stats = self.native_pipeline(reward)
                self.assertEqual([row["highest_landed"] for row in rows], [1, 2])
                self.assertEqual([row["first_landed_ticks"] for row in rows], [[6, None], [6, 18]])
                self.assertEqual(stats["highest_landed"], 2)
                self.assertIsNone(stats["highest_reached"])
                html = (run / "report.html").read_text(encoding="utf-8")
                self.assertIn("Ordered intermediate targets completed</td><td>2 / 2", html)
                self.assertIn("Ordered intermediate landings per window", html)
                self.assertIn("Target 2</td><td>100.0%", html)
                self.assertIn("Reached metrics are unavailable", html)
                self.assertNotIn("Sampled reach rate", html)
                self.assertNotIn("Highest platform per window", html)
                self.assertNotIn("Maximum goal progress", html)
                indexed, warnings = index_runs.build_run(root, run, "guided")
                self.assertEqual(warnings, [])
                self.assertEqual(len(indexed["snapshots"]), 1)
                snapshot = indexed["snapshots"][0]
                self.assertEqual(snapshot["id"], "eval-000000000000-greedy-00")
                self.assertEqual(snapshot["progress"], 2 / 3)
                trace = read_json(root / snapshot["trajectory"]["path"])
                self.assertEqual([(f["tick"], f["landed_on"]) for f in trace["frames"] if f["landed_on"]],
                                 [(6, [0, 63, 1]), (18, [1, 63, 1]), (31, [1, 63, 1])])
                sampled = list(read_rows(run / "evaluations.jsonl"))[0]["summary"]["sampled"]
                self.assertEqual(sampled["landed_rates"], [1, 1])
                self.assertEqual(sampled["reached_rates"], [None, None])

    def test_autonomous_reports_keep_reach_unavailable_and_distance_finish_based(self):
        for reward in (SPARSE, GOAL_POTENTIAL):
            root, run, rows, stats = self.native_pipeline(reward, AUTONOMOUS_TASK)
            for row in rows:
                self.assertEqual(row["highest_landed"], 0)
                self.assertEqual(row["first_landed_ticks"], [])
                self.assertEqual(row["closest_to_next"], .5)
                self.assertIsNone(row["highest_reached"])
            self.assertEqual(stats["landed_rates"], [])
            html = (run / "report.html").read_text(encoding="utf-8")
            self.assertIn("Native finish indicator", html)
            self.assertIn("Reached metrics are unavailable", html)
            self.assertIn("Not applicable", html)
            self.assertNotIn("Ordered intermediate landings per window", html)
            self.assertNotIn("Sampled ordered landing rate", html)
            self.assertEqual(index_runs.build_run(root, run, "autonomous")[1], [])

    def test_pre_fix_experimental_rate_arrays_are_unavailable_without_rewriting_archive(self):
        root, run, _, _ = self.native_pipeline(ORDERED_LANDING)
        for name in ("training-updates", "evaluations"):
            rows = list(read_rows(run / f"{name}.jsonl"))
            for row in rows:
                summaries = [row] if name == "training-updates" else list(row["summary"][mode] for mode in ("greedy", "sampled"))
                for summary in summaries:
                    summary.update(landed_rates=[], reached_rates=[], highest_reached=0, highest_landed=0)
                if name == "evaluations":
                    row["summary"]["best_attempt_landed"] = 0
            (run / f"{name}.jsonl").write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
        for name in ("training-episodes", "evaluation-episodes", "replays"):
            rows = list(read_rows(run / f"{name}.jsonl"))
            for row in rows:
                row.update(highest_landed=0, highest_reached=0, first_landed_ticks=[], first_reached_ticks=[])
            (run / f"{name}.jsonl").write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in rows))
        before = {path: sha256(path.read_bytes()).hexdigest() for path in run.rglob("*") if path.is_file()}
        html = report_contents(run, ROOT)
        self.assertIn("Target 1</td><td>—", html)
        self.assertIn("Target 2</td><td>—", html)
        self.assertIn("Ordered intermediate targets completed</td><td>Unavailable", html)
        self.assertEqual(index_runs.build_run(root, run, "pre-fix")[1], [])
        self.assertEqual(before, {path: sha256(path.read_bytes()).hexdigest() for path in before})

"""Course selection, native ordering and PPO continuation contracts."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from horizon_parkour import Resources
from horizon_parkour.ppo import make_batch

ROOT = Path(__file__).resolve().parents[2]
M6B2 = runpy.run_path(str(ROOT / "scripts/m6b2.py"))
EXPORTER = ROOT / "target/debug/parkour-benchmark"


class MultiCoursePPOTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = Resources(os.environ["HORIZON_RESOURCES"])
        cls.config = M6B2["configuration"]()
        cls.ids = cls.config["training_ids"]
        cls.courses = M6B2["load_courses"](cls.config, EXPORTER)
        cls.seed = cls.config["eval_seed"]

    def env(self):
        batch = make_batch(self.ids, self.courses, self.config, self.resources)
        env = M6B2["CourseTrainingEnv"](batch, self.ids)
        self.addCleanup(env.close)
        return env

    def test_predeclared_slots_repeat_and_benchmark_stays_frozen(self):
        subprocess.run(["git", "diff", "--exit-code", "81ee6bb", "--", "benchmark"], cwd=ROOT, check=True)
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", "benchmark"], cwd=ROOT,
        )
        self.assertEqual(untracked, b"")
        with TemporaryDirectory() as work:
            output = Path(work) / "selection"
            M6B2["select"](output, self.resources, EXPORTER)
            for name in ("config.json", "selection.json"):
                self.assertEqual((output / name).read_bytes(), (M6B2["PLAN"] / name).read_bytes())
        plan = M6B2["read_json"](M6B2["PLAN"] / "selection.json")
        self.assertEqual([r["id"] for r in plan["slots"]], self.ids)
        self.assertEqual(len({r["geometry_sha256"] for r in plan["slots"]}), 8)
        self.assertEqual([r["course"]["shift_x"] == 0 for r in plan["slots"]], [True] * 4 + [False] * 4)

    def test_batched_actions_observations_rewards_and_resets_match_independent_worlds(self):
        env = self.env()
        env.seed(self.seed)
        initial = env.reset()
        self.assertEqual(initial.shape, (8, 421))
        self.assertEqual(len({row.tobytes() for row in initial}), 8)
        oracles = []
        for i, cid in enumerate(self.ids):
            batch = make_batch([cid], self.courses, self.config, self.resources)
            self.addCleanup(batch.close)
            obs, _ = batch.reset(seed=self.seed + i)
            np.testing.assert_array_equal(initial[i], obs[0])
            oracles.append(batch)

        witnesses = {r["id"]: r["actions"] for r in map(
            json.loads, (M6B2["FROZEN"] / "witnesses.jsonl").read_text().splitlines(),
        )}
        scripts = [M6B2["witness_actions"](witnesses[cid], 0, self.config["episode"]["max_ticks"]) for cid in self.ids]
        script_ticks = [0] * len(oracles)
        finish_times = set()
        completed = np.zeros(len(oracles), dtype=int)
        for _ in range(70):
            actions = np.array([script[tick] for script, tick in zip(scripts, script_ticks, strict=True)])
            obs, reward, done, infos = env.step(actions)
            for i, batch in enumerate(oracles):
                raw, direct_reward, terminated, truncated, direct_info = batch.step(actions[i:i + 1])
                script_ticks[i] += 1
                self.assertEqual(reward[i], direct_reward[0])
                self.assertEqual(done[i], terminated[0] or truncated[0])
                self.assertEqual(infos[i]["status"], direct_info["status"][0])
                self.assertEqual(infos[i]["tick"], direct_info["tick"][0])
                if done[i]:
                    self.assertEqual(infos[i]["status"], "success")
                    self.assertEqual(infos[i]["episode"], {"r": 1.0, "l": len(scripts[i])})
                    finish_times.add(script_ticks[i])
                    np.testing.assert_array_equal(infos[i]["terminal_observation"], raw[0])
                    raw, _ = batch.reset()
                    script_ticks[i] = 0
                    completed[i] += 1
                    np.testing.assert_array_equal(obs[i], initial[i])
                np.testing.assert_array_equal(obs[i], raw[0])
        self.assertGreater(len(finish_times), 1)
        self.assertTrue((completed >= 2).all())
        for i, row in enumerate(env.course_report().values()):
            self.assertEqual((row["slot"], row["ticks"], row["episodes"]), (i, 70, completed[i]))
            self.assertEqual(row["outcomes"], {"success": completed[i]})

    def assert_full_rollout(self, config, n_steps):
        env = self.env()
        step = M6B2["START"]
        source = M6B2["TRAINER"]["checkpoint"](M6B2["SOURCE"], step)
        seed = self.config["seed"] + step
        # restore compares the source ZIP tensors, Adam state and hyperparameters exactly.
        model = M6B2["restore"](source, env, seed, config)
        self.assertEqual(model.n_envs, 8)
        self.assertEqual(model.n_steps, n_steps)
        self.assertIsNone(model.target_kl)
        rollout = model.n_steps * env.num_envs
        with patch.object(model, "train") as optimize:
            stats = model.learn_window(rollout, env)
        optimize.assert_called_once()
        self.assertEqual(model.num_timesteps, step + rollout)
        self.assertEqual([sum(counts) for counts in stats["action_counts"]], [rollout] * 4)
        buffer = model.rollout_buffer
        self.assertTrue(buffer.full)
        self.assertEqual(buffer.observations.shape, (n_steps, 8, 421))
        self.assertEqual(buffer.actions.shape, (n_steps, 8, 4))
        env.seed(seed)
        initial = env.reset()
        np.testing.assert_array_equal(initial, buffer.observations[0])
        env.seed(seed)
        np.testing.assert_array_equal(env.reset(), initial)
        minibatches = list(buffer.get(model.batch_size))
        self.assertEqual(len(minibatches), rollout // 256)
        for batch in minibatches:
            self.assertEqual(batch.observations.shape, (256, 421))
            self.assertEqual(batch.actions.shape, (256, 4))
        per_course = env.course_report()
        self.assertEqual(list(per_course), self.ids)
        self.assertEqual([row["ticks"] for row in per_course.values()], [n_steps] * 8)
        self.assertEqual(sum(row["episodes"] for row in per_course.values()), stats["episodes"])

    def test_restored_checkpoint_accounts_for_each_native_tick_in_a_full_rollout(self):
        self.assert_full_rollout(self.config, 128)

    def test_comparison_restores_source_rollout_and_preserves_other_settings(self):
        config = M6B2["configuration"](True)
        self.assertEqual(config, {**self.config, "ppo": {**self.config["ppo"], "n_steps": 256}})
        self.assertEqual(M6B2["BUDGET"], 64 * 8 * 256)
        self.assertEqual(M6B2["WINDOW"], 8 * 8 * 256)
        self.assert_full_rollout(config, 256)

    def test_fixed_final_checkpoint_reproduces_archived_evaluation(self):
        archive = ROOT / "experiments/m6b2-evidence"
        training = archive / "training"
        windows = M6B2["read_json"](training / "windows.json")
        self.assertEqual(sum(w["timesteps"] for w in windows), 131_072)
        for cid in self.ids:
            self.assertEqual(sum(w["per_course"][cid]["ticks"] for w in windows), 16_384)
        with TemporaryDirectory() as work:
            output = Path(work) / "replay"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/m6b2.py"), "--exporter", str(EXPORTER),
                "evaluate", str(output), "--run", str(training),
            ], check=True, cwd=ROOT)
            expected = archive / "after"
            self.assertEqual({p.name for p in output.iterdir()}, {p.name for p in expected.iterdir()})
            for path in sorted(output.iterdir()):
                self.assertEqual(M6B2["digest"](path), M6B2["digest"](expected / path.name), path.name)

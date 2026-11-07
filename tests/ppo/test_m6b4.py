"""The 32-course plan, terminal scheduling and full PPO rollout contract."""

from collections import Counter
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

ROOT = Path(__file__).resolve().parents[2]
M6B4 = runpy.run_path(str(ROOT / "scripts/m6b4.py"))
M6B2 = M6B4["M6B2"]
EXPORTER = ROOT / "target/debug/parkour-benchmark"


class BroadCoursePPOTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resources = M6B2["Resources"](os.environ["HORIZON_RESOURCES"])
        cls.config, cls.pools = M6B4["configuration"]()
        cls.ids = cls.config["training_ids"]
        cls.courses = M6B2["load_courses"](cls.config, EXPORTER)
        cls.seed = cls.config["seed"] + M6B2["START"]

    def batch(self, ids):
        batch = M6B2["make_batch"](ids, self.courses, self.config, self.resources)
        self.addCleanup(batch.close)
        return batch

    def env(self):
        return M6B4["RotatingCourseEnv"](self.batch(self.ids), self.ids, self.pools)

    def test_selection_replays_and_preserves_controlled_config(self):
        plan = M6B4["PLAN"]
        with TemporaryDirectory() as work:
            output = Path(work) / "plan"
            M6B4["select"](output, self.resources, EXPORTER)
            for name in ("config.json", "selection.json"):
                self.assertEqual((output / name).read_bytes(), (plan / name).read_bytes())
        prior = M6B2["configuration"](True)
        self.assertEqual(self.ids[:8], prior.pop("training_ids"))
        self.assertEqual(prior.pop("slots_per_course"), 1)
        self.assertEqual(self.config, {**prior, "training_ids": self.ids, "environment_slots": 8})
        cases = M6B4["read_json"](plan / "selection.json")["courses"]
        self.assertEqual(len({c["geometry_sha256"] for c in cases}), 32)
        by_id = {c["id"]: c for c in cases}
        for slot, pool in enumerate(self.pools):
            self.assertEqual(pool[0], self.ids[slot])
            self.assertEqual(sum(by_id[cid]["course"]["shift_x"] == 0 for cid in pool), 2)

    def test_terminal_resets_match_independent_worlds_and_account_for_ticks(self):
        env = self.env()
        twin = self.env()
        env.seed(self.seed)
        twin.seed(self.seed)
        initial = env.reset()
        np.testing.assert_array_equal(initial, twin.reset())
        self.assertEqual(initial.shape, (8, 421))
        oracles = {cid: self.batch([cid]) for cid in self.ids}
        active = [pool[0] for pool in self.pools]
        for slot, cid in enumerate(active):
            obs, _ = oracles[cid].reset(seed=self.seed + slot)
            np.testing.assert_array_equal(initial[slot], obs[0])
        frozen = {r["id"]: r["actions"] for r in map(
            json.loads, (M6B2["FROZEN"] / "witnesses.jsonl").read_text().splitlines(),
        )}
        plan = M6B4["read_json"](M6B4["PLAN"] / "selection.json")
        scripts = {c["id"]: c["v1_replay"].get("actions") or
                   M6B2["witness_actions"](frozen[c["id"]], 0, 40) for c in plan["courses"]}
        ticks, completions = Counter(), Counter()
        episode_ticks = [0] * 8
        previous_ticks = Counter()
        reset_times = set()
        for tick in range(220):
            if tick == 107:
                env.start_window()
                previous_ticks = ticks.copy()
            actions = np.array([scripts[cid][elapsed] for cid, elapsed in zip(active, episode_ticks, strict=True)])
            with patch.object(env.batch, "reset", wraps=env.batch.reset) as native_reset:
                obs, rewards, done, infos = env.step(actions)
            self.assertEqual(native_reset.call_count, int(done.sum()))
            other_obs, other_rewards, other_done, other_infos = twin.step(actions)
            np.testing.assert_array_equal(obs, other_obs)
            np.testing.assert_array_equal(rewards, other_rewards)
            np.testing.assert_array_equal(done, other_done)
            for slot, cid in enumerate(active):
                ticks[cid] += 1
                episode_ticks[slot] += 1
                oracle = oracles[cid]
                direct, reward, terminated, truncated, raw = oracle.step(actions[slot:slot + 1])
                self.assertEqual(infos[slot]["course_id"], cid)
                self.assertEqual(other_infos[slot]["course_id"], cid)
                self.assertEqual(rewards[slot], reward[0])
                self.assertEqual(done[slot], terminated[0] or truncated[0])
                self.assertEqual(infos[slot]["tick"], raw["tick"][0])
                if done[slot]:
                    self.assertEqual(infos[slot]["status"], "success")
                    self.assertEqual(infos[slot]["episode"], {"r": 1.0, "l": len(scripts[cid])})
                    np.testing.assert_array_equal(infos[slot]["terminal_observation"], direct[0])
                    if tick >= 107:
                        completions[cid] += 1
                    reset_times.add(tick)
                    active[slot] = min(self.pools[slot], key=lambda candidate: ticks[candidate])
                    direct, _ = oracles[active[slot]].reset(seed=self.seed + slot)
                    episode_ticks[slot] = 0
                self.assertEqual(env.reset_infos[slot]["course_id"], active[slot])
                np.testing.assert_array_equal(obs[slot], direct[0])
        self.assertGreater(len(reset_times), 4)
        self.assertEqual(set(ticks), set(self.ids))
        self.assertEqual(sum(ticks.values()), 220 * 8)
        self.assertEqual(sum(row["ticks"] for row in env.course_report().values()), (220 - 107) * 8)
        for cid, row in env.course_report().items():
            self.assertEqual(row["ticks"], ticks[cid] - previous_ticks[cid])
            self.assertEqual(row["episodes"], completions[cid])
        env.seed(self.seed)
        np.testing.assert_array_equal(env.reset(), initial)

    def test_full_restored_rollout_counts_each_native_tick(self):
        env = self.env()
        start = M6B2["START"]
        source = M6B2["TRAINER"]["checkpoint"](M6B2["SOURCE"], start)
        model = M6B2["restore"](source, env, self.seed, self.config)
        self.assertIsNone(model.target_kl)
        with patch.object(model, "train") as optimize:
            stats = model.learn_window(2048, env)
        optimize.assert_called_once()
        self.assertEqual(model.num_timesteps, start + 2048)
        self.assertEqual(model.rollout_buffer.observations.shape, (256, 8, 421))
        self.assertEqual(model.rollout_buffer.actions.shape, (256, 8, 4))
        self.assertEqual([sum(counts) for counts in stats["action_counts"]], [2048] * 4)
        report = env.course_report()
        self.assertTrue(all(row["ticks"] > 0 for row in report.values()))
        for slot, pool in enumerate(self.pools):
            self.assertEqual(sum(report[cid]["ticks"] for cid in pool), 256)
            self.assertTrue(all(report[cid]["slot"] == slot for cid in pool))
        self.assertEqual(sum(row["episodes"] for row in report.values()), stats["episodes"])

    def test_timeout_keeps_terminal_observation_and_resets_only_at_boundary(self):
        env = self.env()
        env.seed(self.seed)
        env.reset()
        actions = np.zeros((8, 4), dtype=np.int64)
        for tick in range(1, 41):
            obs, reward, done, infos = env.step(actions)
            np.testing.assert_array_equal(done, [tick == 40] * 8)
            if tick < 40:
                np.testing.assert_array_equal(env.active, np.arange(8))
        for slot, info in enumerate(infos):
            self.assertEqual(info["course_id"], self.ids[slot])
            self.assertEqual(info["status"], "truncated")
            self.assertTrue(info["TimeLimit.truncated"])
            self.assertEqual(info["episode"], {"r": 0.0, "l": 40})
            next_id = self.pools[slot][1]
            oracle = self.batch([next_id])
            direct, _ = oracle.reset(seed=self.seed + slot)
            np.testing.assert_array_equal(obs[slot], direct[0])
            self.assertEqual(env.reset_infos[slot], {"status": "running", "tick": 0, "course_id": next_id})
        report = env.course_report()
        self.assertEqual(sum(row["ticks"] for row in report.values()), 320)
        self.assertEqual(sum(row["episodes"] for row in report.values()), 8)
        _, _, done, infos = env.step(actions)
        self.assertFalse(done.any())
        self.assertEqual([info["tick"] for info in infos], [1] * 8)
        with self.assertRaisesRegex(ValueError, "terminal reset"):
            env._reset_batch(mask=np.ones(8, dtype=bool))

    def test_archived_final_checkpoint_reproduces_evaluation(self):
        archive = ROOT / "experiments/m6b4-evidence"
        windows = M6B4["read_json"](archive / "training/windows.json")
        self.assertEqual(sum(w["timesteps"] for w in windows), 131_072)
        for slot, pool in enumerate(self.pools):
            self.assertEqual(sum(w["per_course"][cid]["ticks"] for w in windows for cid in pool), 16_384)
            self.assertTrue(all(w["per_course"][cid]["slot"] == slot for w in windows for cid in pool))
            totals = [sum(w["per_course"][cid]["ticks"] for w in windows) for cid in pool]
            self.assertLessEqual(max(totals) - min(totals), 40)
        with TemporaryDirectory() as work:
            output = Path(work) / "replay"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/m6b4.py"), "--exporter", str(EXPORTER),
                "evaluate", str(output), "--run", str(archive / "training"),
            ], check=True, cwd=ROOT)
            expected = archive / "after"
            self.assertEqual({p.name for p in output.iterdir()}, {p.name for p in expected.iterdir()})
            for path in output.iterdir():
                self.assertEqual(M6B4["digest"](path), M6B4["digest"](expected / path.name), path.name)

    def test_new_viewer_traces_match_native_actions(self):
        replay = ROOT / "experiments/m6b4-evidence/replay"
        for name, outcome in (("success", "success"), ("failure", "fell")):
            definition = (replay / f"{name}-course.json").read_text()
            episode = M6B4["read_json"](replay / f"{name}-episode.json")
            batch = M6B2["ParkourBatch"](
                [definition], resources=self.resources, track_position=True, track_movement=True,
                **self.config["episode"],
            )
            self.addCleanup(batch.close)
            obs, info = batch.reset(seed=M6B2["GENERAL"]["WORLD_SEED"])
            frame = M6B2["LANDING"]["frame"]
            self.assertEqual(frame(obs, info, 0), episode["frames"][0])
            for expected in episode["frames"][1:]:
                obs, reward, _, _, info = batch.step(np.array([expected["action"]]))
                self.assertEqual({**frame(obs, info, 0), "action": expected["action"], "reward": float(reward[0])},
                                 expected)
            self.assertEqual(info["status"][0], outcome)

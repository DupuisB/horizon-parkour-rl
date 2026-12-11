"""Small native smoke tests for the fixed-course multi-seed benchmark."""

from contextlib import closing
import os
import sys
from pathlib import Path
from typing import cast
import unittest

from gymnasium.spaces import MultiDiscrete
import numpy as np
import torch

from horizon_parkour import ACTION_SIZES, Resources
from horizon_parkour.experimental_rewards import GAMMA
from horizon_parkour.map_policy import FullMapExtractorV2
from horizon_parkour.ppo import ParkourVecEnv


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "research/scripts"), str(ROOT / "scripts")]

from paper_multiseed import CHECKPOINT_UNIT, COURSES, ROLLOUT_TICKS, SLOTS, evaluate, make_batch, profiles, schedule  # noqa: E402
from paper_multiseed_methods import (  # noqa: E402
    A2C_RECIPES, ACTION_PRIOR, FixedCourseRolloutBuffer, Reinforce, make_sb3, policy_actions, random_actions, reward_to_go,
    scripted_actions,
)


class PaperMultiseedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.resources = Resources(os.environ.get("HORIZON_RESOURCES", str(ROOT / "minecraft/resources/26.3")))
        cls.course = COURSES[0]
        cls.config = profiles(cls.course)
        cls.definition = cls.course.path.read_text(encoding="utf-8")

    def batch(self, slots, profile):
        return closing(make_batch(self.definition, slots, self.config[profile], self.resources))

    def test_profiles_and_observation_only_controls(self):
        with self.batch(2, self.course.shaped) as shaped, self.batch(2, self.course.sparse) as sparse:
            obs, _ = shaped.reset(seed=101)
            other, _ = sparse.reset(seed=101)
            for key in obs:
                np.testing.assert_array_equal(obs[key], other[key])
            for _ in range(5):
                actions = scripted_actions(obs)
                self.assertTrue(shaped.action_space.contains(actions))
                np.testing.assert_array_equal(actions, scripted_actions(other))
                obs, _, term, trunc, _ = shaped.step(actions)
                other, _, sparse_term, sparse_trunc, _ = sparse.step(actions)
                np.testing.assert_array_equal(term, sparse_term)
                np.testing.assert_array_equal(trunc, sparse_trunc)
                for key in obs:
                    np.testing.assert_array_equal(obs[key], other[key])
            random = random_actions(2, np.random.default_rng(42), False)
            self.assertTrue(shaped.action_space.contains(random))
            np.testing.assert_array_equal(random, random_actions(2, np.random.default_rng(42), False))

    def test_all_learners_update_matched_actor_at_exact_tick_count(self):
        initials = []
        for method in ("reinforce", "a2c", "ppo"):
            with self.subTest(method=method), self.batch(SLOTS, self.course.shaped) as train:
                if method == "reinforce":
                    model = Reinforce(train, 101)
                else:
                    model = make_sb3(method, ParkourVecEnv(train), 101, a2c_recipe="adam" if method == "a2c" else None)
                self.assertIsInstance(model.policy.features_extractor, FullMapExtractorV2)
                action_space = cast(MultiDiscrete, model.policy.action_space)
                action_net = cast(torch.nn.Linear, model.policy.action_net)
                self.assertEqual(tuple(action_space.nvec), ACTION_SIZES)
                before = action_net.weight.detach().clone()
                initials.append(before)
                for bias, prior in zip(action_net.bias.split(ACTION_SIZES), ACTION_PRIOR):
                    torch.testing.assert_close(bias.softmax(dim=0), torch.tensor(prior))
                if isinstance(model, Reinforce):
                    model.learn_to(CHECKPOINT_UNIT, 101)
                    self.assertGreater(model.episode_count, 0)
                else:
                    model.learn(CHECKPOINT_UNIT)
                self.assertEqual(model.num_timesteps, CHECKPOINT_UNIT)
                self.assertFalse(torch.equal(action_net.weight, before))
        for weights in initials[1:]:
            torch.testing.assert_close(weights, initials[0], rtol=0, atol=0)

    def test_a2c_recipes_log_one_update_per_short_rollout(self):
        for recipe, settings in A2C_RECIPES.items():
            with self.subTest(recipe=recipe), self.batch(SLOTS, self.course.shaped) as train:
                model = make_sb3("a2c", ParkourVecEnv(train), 101, a2c_recipe=recipe)
                self.assertEqual(model.n_steps, 5)
                self.assertEqual(model.ent_coef, settings["ent_coef"])
                optimizer = torch.optim.RMSprop if settings["use_rms_prop"] else torch.optim.Adam
                self.assertIsInstance(model.policy.optimizer, optimizer)
                self.assertEqual(model.policy.optimizer.param_groups[0]["lr"], settings["learning_rate"])
                rollout = SLOTS * model.n_steps
                model.learn(rollout)
                model.learn(rollout, reset_num_timesteps=False)
                self.assertEqual(model.num_timesteps, 2 * rollout)
                self.assertEqual(model._n_updates, 2)

    def test_evaluation_reproducibility_and_rng_isolation(self):
        with self.batch(SLOTS, self.course.shaped) as train, self.batch(4, self.course.shaped) as eval_batch:
            model = make_sb3("ppo", ParkourVecEnv(train), 101)
            observations, _ = eval_batch.reset(seed=101)
            torch.manual_seed(25)
            expected, _ = model.predict(observations)
            torch.manual_seed(25)
            np.testing.assert_array_equal(expected, policy_actions(model.policy, observations, False))
            state = torch.random.get_rng_state().clone()
            first = evaluate(eval_batch, "ppo", model, 101, 0, samples=4)
            self.assertEqual(first, evaluate(eval_batch, "ppo", model, 101, 0, samples=4))
            self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
            self.assertEqual([row["mode"] for row in first], ["greedy"] + ["sampled"] * 4)
            self.assertEqual(len({row["world_seed"] for row in first}), len(first))
            for row in first:
                self.assertEqual(row["status"] == "success", bool(row["goal_landings"]))
                self.assertAlmostEqual(sum(row["reward_components"].values()), row["shaped_return"])

    def test_fixed_geometry_training_matches_uncompressed_sb3(self):
        policies = []
        for buffer_class in (None, FixedCourseRolloutBuffer):
            with self.batch(SLOTS, self.course.shaped) as train:
                model = make_sb3("ppo", ParkourVecEnv(train), 101, rollout_buffer_class=buffer_class)
                model.learn(ROLLOUT_TICKS)
                policies.append(model.policy.state_dict())
        for key, tensor in policies[0].items():
            torch.testing.assert_close(tensor, policies[1][key], rtol=0, atol=0)

    def test_checkpoint_plan_and_discounted_returns(self):
        self.assertEqual(schedule(4 * CHECKPOINT_UNIT, 3 * CHECKPOINT_UNIT),
                         [0, 3 * CHECKPOINT_UNIT, 4 * CHECKPOINT_UNIT])
        with self.assertRaises(ValueError):
            schedule(CHECKPOINT_UNIT, ROLLOUT_TICKS)
        np.testing.assert_allclose(reward_to_go([4, -1, 2]), [4 - GAMMA + 2 * GAMMA**2, -1 + 2 * GAMMA, 2])


if __name__ == "__main__":
    unittest.main()

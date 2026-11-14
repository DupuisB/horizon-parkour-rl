from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest import TestCase
from unittest.mock import patch

from gymnasium import spaces
import numpy as np
import torch

from horizon_parkour.full_map import AUTONOMOUS_TASK, POLICY_VERSION, FullMapBatch
from horizon_parkour.map_policy import FullMapExtractorV1, FullMapExtractorV2
from horizon_parkour.ppo import ParkourVecEnv, observation_rows

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import overnight_train as worker
import rl_config
from resume_ppo import make_model


class FullMapPPOTest(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        batch = FullMapBatch((ROOT / "fixtures/courses/flat-platform.json").read_text(), 2,
                             task=AUTONOMOUS_TASK, max_ticks=2)
        self.env = ParkourVecEnv(batch)
        self.addCleanup(self.env.close)
        self.config = {
            "seed": 42, "policy_version": POLICY_VERSION,
            "ppo": {"n_steps": 2, "batch_size": 4, "n_epochs": 1,
                    "policy_kwargs": {"net_arch": [128, 128]}},
        }

    def test_padding_and_integer_offsets_survive_all_sb3_paths(self):
        model = make_model(self.config, self.env)
        obs = self.env.reset()
        unpadded = model.policy.obs_to_tensor(obs)[0]
        obs["blocks"][0, 6:] = 11
        obs["blocks"][:, :6, 0] += 29_999_990
        obs["player_cell"][:, 0] += 29_999_990
        shifted = model.policy.obs_to_tensor(obs)[0]
        self.assertEqual(shifted["blocks"].dtype, torch.int32)
        with torch.no_grad():
            for method in (model.policy.extract_features, model.policy.predict_values, model.policy.get_distribution):
                base, actual = method(unpadded), method(shifted)
                if method.__name__ == "get_distribution":
                    for left, right in zip(base.distribution, actual.distribution):
                        torch.testing.assert_close(left.logits, right.logits, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(base, actual, rtol=0, atol=0)
            # Even when a larger companion row keeps padding in the attention matrix,
            # changing masked values cannot influence the first row.
            shifted["valid_blocks"][1, 6] = 1
            masked = model.policy.extract_features(shifted)
            torch.testing.assert_close(masked[0], model.policy.extract_features(unpadded)[0])
            shifted["valid_blocks"][0].zero_()
            self.assertTrue(torch.isfinite(model.policy.extract_features(shifted)).all())

    def test_terminal_rows_then_rollout_update_and_bound_checkpoint(self):
        initial = self.env.reset()
        neutral = np.tile(self.env.batch.neutral_action, (2, 1))
        self.env.step(neutral)
        reset, _, done, infos = self.env.step(neutral)
        np.testing.assert_array_equal(done, [True, True])
        for index, info in enumerate(infos):
            self.assertTrue(info["TimeLimit.truncated"])
            terminal = info["terminal_observation"]
            self.assertTrue(self.env.observation_space.contains(terminal))
            self.assertEqual(terminal["player"][14], 0)
            self.assertEqual(reset["player"][index, 14], 1)
            np.testing.assert_array_equal(terminal["blocks"], initial["blocks"][index])
            reset["blocks"][index].fill(0)
            np.testing.assert_array_equal(terminal["blocks"], initial["blocks"][index])

        metadata = {rl_config.IDENTITY: "a" * 64, "action_version": 7,
                    "observation_version": 6, "reward_version": "native_sparse_v1"}
        model = worker.restore(self.config, self.env, metadata, None)
        extractor = model.policy.features_extractor
        self.assertIs(type(extractor), FullMapExtractorV2)
        self.assertEqual(extractor.query.in_features, 29)
        self.assertEqual(extractor.state[0].in_features, 42)
        variables = {name: tensor.detach().clone() for name, tensor in extractor.named_parameters()}
        model.learn(total_timesteps=4)
        self.assertEqual(model.num_timesteps, 4)
        self.assertEqual(model.rollout_buffer.observations["blocks"].dtype, np.int32)
        self.assertEqual(model.rollout_buffer.observations["finish"].dtype, np.float64)
        self.assertEqual(model.rollout_buffer.observations["route_hint"].dtype, np.float64)
        for prefix in ("block_mlp", "query", "attention", "local", "state"):
            selected = [(name, tensor) for name, tensor in extractor.named_parameters() if name.startswith(prefix)]
            self.assertTrue(all(tensor.grad is not None and torch.isfinite(tensor.grad).all()
                                for _, tensor in selected), prefix)
            self.assertTrue(any(not torch.equal(variables[name], tensor) for name, tensor in selected), prefix)
        state = model.policy.optimizer.state
        self.assertTrue(all(int(entry["step"].item()) == 1 for entry in state.values()))
        model.parkour_trained_ticks = 4
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            relative = "checkpoints/ticks-000000000004.zip"
            path = root / relative
            path.parent.mkdir()
            model.save(path)
            row = {"checkpoint": relative, "sha256": worker.digest(path), "trained_ticks": 4, "model_ticks": 4}
            child = {**metadata, rl_config.IDENTITY: "b" * 64}
            restored = worker.restore(self.config, self.env, child, (root, row, False, metadata[rl_config.IDENTITY]))
            self.assertEqual(restored.parkour_resolved_config_sha256, child[rl_config.IDENTITY])
            obs = observation_rows(self.env.reset(), 0)
            np.testing.assert_array_equal(restored.predict(obs, deterministic=True)[0],
                                          model.predict(obs, deterministic=True)[0])
            with self.assertRaisesRegex(ValueError, "checkpoint resolved config identity mismatch"):
                worker.restore(self.config, self.env, child, (root, row, False, "c" * 64))

    def test_resume_rejects_same_space_task_mismatch_before_deserialization(self):
        parent = {"task": {"version": AUTONOMOUS_TASK}, "training": {"seed": 42}}
        child = deepcopy(parent)
        child["task"]["version"] = "guided_parkour_v1"
        with patch.object(worker, "resume_record", return_value=(Path.cwd(), {}, {"physics_manifest": {}})), \
                patch.object(rl_config, "parent_payload", return_value=parent):
            with self.assertRaisesRegex(ValueError, "resume resolved config compatibility mismatch"):
                worker.prepare_resume({"resume": {}}, {}, child)

    def test_old_extractor_dimensions_and_wrong_schema_rejection(self):
        legacy = FullMapExtractorV1(self.env.observation_space)
        self.assertEqual(legacy.query.in_features, 24)
        self.assertEqual(legacy.state[0].in_features, 28)
        old = spaces.Dict({**self.env.observation_space.spaces,
                           "finish": spaces.Box(-np.inf, np.inf, (6,), np.float64),
                           "route_hint": spaces.Box(-np.inf, np.inf, (4,), np.float32)})
        with self.assertRaisesRegex(ValueError, "requires the reviewed observation"):
            FullMapExtractorV2(old)

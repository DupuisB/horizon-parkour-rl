"""The voxel layout, reflection fold and native PPO use the same observations and logits."""

from contextlib import closing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from horizon_parkour import _native
from horizon_parkour.research.joint_policy import JointPolicy, VOXEL_ENCODERS
from horizon_parkour.ppo import ParkourVecEnv
from horizon_parkour.research.reflection import action_reflection, fold_reflection, observation_reflection
from horizon_parkour.staged_ppo import RecordDurations
from horizon_parkour.research.voxel_observation import PROPRIO_WIDTH, VOXEL_LAYOUT, VOXEL_WIDTH, observe_voxels

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from campaign_training import observation_prefix
from multicourse_policy import batch_for, mirror_course
from refine_multicourse import export_joint, joint_ppo


COURSE = Path(__file__).resolve().parents[2] / "fixtures/courses/night/development/canyon-serpentine.json"
PACKETS = torch.tensor([[0, 0, 0, 0, 0, 3, 0], [1, 1, 1, 1, 0, 2, 0], [1, 2, 1, 1, 0, 4, 0]])


class VoxelPolicyTest(unittest.TestCase):
    def test_complete_observation_reflects_exact_counterpart_pose(self):
        blocks = [(0, 63, 0), (1, 64, 1), (-2, 66, -1), (0, 63, 5)]
        geometry = _native.VoxelGeometry(blocks)
        mirror_geometry = _native.VoxelGeometry([(-x - 1, y, z) for x, y, z in blocks])
        feet = np.array([[0., 64., 0.], [.5, 64.3, .5]])
        yaw = np.array([0., 37.], dtype=np.float32)
        current = np.array([[0., 64., 5.], [3., 65., 3.]])
        following = np.array([[1.5, 65., 6.5], [0., 65., 4.]])
        has_next = np.array([True, False])
        player = np.tile([.125, -.25, .5, 1., 0., 0., 0., 1., 0., 0., .2, 1., 0., 1.], (2, 1))
        mirrored_player = player.copy()
        mirrored_player[:, 0] *= -1
        sign = np.array([-1., 1., 1.])
        obs = observe_voxels(geometry, player, feet, yaw, current, following, has_next)
        reflected = observe_voxels(mirror_geometry, mirrored_player, feet * sign, -yaw,
                                   current * sign, following * sign, has_next)
        columns, signs = observation_reflection(VOXEL_WIDTH)
        np.testing.assert_array_equal(reflected, obs[:, columns] * signs)

    def test_route_observations_reflect_on_native_poses(self):
        raw = COURSE.read_bytes()
        columns, signs = observation_reflection(VOXEL_WIDTH)
        self.assertEqual(tuple(columns[i] for i in columns), tuple(range(VOXEL_WIDTH)))
        with (
            closing(batch_for(raw, 1, None, VOXEL_LAYOUT)) as left,
            closing(batch_for(mirror_course(raw), 1, None, VOXEL_LAYOUT)) as right,
        ):
            obs, _ = left.reset(seed=42)
            mirror, _ = right.reset(seed=42)
            self.assertTrue(left.observation_space.contains(obs))
            for packet in (0, 1, 0, 1, 0, 1, 0, 0):
                np.testing.assert_array_equal(mirror[:, PROPRIO_WIDTH:], obs[:, columns[PROPRIO_WIDTH:]])
                # Independently mirrored native ticks use Horizon's approximate yaw trigonometry.
                np.testing.assert_allclose(mirror, obs[:, columns] * signs, atol=2e-5, rtol=0)
                obs = left.step(PACKETS[[packet]].numpy())[0]
                mirror = right.step(PACKETS[[2 if packet else 0]].numpy())[0]

    def test_geometry_rejects_malformed_buffers(self):
        with self.assertRaisesRegex(ValueError, "buffer lengths"):
            _native.VoxelGeometry([(0, 64, 0)]).encode(b"", b"\0" * 4, b"")

    def test_fold_and_checkpoint_match_explicit_logit_ensemble(self):
        columns, signs = observation_reflection(VOXEL_WIDTH)
        partners = action_reflection(PACKETS)
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as directory:
            torch.manual_seed(329)
            states = torch.rand(5, VOXEL_WIDTH)
            states[:, PROPRIO_WIDTH:] = (states[:, PROPRIO_WIDTH:] > .65).float()
            mirror = states[:, columns] * torch.tensor(signs)
            for encoder in VOXEL_ENCODERS:
                with self.subTest(encoder=encoder):
                    actor = JointPolicy(VOXEL_WIDTH, PACKETS, 32, .8, residual_blocks=1, voxel_encoder=encoder)
                    fold = fold_reflection(actor, .35)
                    expected = .65 * actor(states) + .35 * actor(mirror)[:, partners]
                    path = Path(directory) / "fold.pt"
                    fold.save(path)
                    restored = JointPolicy.load(path)
                    self.assertEqual((restored.voxel_encoder, restored.voxel_branches), (encoder, 2))
                    torch.testing.assert_close(restored(states), expected, atol=1e-6, rtol=1e-5)

    def test_ppo_initializes_and_updates_the_same_actor(self):
        with closing(batch_for(COURSE.read_bytes(), 4, None, VOXEL_LAYOUT)) as batch:
            actor = JointPolicy(VOXEL_WIDTH, PACKETS, 32, temperature=.8, voxel_encoder="compact")
            env = ParkourVecEnv(batch, action_vocabulary=PACKETS.numpy())
            args = SimpleNamespace(seed=135, lr=.001, entropy=.001, rollout_steps=64)
            model = joint_ppo(actor, env, args)
            states = torch.from_numpy(env.reset())
            initial = export_joint(actor, model.policy)
            torch.testing.assert_close(initial(states), actor(states) / actor.temperature)
            model.learn_window(256, env, callback=RecordDurations())
            updated = export_joint(actor, model.policy)
            self.assertFalse(torch.equal(initial.network[0].branches[0].spatial[0].weight,
                                         updated.network[0].branches[0].spatial[0].weight))

    def test_packed_voxels_only_expand_the_selected_rows(self):
        proprio = torch.randn(3, PROPRIO_WIDTH)
        cells = torch.randint(0, 2, (3, VOXEL_WIDTH - PROPRIO_WIDTH), dtype=torch.uint8)
        data = {"layout": VOXEL_LAYOUT, "proprio": proprio, "voxels": cells}
        rows = observation_prefix(data, VOXEL_LAYOUT)
        self.assertEqual(rows.shape, (3, VOXEL_WIDTH))
        torch.testing.assert_close(rows.grounded, proprio[:, 3])
        index = torch.tensor([2, 0])
        torch.testing.assert_close(rows[index], torch.cat((proprio[index], cells[index].float()), dim=1))
        with self.assertRaisesRegex(ValueError, "do not share a prefix"):
            observation_prefix(data, "clearance")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()

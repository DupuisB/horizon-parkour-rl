"""The post-training reflection transform preserves the JointPolicy contract."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.reflection import action_reflection, fold_reflection, observation_reflection

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from reflect_joint_policy import reflect_checkpoint


PACKETS = torch.tensor([
    [1, 1, 1, 1, 0, 0, 2],
    [0, 0, 0, 0, 0, 3, 0],
    [2, 2, 0, 0, 1, 4, 1],
    [2, 1, 0, 0, 1, 2, 1],
    [1, 2, 1, 1, 0, 6, 2],
])
MIRROR = [4, 1, 3, 2, 0]


def mirrored_states(states):
    reflected = states.clone()
    reflected[:, [0, 13, 16, 24, 30, 35]] *= -1
    reflected[:, 19:21] = -states[:, [20, 19]]
    reflected[:, 26:28] = -states[:, [27, 26]]
    reflected[:, 36:44] = states[:, 36:44].reshape(-1, 2, 4)[:, :, [0, 3, 2, 1]].flatten(1)
    if states.shape[1] >= 89:
        reflected[:, 44:71] = states[:, 44:71].reshape(-1, 3, 9)[:, :, [0, 1, 4, 3, 2, 5, 8, 7, 6]].flatten(1)
        reflected[:, 71:89] = states[:, 71:89].reshape(-1, 2, 3, 3)[:, :, :, [0, 2, 1]].flatten(1)
    if states.shape[1] >= 103:
        reflected[:, 89] *= -1
        reflected[:, 93:101] = states[:, 93:101].reshape(-1, 2, 4)[:, :, [0, 3, 2, 1]].flatten(1)
    if states.shape[1] >= 155:
        reflected[:, 103:151] = states[:, 103:151].reshape(-1, 6, 8)[:, :, [0, 2, 1, 3, 5, 4, 7, 6]].flatten(1)
        reflected[:, 153:155] = states[:, [154, 153]]
    if states.shape[1] >= 197:
        reflected[:, 155:185] = states[:, 155:185].reshape(-1, 5, 6)[:, :, [0, 2, 1, 3, 5, 4]].flatten(1)
        reflected[:, 185:197] = states[:, 185:197].reshape(-1, 4, 3)[:, :, [0, 2, 1]].flatten(1)
    if states.shape[1] == 269:
        reflected[:, 197:] = states[:, 197:].reshape(-1, 6, 3, 4)[:, :, :, [1, 0, 3, 2]].flatten(1)
    return reflected


class ReflectJointPolicyTest(unittest.TestCase):
    def test_folded_logits_match_explicit_reflection_for_each_layout(self):
        for width in (44, 89, 103, 155, 197, 269):
            with self.subTest(width=width), torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                source = JointPolicy(width, PACKETS.clone(), hidden_width=17, temperature=.73)
                source_state = {name: value.clone() for name, value in source.state_dict().items()}
                states = 2 * torch.rand(96, width) - 1
                mirror = mirrored_states(states)
                columns, signs = observation_reflection(width)
                torch.testing.assert_close(states[:, columns] * torch.tensor(signs), mirror, rtol=0, atol=0)
                expected = (source(states) + source(mirror)[:, MIRROR]) * .5

                folded = fold_reflection(source)
                self.assertEqual(folded.observation_width, width)
                self.assertEqual(folded.hidden_width, 34)
                self.assertEqual(folded.temperature, .73)
                torch.testing.assert_close(folded.actions, PACKETS, rtol=0, atol=0)
                self.assertNotEqual(folded.actions.data_ptr(), source.actions.data_ptr())
                torch.testing.assert_close(folded(states), expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(folded(mirror), folded(states)[:, MIRROR], rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(folded.predict(states.numpy(), deterministic=True)[0],
                                              PACKETS[expected.argmax(dim=1)].numpy())
                for name, value in source.state_dict().items():
                    torch.testing.assert_close(value, source_state[name], rtol=0, atol=0)

    def test_action_partners_preserve_nonmirrored_fields_and_optional_hold(self):
        self.assertEqual(action_reflection(PACKETS), MIRROR)
        self.assertEqual(action_reflection(PACKETS[:, :6]), MIRROR)
        with self.assertRaisesRegex(ValueError, "missing mirrored action"):
            action_reflection(PACKETS[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate action"):
            action_reflection(torch.cat((PACKETS, PACKETS[:1])))
        with self.assertRaisesRegex(ValueError, "invalid Action v7 packet"):
            action_reflection(PACKETS.float())
        with self.assertRaisesRegex(ValueError, "Action v7 packets"):
            action_reflection(PACKETS[:, :5])
        with self.assertRaisesRegex(ValueError, "reflection requires a clearance"):
            fold_reflection(JointPolicy(56, PACKETS, hidden_width=8))

    def test_weighted_fold_matches_explicit_asymmetric_logit_mixture(self):
        source = JointPolicy(197, PACKETS.clone(), hidden_width=8)
        states = torch.randn(20, 197)
        mirrored = source(mirrored_states(states))[:, MIRROR]
        for mix in (0., .3, .75, 1.):
            torch.testing.assert_close(fold_reflection(source, mix)(states), (1. - mix) * source(states) + mix * mirrored)
        with self.assertRaisesRegex(ValueError, "mirror weight"):
            fold_reflection(source, 1.1)

    def test_checkpoint_export_is_reproducible_and_preserves_existing_files(self):
        with TemporaryDirectory() as directory:
            source_file = Path(directory) / "original.pt"
            output = Path(directory) / "reflected.pt"
            second_output = Path(directory) / "second.pt"
            source = JointPolicy(89, PACKETS, hidden_width=8, temperature=.65)
            source.save(source_file)
            source_bytes = source_file.read_bytes()

            report = reflect_checkpoint(source_file, output)
            second_report = reflect_checkpoint(source_file, second_output)
            self.assertEqual(output.read_bytes(), second_output.read_bytes())
            self.assertEqual(report["checkpoint_sha256"], second_report["checkpoint_sha256"])
            self.assertEqual(source_file.read_bytes(), source_bytes)
            with self.assertRaises(FileExistsError):
                reflect_checkpoint(source_file, source_file)
            with self.assertRaises(FileExistsError):
                reflect_checkpoint(source_file, output)
            self.assertEqual(output.read_bytes(), second_output.read_bytes())

            restored = JointPolicy.load(output)
            self.assertEqual(restored.hidden_width, 16)
            self.assertEqual(restored.temperature, .65)
            torch.testing.assert_close(restored.actions, PACKETS, rtol=0, atol=0)
            states = torch.rand(13, 89)
            expected = (source(states) + source(mirrored_states(states))[:, MIRROR]) * .5
            torch.testing.assert_close(restored(states), expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

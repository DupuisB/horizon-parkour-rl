"""Campaign split validation, actor initialization and native practice setup."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/scripts"))

from calibrate_campaign import fused_actor, mean_actor
from campaign_ppo import (POSES, CourseDeck, add_witness, annotated_contact_stages, approach_checkpoints,
                          extend_vocabulary, flank_guides, read_priority_manifest,
                          group_role, offset_spawn, rehearsal, rotation_batch, set_actor_updates, teacher_targets)
from campaign_training import (SPECIALIST_FAMILIES, challenge_frames, compound_specialist_tags, demonstration_weights,
                               face_data, family_weights,
                               jump_decision_loss, last_archive_weights, neo_specialist_tags, observation_prefix, packet_vocabulary,
                               read_development, reflection_loss,
                               reflection_map, selection_key, specialist_loss, warm_actor)
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.reflection import action_reflection, fold_reflection, observation_reflection
from horizon_parkour.staged import ArrivalArchive, StagedBatch
from refine_multicourse import export_joint, joint_ppo


class CampaignTrainingTests(unittest.TestCase):
    def test_expanded_actor_preserves_old_logits_for_all_shared_packets(self):
        packets = torch.tensor([[0, 0], [1, 1], [2, 0]])
        parent = JointPolicy(44, packets, hidden_width=16, temperature=.65)
        vocabulary = torch.tensor([[0, 0], [0, 1], [1, 1], [2, 0]])
        shared = torch.tensor([0, 2, 3])
        actor = warm_actor(parent, 89, vocabulary, shared)
        state = torch.randn(16, 89)
        torch.testing.assert_close(actor(state)[:, shared], parent(state[:, :44]), atol=1e-6, rtol=1e-5)
        self.assertEqual(actor.temperature, parent.temperature)
        self.assertTrue(torch.equal(actor.network[0].weight[:, 44:], torch.zeros(16, 45)))

    def test_continuation_keeps_teacher_initial_and_new_demonstration_packets(self):
        parent = JointPolicy(44, torch.tensor([[0, 0], [2, 0]]), hidden_width=8)
        initial = JointPolicy(89, torch.tensor([[1, 1], [2, 0]]), hidden_width=8)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            torch.save({"packets": torch.tensor([[1, 1], [3, 0]]), "observations": torch.zeros((2, 89)),
                        "families": torch.tensor([0, 2]), "layout": "clearance_3d"}, directory / "dataset.pt")
            _, labels, _, _, vocabulary, inherited, starting = face_data(
                directory, "clearance_3d", parent, initial, [torch.tensor([[4, 0]])],
            )
        torch.testing.assert_close(vocabulary[inherited], parent.actions)
        torch.testing.assert_close(vocabulary[starting], initial.actions)
        torch.testing.assert_close(vocabulary[labels], torch.tensor([[1, 1], [3, 0]]))
        torch.testing.assert_close(vocabulary[-1], torch.tensor([4, 0]))

    def test_widening_and_adding_residual_blocks_preserves_trained_logits(self):
        packets = torch.tensor([[0, 0], [2, 0]])
        parent = JointPolicy(44, packets, hidden_width=8, residual_blocks=1)
        with torch.no_grad():
            parent.network[4].project.weight.normal_(std=.1)
        actor = warm_actor(parent, 89, packets, torch.arange(2), hidden_width=12, residual_blocks=2)
        states = torch.randn(16, 89)
        torch.testing.assert_close(actor(states), parent(states[:, :44]))
        actor(states).sum().backward()
        self.assertGreater(float(actor.network[5].project.weight.grad.abs().sum()), 0.)
        with self.assertRaisesRegex(ValueError, "contain the parent's"):
            warm_actor(actor, 89, packets, torch.arange(2), residual_blocks=1)

    def test_residual_and_obstacle_parameters_round_trip_through_ppo(self):
        width = 197

        def expanded_env():
            return gym.wrappers.TransformObservation(gym.make("CartPole-v1"),
                                                     lambda row: np.pad(row, (0, width - len(row))),
                                                     gym.spaces.Box(-np.inf, np.inf, (width,), np.float32))

        env = DummyVecEnv([expanded_env] * 4)
        self.addCleanup(env.close)
        actor = JointPolicy(width, torch.tensor([[0, 0], [2, 0]]), hidden_width=8, temperature=.65,
                            residual_blocks=2, obstacle_branches=1)
        with torch.no_grad():
            actor.network[4].project.weight.normal_(std=.1)
            actor.network[0].branches[0].project.weight.normal_(std=.1)
        model = joint_ppo(actor, env, SimpleNamespace(seed=3, lr=.0001, entropy=.001, rollout_steps=128, gae_lambda=.98))
        self.assertEqual(model.n_steps, 128)
        self.assertEqual(model.gae_lambda, .98)
        states = torch.randn(16, width)
        torch.testing.assert_close(export_joint(actor, model.policy)(states), actor(states) / actor.temperature)
        parameters = {id(parameter) for group in model.policy.optimizer.param_groups for parameter in group["params"]}
        network = model.policy.mlp_extractor.policy_net
        residual = network[4]
        self.assertTrue(all(id(parameter) in parameters for parameter in residual.parameters()))
        self.assertTrue(all(id(parameter) in parameters for parameter in network[0].branches.parameters()))

    def test_trained_residual_actor_reflects_and_reloads(self):
        actions = torch.tensor([[0, 1, 0, 0, 0, 4, 0], [0, 2, 0, 0, 0, 2, 0]])
        actor = JointPolicy(197, actions, hidden_width=8, residual_blocks=2)
        with torch.no_grad():
            actor.network[4].project.weight.normal_(std=.1)
            actor.network[5].project.weight.normal_(std=.1)
        columns, signs = observation_reflection(197)
        states = torch.randn(16, 197)
        mirror = states[:, columns] * torch.tensor(signs)
        expected = (actor(states) + actor(mirror)[:, action_reflection(actions)]) * .5
        folded = fold_reflection(actor)
        torch.testing.assert_close(folded(states), expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "folded.pt"
            folded.save(path)
            restored = JointPolicy.load(path)
        self.assertEqual(restored.residual_blocks, 2)
        torch.testing.assert_close(restored(states), expected)

    def test_shared_obstacle_encoder_warms_and_folds_for_both_layouts(self):
        actions = torch.tensor([[0, 1, 0, 0, 0, 4, 0], [0, 2, 0, 0, 0, 2, 0]])
        parent = JointPolicy(103, actions, hidden_width=8)
        for width in (197, 269):
            with self.subTest(width=width):
                states = torch.randn(16, width)
                actor = warm_actor(parent, width, actions, torch.arange(2), obstacle_encoder=True)
                torch.testing.assert_close(actor(states), parent(states[:, :103]))
                with torch.no_grad():
                    actor.network[0].branches[0].project.weight.normal_(std=.1)
                expanded = warm_actor(actor, width, actions, torch.arange(2), hidden_width=12)
                torch.testing.assert_close(expanded(states), actor(states))
                columns, signs = observation_reflection(width)
                mirror = states[:, columns] * torch.tensor(signs)
                expected = (actor(states) + actor(mirror)[:, action_reflection(actions)]) * .5
                folded = fold_reflection(actor)
                self.assertEqual(folded.obstacle_branches, 2)
                torch.testing.assert_close(folded(states), expected)

    def test_ppo_continuation_adds_rehearsal_packets_and_keeps_inherited_logits(self):
        initial = JointPolicy(89, torch.tensor([[0, 0], [2, 0]]), hidden_width=8, temperature=.7)
        expanded = extend_vocabulary(initial, torch.tensor([[1, 1], [2, 0]]))
        states = torch.randn(8, 89)
        torch.testing.assert_close(expanded(states)[:, [0, 2]], initial(states))
        torch.testing.assert_close(expanded.actions, torch.tensor([[0, 0], [1, 1], [2, 0]]))
        self.assertEqual(expanded.temperature, .7)

    def test_packed_action_vocabulary_has_exact_row_order_and_inverse_labels(self):
        generator = torch.Generator().manual_seed(21)
        rows = torch.randint(0, 8, (256, 7), generator=generator)
        parts = (rows[23:50], rows, rows[:0])
        expected, indices = torch.unique(torch.cat(parts), dim=0, sorted=True, return_inverse=True)
        vocabulary, labels = packet_vocabulary(*parts)
        torch.testing.assert_close(vocabulary, expected)
        torch.testing.assert_close(labels, indices)

    def test_course_deck_releases_stale_replays_and_their_guides(self):
        rows = [{"jump_count": 4, "course_sha256": key, "family": "wall_wrap", "canonical_geometry_sha256": key,
                 "course_file": "course.json", "replay_file": "replay.json", "replay_sha256": key}
                for key in "abc"]
        deck = CourseDeck(rows, 1, use_flank_guides=True)
        with (patch("campaign_ppo.COURSE_CACHE_SIZE", 2), patch("campaign_ppo.bytes_at", return_value=b"{}"),
              patch("campaign_ppo.add_witness"), patch("campaign_ppo.flank_guides", return_value={0: [1., 2.]})):
            _, first = deck.materialize(rows[0])
            deck.materialize(rows[1])
            self.assertIs(deck.materialize(rows[0])[1], first)
            deck.materialize(rows[2])
            self.assertEqual(list(deck.cache), ["a", "c"])
            self.assertEqual(set(deck.guide_points), {"a", "c"})

    def test_live_family_focus_preserves_ordinary_and_other_obstacle_coverage(self):
        families = ("ordinary", "beam_takeoff", "connected_strange", "low_ceiling", "wall_wrap", "neo_left", "neo_right")
        rows = [{"jump_count": 5, "course_sha256": family, "family": family, "canonical_geometry_sha256": family}
                for family in families]
        deck = CourseDeck(rows, 1, focus_family="neo_left", focus_fraction=.5)
        counts = Counter(row["family"] for row in deck.draw(20, .4, 0))
        self.assertEqual(counts["ordinary"], 8)
        self.assertEqual(counts["neo_left"], 6)
        self.assertEqual(set(counts), set(families))

    def test_route_data_provides_exact_prefixes_for_both_matched_controls(self):
        states = torch.randn(4, 103)
        data = {"observations": states, "layout": "clearance_3d_route"}
        prefix = observation_prefix(data, "clearance")
        torch.testing.assert_close(prefix, states[:, :44])
        self.assertEqual(states.untyped_storage().data_ptr(), prefix.untyped_storage().data_ptr())
        torch.testing.assert_close(observation_prefix(data, "clearance_3d"), states[:, :89])
        with self.assertRaisesRegex(ValueError, "requested clearance observation prefix"):
            observation_prefix({"observations": states[:, :89], "layout": "clearance_3d"}, "clearance_3d_route")

    def test_teacher_rehearsal_targets_use_effective_temperature_and_packet_order(self):
        teacher = JointPolicy(44, torch.tensor([[2, 0], [0, 0]]), hidden_width=8, temperature=.55)
        actor = JointPolicy(89, torch.tensor([[0, 0], [1, 1], [2, 0]]), hidden_width=8)
        states = torch.randn(3, 89)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.pt"
            teacher.save(path)
            indices, expected, inherited = teacher_targets(path, actor, states, torch.tensor([0, 3, 0]))
        self.assertEqual(indices.tolist(), [0, 2])
        self.assertEqual(inherited.tolist(), [2, 0])
        torch.testing.assert_close(expected, (teacher(states[indices, :44]) / teacher.temperature).softmax(dim=-1))

    def test_jump_decision_loss_uses_total_packet_mass_and_both_labels(self):
        logits = torch.tensor([[1., 2., 3.]]).log().repeat(2, 1).requires_grad_()
        loss = jump_decision_loss(logits, torch.tensor([1, 0]), torch.tensor([False, True, True]))
        torch.testing.assert_close(loss, -torch.tensor([5 / 6, 1 / 6]).log().mean())
        loss.backward()
        self.assertGreater(logits.grad[0, 0], 0.)
        self.assertLess(logits.grad[1, 0], 0.)

    def test_neo_distillation_keeps_both_sides_and_remaps_teacher_packets(self):
        actor = JointPolicy(44, torch.tensor([[2, 0], [0, 0]]), hidden_width=8, temperature=.65)
        states = torch.randn(4, 89)
        logits = torch.randn(4, 3, requires_grad=True)
        families = torch.tensor([0, 3, 4, 2])
        indices = torch.tensor([2, 0])
        teachers = [(torch.tensor(SPECIALIST_FAMILIES["neo"]), actor, indices)]
        loss = specialist_loss(logits, states, families, teachers)
        expected = (actor(states[1:3, :44]) / actor.temperature).softmax(-1)
        targets = logits[1:3].log_softmax(-1)[:, indices]
        torch.testing.assert_close(loss, torch.nn.functional.kl_div(targets, expected, reduction="batchmean"))
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in actor.parameters()))
        self.assertEqual(logits.grad[[0, 3]].abs().sum().item(), 0.)

    def test_neo_transfer_tags_track_physical_side_and_mask_unannotated_rows(self):
        witnesses = [{"replay_sha256": "l", "family": "neo_left"}, {"replay_sha256": "r", "family": "neo_right"}]
        with TemporaryDirectory() as directory:
            shard = Path(directory)
            leaf = json.dumps({"label_ticks": 6, "source_training": witnesses}).encode()
            (shard / "config.json").write_bytes(leaf)
            log = [dict(row, mirrored=mirrored, label_ticks=1 if mirrored else 2)
                   for row in witnesses for mirrored in (False, True)]
            (shard / "demonstrations.jsonl").write_text("\n".join(map(json.dumps, log)) + "\n", encoding="utf-8")
            config = {"merged_archives": [{"path": str(shard), "config_sha256": sha256(leaf).hexdigest(), "label_ticks": 6}]}
            families = torch.tensor([0, 3, 2, 3, 3, 3, 4, 4, 4])
            challenges = torch.tensor([False, True, False, True, False, True, False, True, True])
            tags = neo_specialist_tags(shard, config, families, challenges)
        self.assertEqual(tags.tolist(), [0, -1, 2, 3, -1, 4, -1, 4, 3])

    def test_compound_teachers_share_the_same_sites_and_choose_embedded_families(self):
        with TemporaryDirectory() as directory:
            shard = Path(directory)
            replay = shard / "witness.json"
            trace = {"frames": [{"tick": i} for i in range(7)], "excluded_imitation_ticks": [2]}
            replay.write_text(json.dumps(trace), encoding="utf-8")
            checksum = sha256(replay.read_bytes()).hexdigest()
            row = {"family": "connected_strange", "replay_file": str(replay), "replay_sha256": checksum,
                   "verified_jumps": [{"landing_tick": tick} for tick in (2, 4, 6)],
                   "challenge": {"sequence": [{"jump": 1, "family": "wall_wrap"}, {"jump": 3, "family": "neo_left"}]}}
            config = {"label_ticks": 10, "source_training": [row]}
            log = [dict(family=row["family"], replay_sha256=checksum, mirrored=mirrored, label_ticks=5)
                   for mirrored in (False, True)]
            (shard / "demonstrations.jsonl").write_text("\n".join(map(json.dumps, log)) + "\n", encoding="utf-8")
            families = torch.full((10,), 6)
            whole = compound_specialist_tags(shard, config, families, "course")
            by_obstacle = compound_specialist_tags(shard, config, families, "obstacle")
        self.assertEqual(whole.tolist(), [6, -1, -1, 6, 6] * 2)
        self.assertEqual(by_obstacle.tolist(), [2, -1, -1, 3, 3] * 2)

    def test_prior_rehearsal_uses_the_initial_distribution_on_obstacle_rows(self):
        actor = JointPolicy(4, torch.tensor([[0, 0], [2, 0]]), hidden_width=8, temperature=.53)
        env = DummyVecEnv([lambda: gym.make("CartPole-v1")])
        self.addCleanup(env.close)
        model = joint_ppo(actor, env, SimpleNamespace(seed=5, lr=.0001, entropy=.001, rollout_steps=256))
        optimizer = torch.optim.SGD(model.policy.parameters(), lr=0.)
        state = torch.full((1, 4), .3)
        with torch.no_grad():
            model.policy.action_net.bias[0].add_(.6)
            expected = (actor(state) / actor.temperature).softmax(-1)
            logits = export_joint(actor, model.policy)(state).log_softmax(-1)
            kl = torch.nn.functional.kl_div(logits, expected, reduction="batchmean")
        fixed = (model.policy, optimizer, state, torch.tensor([0]), torch.tensor([3]), torch.ones(1),
                 1, torch.Generator().manual_seed(11))
        loss, teacher_kl, prior_kl, live_kl = rehearsal(*fixed)
        self.assertIsNone(teacher_kl)
        self.assertIsNone(prior_kl)
        self.assertIsNone(live_kl)
        penalized, _, measured, _ = rehearsal(*fixed, prior=actor, prior_kl=.8)
        self.assertAlmostEqual(measured, kl.item(), places=6)
        self.assertAlmostEqual(penalized, loss + .8 * measured, places=6)
        penalized, _, measured_prior, measured_live = rehearsal(
            *fixed, prior=actor, live_obs=state, live_rng=torch.Generator().manual_seed(12), live_prior_kl=.8,
        )
        self.assertIsNone(measured_prior)
        self.assertAlmostEqual(measured_live, kl.item(), places=6)
        self.assertAlmostEqual(penalized, loss + .8 * measured_live, places=6)
        self.assertTrue(all(parameter.grad is None for parameter in actor.parameters()))

    def test_critic_warmup_excludes_only_actor_parameters(self):
        source = JointPolicy(4, torch.tensor([[0, 0], [2, 0]]), hidden_width=8)
        env = DummyVecEnv([lambda: gym.make("CartPole-v1")])
        self.addCleanup(env.close)
        model = joint_ppo(source, env, SimpleNamespace(seed=5, lr=.0001, entropy=.001, rollout_steps=256))
        policy = model.policy
        actor_parameters = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
        set_actor_updates(policy, False)
        values, log_probs, _ = policy.evaluate_actions(torch.rand(5, 4), torch.zeros(5, dtype=torch.long))
        (values.square().mean() - log_probs.mean()).backward()
        self.assertTrue(all(parameter.grad is None for parameter in actor_parameters))
        self.assertIsNotNone(policy.value_net.weight.grad)
        set_actor_updates(policy, True)
        _, log_probs, _ = policy.evaluate_actions(torch.rand(5, 4), torch.zeros(5, dtype=torch.long))
        log_probs.sum().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in actor_parameters))

    def test_weight_average_requires_matched_packet_order_and_retains_temperature(self):
        vocabulary = torch.tensor([[0, 0], [2, 0]])
        first = JointPolicy(44, vocabulary, hidden_width=8, temperature=.8)
        second = JointPolicy(44, vocabulary, hidden_width=8, temperature=.8)
        expected = [(a + b) * .5 for a, b in zip(first.parameters(), second.parameters(), strict=True)]
        combined = mean_actor([first, second])
        for parameter, average in zip(combined.parameters(), expected, strict=True):
            torch.testing.assert_close(parameter, average)
        self.assertEqual(combined.temperature, .8)
        expected = [.75 * a + .25 * b for a, b in zip(combined.parameters(), second.parameters(), strict=True)]
        weighted = mean_actor([combined, second], [3, 1])
        for parameter, average in zip(weighted.parameters(), expected, strict=True):
            torch.testing.assert_close(parameter, average)
        second.actions = vocabulary.flip(0)
        with self.assertRaisesRegex(ValueError, "same widths, temperature and action vocabulary"):
            mean_actor([first, second])

    def test_logit_fusion_preserves_independent_residual_and_obstacle_paths(self):
        packets = torch.tensor([[0, 0], [2, 0]])
        first = JointPolicy(197, packets, hidden_width=8, temperature=.5, obstacle_branches=1)
        second = JointPolicy(197, torch.tensor([[2, 0], [0, 0], [1, 1]]), hidden_width=12,
                             temperature=.8, residual_blocks=2)
        with torch.no_grad():
            first.network[0].branches[0].project.weight.normal_(std=.1)
            second.network[4].project.weight.normal_(std=.1)
            second.network[5].project.weight.normal_(std=.1)
        states = torch.randn(16, 197)
        expected = .4 * first(states) / first.temperature + .6 * second(states)[:, [1, 0]] / second.temperature
        with self.assertRaisesRegex(ValueError, "matching action vocabularies"):
            fused_actor([first, second], [2, 3])
        actor = fused_actor([first, second], [2, 3], common_actions=True)
        self.assertEqual(actor.hidden_width, 20)
        self.assertEqual(actor.temperature, 1.)
        torch.testing.assert_close(actor(states), expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fused.pt"
            actor.save(path)
            torch.testing.assert_close(JointPolicy.load(path)(states), expected)

    def test_rehearsal_has_fixed_ordinary_mass_and_equal_obstacle_family_mass(self):
        families = torch.tensor([0] * 47 + [1] * 21 + [3] * 4 + [6] * 2)
        weights = family_weights(families, .55)
        self.assertAlmostEqual(float(weights[families == 0].sum()), .55)
        for family in (1, 3, 6):
            self.assertAlmostEqual(float(weights[families == family].sum()), .15)

    def test_rehearsal_emphasizes_obstacle_approach_without_changing_family_mass(self):
        families = torch.tensor([0, 0, 1, 1, 1, 1])
        challenges = torch.tensor([False, False, True, True, False, False])
        weights = family_weights(families, .6, challenges, 3.)
        self.assertAlmostEqual(float(weights[families == 0].sum()), .6)
        self.assertAlmostEqual(float(weights[challenges].sum()), .3)
        self.assertAlmostEqual(float(weights[(families == 1) & ~challenges].sum()), .1)

    def test_launch_weight_favors_grounded_unusual_jumps_at_fixed_family_mass(self):
        families = torch.tensor([0, 0, 1, 1, 1, 1])
        actions = torch.tensor([[1, 0, 0, 1, 0, 3, 0], [1, 0, 1, 1, 0, 3, 0]])
        labels = torch.tensor([0, 1, 0, 1, 1, 0])
        observations = torch.zeros((len(labels), 44))
        observations[:, 3] = torch.tensor([1, 1, 1, 1, 0, 0])
        challenges = torch.tensor([False, False, True, True, True, True])
        weights = demonstration_weights(observations, actions, labels, families, challenges, .6, 2., 3.)
        torch.testing.assert_close(weights, torch.tensor([.3, .3, .4/6, .2, .4/6, .4/6], dtype=torch.float64))

    def test_recovery_archive_share_preserves_family_mass(self):
        families = torch.tensor([0, 1, 1, 2, 1, 3])
        weights = family_weights(families, .6)
        config = {"merged_archives": [{"label_ticks": 4}, {"label_ticks": 2}]}
        mixed = last_archive_weights(weights, families, config, .25)
        torch.testing.assert_close(torch.bincount(families, weights=mixed), torch.bincount(families, weights=weights))
        self.assertAlmostEqual(.25, float(mixed[4] / mixed[families == 1].sum()))
        with self.assertRaisesRegex(ValueError, "two nonempty"):
            last_archive_weights(weights, families, {}, .25)

    def test_reflection_loss_favors_consistent_packet_distributions(self):
        packets = torch.tensor([[0, 1, 0, 0, 0, 4, 0], [0, 2, 0, 0, 0, 2, 0]])
        mapping = reflection_map(44, packets)
        states = torch.zeros((8, 44))
        states[:, 0] = 1.

        def symmetric(rows):
            return torch.stack((rows[:, 0], -rows[:, 0]), dim=-1)

        torch.testing.assert_close(reflection_loss(symmetric, states, symmetric(states), mapping), torch.tensor(0.))
        asymmetry = torch.tensor(.5, requires_grad=True)

        def asymmetric(rows):
            return symmetric(rows) + torch.stack((asymmetry.expand(len(rows)), torch.zeros(len(rows))), dim=-1)

        loss = reflection_loss(asymmetric, states, asymmetric(states), mapping)
        loss.backward()
        self.assertGreater(float(loss.detach()), 0.)
        self.assertGreater(float(asymmetry.grad), 0.)

    def test_challenge_windows_cover_each_sequence_element_after_prior_landing(self):
        row = {"verified_jumps": [{"landing_tick": tick} for tick in (8, 16, 24, 32)],
               "challenge": {"jump": 1, "sequence": [{"jump": 1}, {"jump": 4}]}}
        trace = {"frames": [{"tick": tick} for tick in range(33)], "excluded_imitation_ticks": [5, 30]}
        mask = challenge_frames(row, trace, 30)
        self.assertEqual(mask.sum(), 18)
        self.assertTrue(mask[0] and mask[-1])
        self.assertFalse(mask[12])

    def test_selection_requires_ordinary_and_unusual_progress_when_present(self):
        extreme = {"ordinary": [1., 1., 1.], "neo_left": [0., 0., 0.]}
        shared = {"ordinary": [.5, .5, .5], "neo_left": [.4, .3, .6]}
        self.assertEqual(selection_key(extreme), 0.)
        self.assertGreater(selection_key(shared), .4)

    def test_development_reader_rejects_final_manifest_before_opening_path(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            path.write_text(json.dumps({"schema": 1, "split": "final", "courses": [{"path": "absent"}]}),
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires a nonempty development suite"):
                read_development(path)

    def test_course_rotation_uses_distinct_templates_within_family_queue(self):
        rows = [{"id": f"{family}-{index}", "jump_count": 5, "family": family,
                 "course_sha256": f"{family}-{index}", "canonical_geometry_sha256": f"{family}-{index}"}
                for family in ("ordinary", "wall_wrap", "neo_left") for index in range(4)]
        deck = CourseDeck(rows, 12)
        first = deck.draw(4, .5, 0)
        second = deck.draw(4, .5, 1)
        self.assertEqual([row["family"] for row in first], ["ordinary", "ordinary", "wall_wrap", "neo_left"])
        self.assertEqual(len({row["id"] for row in first + second}), 8)

    def test_short_curriculum_and_practice_group_mix_are_opt_in(self):
        short = {"id": "opening", "jump_count": 2, "family": "neo_left",
                 "course_sha256": "file", "canonical_geometry_sha256": "geometry"}
        with self.assertRaisesRegex(ValueError, "at least 4 jumps"):
            CourseDeck([short], 12)
        self.assertTrue(all(case == short for case in CourseDeck([short], 12, minimum_jumps=2).draw(4, .5, 0)))
        slots = 8
        for rotation in range(slots):
            roles = [group_role(index, rotation, slots, .75) for index in range(slots)]
            self.assertEqual((6, 1), tuple(map(sum, zip(*roles, strict=True))))
        self.assertEqual(6, sum(group_role(0, rotation, slots, .75)[0] for rotation in range(slots)))
        self.assertEqual([(True, False), (True, False), (False, False), (False, True)],
                         [group_role(index, 0, 4, None) for index in range(4)])

    def test_short_sampling_draws_drills_without_displacing_other_families(self):
        one = {"id": "opening", "jump_count": 2, "family": "neo_left",
               "course_sha256": "short", "canonical_geometry_sha256": "short"}
        full = {**one, "id": "full", "jump_count": 10, "course_sha256": "full",
                "canonical_geometry_sha256": "full"}
        wall = {**full, "id": "wall", "family": "wall_wrap", "course_sha256": "wall",
                "canonical_geometry_sha256": "wall"}
        deck = CourseDeck([one, full, wall], 12, minimum_jumps=2, short_course_fraction=1.)
        self.assertEqual(["wall", "opening", "wall", "opening"], [row["id"] for row in deck.draw(4, .5, 0)])
        self.assertEqual(["opening", "wall", "opening", "wall"], [row["id"] for row in deck.draw(4, .5, 1)])

    def test_priority_draw_is_within_family_and_requires_an_eligible_training_course(self):
        rows = [{"id": name, "family": family, "jump_count": 5,
                 "course_sha256": name, "canonical_geometry_sha256": name}
                for name, family in (("wall-primary", "wall_wrap"), ("wall-hard", "wall_wrap"), ("beam", "beam_takeoff"))]
        deck = CourseDeck(rows, 12, priority=["wall-hard"], priority_fraction=1.)
        self.assertEqual(["wall-hard", "beam", "wall-hard", "beam"], [row["id"] for row in deck.draw(4, .5, 0)])
        with self.assertRaisesRegex(ValueError, "outside the eligible training deck"):
            CourseDeck(rows, 12, priority=["outside"], priority_fraction=1.)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "priority.jsonl"
            path.write_text('{"split":"development","canonical_geometry_sha256":"wall-hard"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training rows"):
                read_priority_manifest(path)

    def test_archived_start_keeps_complete_action_prefix_and_arrival_state(self):
        raw = json.dumps({"id": "test", "route": {"targets": [{"x": -4, "y": 4, "z": 0}]}})
        launch = {"action": [1, 0, 1, 1], "crouch": False, "heading": 3, "landed_on": None}
        arrived = {"action": [1, 0, 0, 1], "crouch": False, "heading": 4, "landed_on": [-4, 4, 0],
                   "position": [-3.7, 5., .5], "velocity": [.2, 0., .02], "yaw": 2.}
        archive = ArrivalArchive()
        add_witness(archive, raw, {"course": "test", "world_seed": 19, "action_version": 7,
                                   "frames": [{}, launch, arrived, {"status": "success"}]})
        (entry,) = archive.at(1)
        self.assertEqual(entry.seed, 19)
        self.assertEqual(entry.actions, ((1, 0, 1, 1, 0, 3), (1, 0, 0, 1, 0, 4)))
        self.assertEqual(entry.state, (-3.7, 5., .5, .2, 0., .02, 2.))

    def test_pose_perturbation_rotates_with_spawn_yaw(self):
        raw = json.dumps({"spawn": {"position": [2., 7., 3.], "yaw": 90.}})
        spawn = json.loads(offset_spawn(raw, (.2, -.1, 15.)))["spawn"]
        self.assertEqual(spawn["yaw"], 105.)
        self.assertEqual(spawn["position"], [2.1, 7., 3.2])

    def test_archive_includes_opening_and_final_approaches_at_the_correct_stage(self):
        raw = b'{"id":"test","route":{"targets":[{"x":4,"y":63,"z":0}]}}'
        frames = [
            {"action": [1, 0, 0, 1], "crouch": False, "heading": 3,
             "position": [tick * .2, 64., .5], "velocity": [.2, 0., 0.], "yaw": 0.,
             "status": "running" if tick < 10 else "success", "grounded": True,
             "landed_on": [4, 63, 0] if tick == 5 else None}
            for tick in range(11)
        ]
        trace = {"course": "test", "world_seed": 11, "action_version": 7, "frames": frames}
        row = {"verified_jumps": [{"takeoff_tick": 4, "landing_tick": 5}, {"takeoff_tick": 10, "landing_tick": 10}],
               "challenge": {"jump": 1, "sequence": [{"jump": 1}, {"jump": 2}]},
               "teacher_first_tick": 3, "failure": {"jump": 1}}
        checkpoints = approach_checkpoints(row, trace)
        self.assertEqual({1: 0, 2: 0, 7: 1}, checkpoints)
        archive = ArrivalArchive()
        add_witness(archive, raw, trace, checkpoints=checkpoints)
        self.assertEqual([1, 2], [len(entry.actions) for entry in archive.at(0)])
        self.assertEqual([5, 7], [len(entry.actions) for entry in archive.at(1)])
        with self.assertRaisesRegex(ValueError, "invalid archived approach"):
            add_witness(ArrivalArchive(), raw, trace, checkpoints={7: 0})

    def test_flank_reward_uses_witness_crossing_and_cannot_pay_for_backtracking(self):
        row = {"verified_jumps": [{"takeoff_tick": 1, "landing_tick": 4}],
               "challenge": {"jump": 1, "family": "wall_wrap", "obstacle": [[0, 64, 2], [0, 65, 2]],
                             "forward_axis": [0, 1]}}
        points = [[.5, 64., .5], [1., 65., 1.], [1.8, 65., 2.52], [1.6, 65., 3.], [.5, 64., 4.]]
        self.assertEqual({0: [1.8, 2.52]}, flank_guides(row, {"frames": [{"position": point} for point in points]}))

        batch = object.__new__(StagedBatch)
        batch.num_envs = 1
        batch.stage_count = 2
        batch.passed = np.array([0])
        batch.flank_guides = np.array([[2., 0.], [5., 0.]])
        batch.flank_closest = np.array([2.])
        active, unchanged = np.array([True]), np.array([False])
        for x, expected in ((1., 1.), (.5, 0.), (1., 0.), (2., 1.)):
            gained = batch._flank_progress(np.array([[x, 64., 0.]]), active, unchanged)
            np.testing.assert_array_equal(gained, [expected])
        batch.passed[0] = 1
        np.testing.assert_array_equal(batch._flank_progress(np.array([[3., 64., 0.]]), active, active), [0.])
        np.testing.assert_array_equal(batch.flank_closest, [2.])
        np.testing.assert_array_equal(batch._flank_progress(np.array([[4., 64., 0.]]), active, unchanged), [1.])

    def test_horizontal_contact_charge_is_bounded_by_annotated_stage(self):
        batch = object.__new__(StagedBatch)
        batch._native = SimpleNamespace(horizontal_contacts=lambda: [True, True, True])
        batch.contact_stages = np.array([True, False, True])
        batch.contact_seen = np.zeros(3, dtype=bool)
        batch.contact_charges = 0
        batch.contact_visits = 0
        batch.passed = np.array([2, 1, 2])
        batch.depth = 3
        stages = np.array([0, 1, 2])
        active = np.array([True, True, False])
        unchanged = np.zeros(3, dtype=bool)
        np.testing.assert_array_equal(batch._charge_contacts(stages, active, unchanged), [True, False, False])
        np.testing.assert_array_equal(batch._charge_contacts(stages, active, unchanged), [False, False, False])
        np.testing.assert_array_equal(batch._charge_contacts(stages, active, np.array([True, False, False])),
                                      [False, False, False])
        np.testing.assert_array_equal(batch._charge_contacts(np.array([2, 1, 2]), active, unchanged),
                                      [True, False, False])
        self.assertEqual(2, batch.contact_charges)
        self.assertEqual(1, batch.contact_visits)

    def test_wall_contact_scope_preserves_neo_approach_contacts(self):
        connected = {"challenge": {"sequence": [{"jump": 1, "family": "low_ceiling"},
                                                 {"jump": 3, "family": "wall_wrap"},
                                                 {"jump": 5, "family": "neo_left"}]}}
        self.assertEqual([2, 4], annotated_contact_stages(connected, "all"))
        self.assertEqual([2], annotated_contact_stages(connected, "wall"))

    def test_wall_launch_credits_only_the_first_native_jump_on_annotated_stages(self):
        batch = StagedBatch.__new__(StagedBatch)
        batch.num_envs = 4
        batch.wall_launch_stages = np.array([True, False])
        batch.wall_launch_axes = np.array([np.eye(2), np.zeros((2, 2))])
        batch.wall_launched = np.zeros(4, dtype=bool)
        active = np.ones(4, dtype=bool)
        gained = np.zeros(4, dtype=bool)
        stages = np.array([0, 0, 0, 1])
        info = {"jumped": active, "velocity": np.array([[.18, .42, .10], [-.18, .42, .10], [.09, .42, .05], [.18, .42, .10]])}
        np.testing.assert_allclose(batch._wall_launch_bonus(info, stages, active, gained), [1., 0., .25, 0.])
        np.testing.assert_array_equal(batch._wall_launch_bonus(info, stages, active, gained), [0., 0., 0., 0.])
        gained[0] = True
        np.testing.assert_array_equal(batch._wall_launch_bonus(info, stages, active, gained), [0., 0., 0., 0.])
        gained[0] = False
        np.testing.assert_array_equal(batch._wall_launch_bonus(info, stages, active, gained), [1., 0., 0., 0.])

    def test_annotated_walkoff_charges_only_a_grounded_departure_without_jump(self):
        batch = StagedBatch.__new__(StagedBatch)
        batch.walkoff_stages = np.array([True, False])
        batch.walkoff_seen = np.zeros(5, dtype=bool)
        stages = np.array([0, 0, 0, 0, 1])
        active = np.ones(5, dtype=bool)
        gained = np.array([False, False, False, True, False])
        was_grounded = np.array([True, True, False, True, True])
        grounded = np.zeros(5, dtype=bool)
        jumped = np.array([False, True, False, False, False])
        args = (stages, active, gained, was_grounded, grounded, jumped)
        np.testing.assert_array_equal(batch._charge_walkoffs(*args), [True, False, False, False, False])
        np.testing.assert_array_equal(batch._charge_walkoffs(*args), [False] * 5)
        gained[0] = True
        np.testing.assert_array_equal(batch._charge_walkoffs(*args), [False] * 5)
        gained[0] = False
        np.testing.assert_array_equal(batch._charge_walkoffs(*args), [True, False, False, False, False])

    def test_ppo_rotates_to_a_feasible_pose_and_can_reduce_unusual_progress(self):
        rows = [{"id": str(index), "family": "wall_wrap", "jump_count": 5,
                 "canonical_geometry_sha256": str(index)} for index in range(4)]
        raw = b'{"spawn":{"position":[0.5,64,0.5],"yaw":0}}'
        deck = SimpleNamespace(draw=lambda *_: rows, materialize=lambda _: (raw, None), priority=set(),
                               rng=SimpleNamespace(randint=lambda *_: 3))
        args = SimpleNamespace(groups=4, ordinary_fraction=.5, live_ordinary_fraction=None,
                               training_slots=4, layout="clearance", spawn_jitter_scale=1.5,
                               seed=11, lookback=2, launch=.1, progress=.06, unusual_progress_scale=.25,
                               landing=.18, fall=.13, practice_probability=.7, practice_group_fraction=None,
                               flank_weight=0., arrival_disturbance=0., contact_penalty=0., track_contacts=False,
                               challenge_reward=0., wall_launch_weight=0., walkoff_penalty=0.)
        batch = SimpleNamespace(set_depth=lambda _: None, close=lambda: None)
        blocked = ValueError("the standing player hitbox intersects course geometry")
        with (ExitStack() as stack,
              patch("campaign_ppo.batch_for", side_effect=[batch, batch, batch, blocked, batch]) as create,
              patch("campaign_ppo.MixedStagedBatch")):
            _, groups = rotation_batch(stack, deck, 0, args, None)
        first, second = (tuple(1.5 * value for value in pose) for pose in POSES[:2])
        self.assertEqual([first], groups[-1]["rejected_poses"])
        self.assertEqual(second, groups[-1]["pose"])
        self.assertAlmostEqual(.015, groups[-1]["progress_weight"])
        self.assertAlmostEqual(.015, create.call_args.kwargs["progress_weight"])

    def test_obstacle_arrival_scope_excludes_ordinary_and_opening_jumps(self):
        challenges = (None, {"jump": 1}, {"sequence": [{"jump": 1}, {"jump": 3}, {"jump": 5}]})
        rows = [{"id": str(index), "family": "ordinary" if challenge is None else "wall_wrap",
                 "jump_count": 5, "challenge": challenge, "canonical_geometry_sha256": str(index)}
                for index, challenge in enumerate(challenges)]
        raw = b'{"spawn":{"position":[0.5,64,0.5],"yaw":0}}'
        deck = SimpleNamespace(draw=Mock(return_value=rows), materialize=lambda _: (raw, None), priority=set())
        args = SimpleNamespace(groups=3, ordinary_fraction=.5, live_ordinary_fraction=.3,
                               training_slots=4, layout="clearance", spawn_jitter_scale=1.,
                               seed=11, lookback=2, launch=.1, progress=.06, unusual_progress_scale=.25,
                               landing=.18, fall=.13, practice_probability=.7, practice_group_fraction=0.,
                               flank_weight=0., arrival_disturbance=.35, arrival_scope="obstacles",
                               contact_penalty=0., track_contacts=False, challenge_reward=0., wall_launch_weight=0.,
                               walkoff_penalty=0.)
        batch = SimpleNamespace(set_depth=lambda _: None, close=lambda: None)
        with (ExitStack() as stack, patch("campaign_ppo.batch_for", return_value=batch) as create,
              patch("campaign_ppo.MixedStagedBatch")):
            _, groups = rotation_batch(stack, deck, 0, args, None)
        self.assertEqual([0., 0., .35], [group["arrival_disturbance"] for group in groups])
        self.assertEqual([2, 4], create.call_args.kwargs["arrival_stages"])
        deck.draw.assert_called_once_with(3, .3, 0)


if __name__ == "__main__":
    unittest.main()

"""Refine a shared Action v7 actor with native PPO and balanced rehearsal."""

import argparse
from collections import OrderedDict, defaultdict, deque
from contextlib import ExitStack, closing
import json
from math import cos, radians, sin
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from campaign_training import (CLEARANCE_WIDTH, FAMILIES, LAYOUTS, LAYOUT_WIDTHS, add_dev_arguments, assess, bytes_at,
                               clearance_teacher_rows,
                               dataset_digest, dataset_rng, demonstration_weights, last_archive_weights, observation_prefix,
                               packet_vocabulary, read_development, reflection_loss, reflection_map, resources_for,
                               runtime_provenance, save_actor, serialized_args, status_at, warm_actor)
from horizon_parkour.research.joint_policy import JointPolicy
from horizon_parkour.research.mixed_staged import MixedStagedBatch
from horizon_parkour.ppo import ParkourVecEnv, configure_runtime
from horizon_parkour.staged import Arrival, ArrivalArchive
from horizon_parkour.staged_ppo import RecordDurations
from multicourse_policy import batch_for, digest, spawn_intersects_geometry
from train_report import write_json
from refine_multicourse import export_joint, joint_ppo
from staged_training import log, positive


POSES = ((.12, .08, 8.), (-.13, .06, -9.), (.07, -.11, -16.), (-.09, -.12, 16.))
FLANK_FAMILIES = ("wall_wrap", "neo_left", "neo_right")
WALKOFF_FAMILIES = ("beam_takeoff", "low_ceiling", "neo_left", "neo_right")
COURSE_CACHE_SIZE = 256


def offset_spawn(raw, pose):
    course = json.loads(raw)
    spawn = course["spawn"]
    side, forward, dyaw = pose
    theta = radians(spawn["yaw"])
    spawn["position"][0] += side * cos(theta) - forward * sin(theta)
    spawn["position"][2] += side * sin(theta) + forward * cos(theta)
    spawn["yaw"] = (spawn["yaw"] + dyaw + 180.) % 360. - 180.
    return json.dumps(course).encode()


def approach_checkpoints(row, trace):
    """Select verified grounded decisions shortly before an annotated takeoff."""
    frames = trace["frames"]
    jumps = row.get("verified_jumps", [])
    challenge = row.get("challenge")
    checkpoints = {}
    if challenge and jumps:
        for step in challenge.get("sequence", [challenge]):
            stage = step["jump"] - 1
            takeoff = jumps[stage]["takeoff_tick"]
            previous = jumps[stage - 1]["landing_tick"] if stage else 0
            for lead in (10, 6, 3):
                tick = takeoff - lead
                if tick > previous and frames[tick]["grounded"]:
                    checkpoints[tick] = stage
    handoff = None
    if "teacher_first_tick" in row and "failure" in row:
        handoff = row["teacher_first_tick"] - 1, row["failure"]["jump"] - 1
    elif "beam_jump" in row and "disturbance" in row:
        handoff = row["disturbance"]["handoff_tick"], row["beam_jump"] - 1
    if handoff is not None:
        tick, stage = handoff
        if tick > 0 and frames[tick]["grounded"]:
            checkpoints[tick] = stage
    return checkpoints


def flank_guides(row, trace):
    """Locate the witness's horizontal crossing beside each annotated wall or Neo post."""
    challenge = row.get("challenge")
    jumps = row.get("verified_jumps")
    guides = {}
    if challenge and jumps:
        for item in challenge.get("sequence", [challenge]):
            if item["family"] not in FLANK_FAMILIES or not item.get("obstacle"):
                continue
            stage = item["jump"] - 1
            jump = jumps[stage]
            axis = np.asarray(item["forward_axis"])
            obstacles = np.asarray(item["obstacle"])[:, (0, 2)] + .5
            plane = np.median(obstacles @ axis)
            positions = np.asarray([frame["position"] for frame in
                                    trace["frames"][jump["takeoff_tick"] - 1:jump["landing_tick"] + 1]])[:, (0, 2)]
            closest = int(np.argmin(np.abs(positions @ axis - plane)))
            guides[stage] = positions[closest].tolist()
    return guides


def annotated_contact_stages(row, scope):
    challenge = row.get("challenge")
    if not challenge:
        return []
    families = ("wall_wrap",) if scope == "wall" else FLANK_FAMILIES
    return [item["jump"] - 1 for item in challenge.get("sequence", [challenge]) if item["family"] in families]


def add_witness(archive, raw, trace, *, checkpoints=None):
    """Populate native practice starts with recorded arrivals and selected approaches."""
    course = json.loads(raw)
    targets = [[target[axis] for axis in "xyz"] for target in course["route"]["targets"]]
    if trace["course"] != course["id"] or trace["action_version"] != 7 or trace["frames"][-1]["status"] != "success":
        raise ValueError(f"invalid practice witness: {course['id']}")
    seed = trace.get("world_seed", 42)
    prefix = []
    stage = 0
    pending = dict(checkpoints or {})
    for tick, frame in enumerate(trace["frames"][1:], 1):
        prefix.append((*frame["action"], int(frame["crouch"]), frame["heading"]))
        if stage < len(targets) and frame["landed_on"] == targets[stage]:
            stage += 1
            state = (*frame["position"], *frame["velocity"], frame["yaw"])
            archive.add(stage, Arrival(seed, tuple(prefix), state))
        if tick in pending:
            if stage != pending.pop(tick) or not frame["grounded"] or frame["status"] != "running":
                raise ValueError(f"invalid archived approach at tick {tick}: {course['id']}")
            state = (*frame["position"], *frame["velocity"], frame["yaw"])
            archive.add(stage, Arrival(seed, tuple(prefix), state))
        if stage == len(targets) and not pending:
            return
    raise ValueError(f"practice witness lacks an ordered landing or approach: {course['id']}")


class CourseDeck:
    """Rotate across training courses while keeping PPO's vector width fixed."""

    def __init__(self, rows, seed, *, approach_prefixes=False, minimum_jumps=4, short_course_fraction=0.,
                 use_flank_guides=False, priority=(), priority_fraction=0., focus_family=None, focus_fraction=0.):
        self.rng = Random(seed)
        self.short_rng = Random(seed)
        self.priority_rng = Random(seed ^ 0x2B19)
        self.approach_prefixes = approach_prefixes
        self.short_course_fraction = short_course_fraction
        self.priority_fraction = priority_fraction
        self.priority = set(priority)
        self.use_flank_guides = use_flank_guides
        self.focus_family = focus_family
        self.focus_fraction = focus_fraction
        self.guide_points = {}
        templates = defaultdict(dict)
        self.witnesses = defaultdict(list)
        for row in rows:
            self.witnesses[row["course_sha256"]].append(row)
            if row["jump_count"] >= minimum_jumps:
                templates[row["family"]].setdefault(row["canonical_geometry_sha256"], row)
        self.queues = {}
        self.short_queues = {}
        self.priority_queues = {}
        eligible = {shape for by_geometry in templates.values() for shape in by_geometry}
        if self.priority - eligible:
            raise ValueError("the priority manifest includes a course outside the eligible training deck")
        for family, by_geometry in templates.items():
            candidates = list(by_geometry.values())
            self.rng.shuffle(candidates)
            if short_course_fraction:
                short = [row for row in candidates if row["jump_count"] < 4]
                full = [row for row in candidates if row["jump_count"] >= 4]
                if short and full:
                    self.short_queues[family] = deque(short)
                    candidates = full
            if self.priority:
                ranked = [row for row in candidates if row["canonical_geometry_sha256"] in self.priority]
                remaining = [row for row in candidates if row["canonical_geometry_sha256"] not in self.priority]
                if ranked and remaining:
                    self.priority_queues[family] = deque(ranked)
                    candidates = remaining
            self.queues[family] = deque(candidates)
        if not self.queues:
            raise ValueError(f"PPO requires training courses at least {minimum_jumps} jumps long")
        if focus_family is not None and (focus_family not in FAMILIES[1:] or focus_family not in self.queues):
            raise ValueError("the focused obstacle family has no eligible training courses")
        self.cache = OrderedDict()

    def draw(self, count, ordinary_fraction, rotation):
        unusual = [family for family in FAMILIES[1:] if family in self.queues]
        if not unusual:
            families = ["ordinary"] * count
        else:
            ordinary = min(count - 1, max(1, round(count * ordinary_fraction))) if "ordinary" in self.queues else 0
            families = ["ordinary"] * ordinary
            remainder = count - ordinary
            if self.focus_family and len(unusual) > 1:
                focus_count = min(max(1, remainder - 1), max(1, round(remainder * self.focus_fraction)))
                families.extend([self.focus_family] * focus_count)
                unusual.remove(self.focus_family)
                remainder -= focus_count
            families.extend(unusual[(rotation + i) % len(unusual)] for i in range(remainder))
        chosen = []
        for family in families:
            queue = self.queues[family]
            if family in self.short_queues and self.short_rng.random() < self.short_course_fraction:
                queue = self.short_queues[family]
            elif family in self.priority_queues and self.priority_rng.random() < self.priority_fraction:
                queue = self.priority_queues[family]
            chosen.append(queue[0])
            queue.rotate(-1)
        return chosen

    def materialize(self, row):
        key = row["course_sha256"]
        if key not in self.cache:
            raw = bytes_at(row["course_file"], key)
            archive = ArrivalArchive()
            guides = {}
            for witness in self.witnesses[key]:
                trace = json.loads(bytes_at(witness["replay_file"], witness["replay_sha256"]))
                checkpoints = approach_checkpoints(witness, trace) if self.approach_prefixes else None
                add_witness(archive, raw, trace, checkpoints=checkpoints)
                if self.use_flank_guides:
                    for stage, guide in flank_guides(witness, trace).items():
                        guides.setdefault(stage, guide)
            if guides:
                self.guide_points[key] = guides
            self.cache[key] = (raw, archive)
            if len(self.cache) > COURSE_CACHE_SIZE:
                retired, _ = self.cache.popitem(last=False)
                self.guide_points.pop(retired, None)
        else:
            self.cache.move_to_end(key)
        return self.cache[key]


def read_priority_manifest(path):
    if path is None:
        return (), None
    raw = path.read_bytes()
    shapes = set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") not in ("train", "training"):
            raise ValueError("the priority manifest must contain training rows")
        shapes.add(row["canonical_geometry_sha256"])
    if not shapes:
        raise ValueError("the priority manifest is empty")
    return shapes, digest(raw)


def group_role(index, rotation, groups, practice_fraction):
    """Rotate practice and jitter assignments across all positions in the course deck."""
    if practice_fraction is None:
        role = (index + rotation) % 4
        return role < 2, role == 3
    slot = (index + rotation) % groups
    practice_groups = round(groups * practice_fraction)
    return slot < practice_groups, slot >= practice_groups and (slot - practice_groups) % 2 == 1


def rotation_batch(stack, deck, rotation, args, resources):
    groups, descriptors = [], []
    ordinary_fraction = args.live_ordinary_fraction if args.live_ordinary_fraction is not None else args.ordinary_fraction
    poses = tuple(tuple(component * args.spawn_jitter_scale for component in pose) for pose in POSES)
    for index, row in enumerate(deck.draw(args.groups, ordinary_fraction, rotation)):
        raw, archive = deck.materialize(row)
        stage_count = row["jump_count"]
        practice, jitter = group_role(index, rotation, args.groups, args.practice_group_fraction)
        depth = stage_count
        lookback = args.lookback
        obstacle = None
        if practice:
            challenge = row.get("challenge")
            if challenge and deck.rng.random() < args.obstacle_practice:
                obstacle = deck.rng.choice(challenge.get("sequence", [challenge]))["jump"]
                depth = min(stage_count, obstacle + lookback - 1)
                lookback = depth - obstacle + 1
            else:
                depth = deck.rng.randint(2, stage_count)
                lookback = min(lookback, depth - 1)
        launch = args.launch if row["family"] in ("ordinary", "beam_takeoff") else 0.
        progress = args.progress if row["family"] == "ordinary" else args.progress * args.unusual_progress_scale
        guides = deck.guide_points.get(row["course_sha256"], {}) if args.flank_weight else {}
        guidance = {"flank_guides": guides, "flank_weight": args.flank_weight} if guides else {}
        challenge = row.get("challenge") or {}
        annotations = challenge.get("sequence", [challenge] if challenge else [])
        stages = sorted({item["jump"] - 1 for item in annotations})
        arrival_stages = None
        if args.arrival_disturbance:
            if args.arrival_scope == "obstacles":
                arrival_stages = [stage for stage in stages if 0 < stage < depth]
            if arrival_stages:
                guidance["arrival_stages"] = arrival_stages
            if arrival_stages is None or arrival_stages:
                guidance["arrival_disturbance"] = args.arrival_disturbance
        contact_stages = []
        if args.contact_penalty or args.track_contacts:
            contact_stages = annotated_contact_stages(row, args.contact_scope)
        if contact_stages:
            guidance.update(contact_stages=contact_stages, contact_weight=args.contact_penalty)
        challenge_stages = stages if args.challenge_reward else []
        if challenge_stages:
            guidance.update(challenge_stages=challenge_stages, challenge_reward=args.challenge_reward)
        wall_launch_axes = {}
        if args.wall_launch_weight:
            wall_launch_axes = {item["jump"] - 1: (item["forward_axis"], item["side_axis"])
                                for item in annotations if item["family"] == "wall_wrap"}
        if wall_launch_axes:
            guidance.update(wall_launch_axes=wall_launch_axes, wall_launch_weight=args.wall_launch_weight)
        walkoff_stages = []
        if args.walkoff_penalty:
            walkoff_stages = [item["jump"] - 1 for item in annotations if item["family"] in WALKOFF_FAMILIES]
        if walkoff_stages:
            guidance.update(walkoff_stages=walkoff_stages, walkoff_weight=args.walkoff_penalty)
        start_pose = (rotation + index // 4) % len(poses)
        choices = (*poses[start_pose:], *poses[:start_pose], None) if jitter else (None,)
        rejected = []
        for pose in choices:
            definition = offset_spawn(raw, pose) if pose else raw
            try:
                batch = batch_for(
                    definition, args.training_slots, resources, args.layout, archive=archive if pose is None else None,
                    progress_weight=progress, landing_weight=args.landing, fall_penalty=args.fall, launch_weight=launch,
                    practice_probability=args.practice_probability if practice else 0., practice_lookback=lookback,
                    reset_seed=args.seed + 197 * rotation + index * args.training_slots, **guidance,
                )
            except ValueError as error:
                if pose is None or not spawn_intersects_geometry(error):
                    raise
                rejected.append(pose)
                continue
            group = stack.enter_context(closing(batch))
            break
        group.set_depth(depth)
        groups.append(group)
        descriptors.append({"id": row["id"], "family": row["family"], "course_jumps": stage_count, "depth": depth,
                            "pose": pose, "rejected_poses": rejected,
                            "practice_prefix_stage": depth - lookback if practice else None,
                            "focused_obstacle_jump": obstacle, "launch_weight": launch, "progress_weight": progress,
                            "flank_guide_stages": sorted(guides),
                            "arrival_disturbance": guidance.get("arrival_disturbance", 0.), "arrival_stages": arrival_stages,
                            "contact_stages": contact_stages, "challenge_reward_stages": challenge_stages,
                            "wall_launch_stages": sorted(wall_launch_axes),
                            "walkoff_stages": walkoff_stages,
                            "priority_course": row["canonical_geometry_sha256"] in deck.priority})
    return MixedStagedBatch(groups), descriptors


def extend_vocabulary(source, packets):
    vocabulary, indices = packet_vocabulary(source.actions, packets)
    if torch.equal(vocabulary, source.actions):
        return source
    return warm_actor(source, source.observation_width, vocabulary, indices[:len(source.actions)])


def imitation_data(data, source, layout, ordinary_fraction, emphasis, launch_emphasis=1.):
    obs = observation_prefix(data, layout)
    if obs.shape[1] != source.observation_width:
        raise ValueError("source actor and rehearsal observations differ")
    vocabulary = {tuple(packet): i for i, packet in enumerate(source.actions.tolist())}
    packets, inverse = packet_vocabulary(data["packets"])
    try:
        labels = torch.tensor([vocabulary[tuple(packet)] for packet in packets.tolist()])[inverse]
    except KeyError as error:
        raise ValueError("PPO rehearsal contains a packet missing from the actor vocabulary") from error
    families = data["families"]
    weights = demonstration_weights(obs, source.actions, labels, families, data.get("challenges"),
                                    ordinary_fraction, emphasis, launch_emphasis)
    return obs, labels, families, weights


def teacher_targets(path, source, observations, families):
    teacher = JointPolicy.load(path).eval()
    if teacher.observation_width != CLEARANCE_WIDTH or source.observation_width < teacher.observation_width:
        raise ValueError("the rehearsal teacher must use the clearance prefix")
    positions = {tuple(packet): i for i, packet in enumerate(source.actions.tolist())}
    inherited = torch.tensor([positions[tuple(packet)] for packet in teacher.actions.tolist()])
    indices = torch.nonzero(families == 0, as_tuple=True)[0]
    if len(indices) == 0:
        return None
    targets = torch.empty((len(indices), len(inherited)), dtype=torch.float32)
    with torch.no_grad():
        for chunk, output in zip(indices.split(4096), targets.split(4096), strict=True):
            output.copy_((
                teacher(observations[chunk, :CLEARANCE_WIDTH]) / teacher.temperature
            ).softmax(dim=-1))
    return indices, targets, inherited


def divergence_from_prior(logits, states, prior):
    with torch.no_grad():
        expected = (prior(states) / prior.temperature).softmax(dim=-1)
    return F.kl_div(logits.log_softmax(dim=-1), expected, reduction="batchmean")


def rehearsal(policy, optimizer, obs, labels, families, weights, count, rng, teacher=None, distill=0.,
              symmetry=None, reflection_weight=0., prior=None, prior_kl=0., *, live_obs=None, live_rng=None,
              live_prior_kl=0.):
    policy.train()
    losses = []
    kl_losses = []
    prior_losses = []
    live_losses = []
    selected = torch.multinomial(weights, 256 * count, replacement=True, generator=rng)

    def predict(states):
        features = policy.extract_features(states)
        return policy.action_net(policy.mlp_extractor.forward_actor(features))

    for ids in selected.split(256):
        states = obs[ids]
        logits = predict(states)
        loss = F.cross_entropy(logits, labels[ids])
        if symmetry is not None:
            loss += reflection_weight * reflection_loss(predict, states, logits, symmetry)
        if prior_kl:
            divergence = divergence_from_prior(logits, states, prior)
            loss += prior_kl * divergence
            prior_losses.append(float(divergence.detach()))
        if live_prior_kl:
            live_rows = torch.randint(len(live_obs), (len(states),), generator=live_rng)
            live_states = live_obs[live_rows]
            divergence = divergence_from_prior(predict(live_states), live_states, prior)
            loss += live_prior_kl * divergence
            live_losses.append(float(divergence.detach()))
        ordinary = families[ids] == 0
        if teacher is not None and ordinary.any():
            indices, expected, inherited = teacher
            target_rows = torch.searchsorted(indices, ids[ordinary])
            kl = F.kl_div(logits[ordinary].log_softmax(dim=-1)[:, inherited], expected[target_rows], reduction="batchmean")
            loss += distill * kl
            kl_losses.append(float(kl.detach()))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), .5)
        optimizer.step()
        losses.append(float(loss.detach()))
    return tuple(float(np.mean(series)) if series else None for series in (losses, kl_losses, prior_losses, live_losses))


def set_actor_updates(policy, enabled):
    policy.mlp_extractor.policy_net.requires_grad_(enabled)
    policy.action_net.requires_grad_(enabled)


def run(args):
    start = perf_counter()
    source = JointPolicy.load(args.checkpoint)
    if source.observation_width != LAYOUT_WIDTHS[args.layout]:
        raise ValueError("checkpoint and requested observation layout differ")
    data = json.loads((args.dataset / "config.json").read_bytes())
    manifest = args.dev.read_bytes()
    if digest(manifest) != data["dev_manifest_sha256"]:
        raise ValueError("development suite differs from data preparation")
    tensors = torch.load(args.dataset / "dataset.pt", weights_only=True, mmap=True)
    if args.extend_vocabulary:
        source = extend_vocabulary(source, tensors["packets"])
    obs, labels, families, weights = imitation_data(tensors, source, args.layout, args.ordinary_fraction,
                                                    args.challenge_emphasis, args.launch_emphasis)
    weights = last_archive_weights(weights, families, data, args.last_archive_share)
    symmetry = reflection_map(obs.shape[1], source.actions) if args.reflection_weight else None
    del tensors
    teacher = teacher_targets(args.teacher, source, clearance_teacher_rows(data, obs), families) if args.teacher else None
    dev = read_development(args.dev, manifest)
    priority, priority_sha256 = read_priority_manifest(args.priority_manifest)
    deck = CourseDeck(data["source_training"], args.seed, approach_prefixes=args.practice_approach_prefixes,
                      minimum_jumps=args.minimum_course_jumps, short_course_fraction=args.short_course_fraction,
                      use_flank_guides=args.flank_weight > 0., priority=priority, priority_fraction=args.priority_fraction,
                      focus_family=args.focus_family, focus_fraction=args.focus_fraction)
    rng = dataset_rng(args.seed)
    live_rng = dataset_rng(args.seed ^ 0x411B) if args.live_prior_kl else None
    args.out.mkdir(parents=True, exist_ok=False)
    prior_policy = prior_native = prior_practice = prior_disturbed = prior_contacts = prior_contact_visits = 0
    track_contacts = args.contact_penalty or args.track_contacts
    best = last = model = None
    status = status_at(args)
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        if data["physics"] != physics:
            raise ValueError("physics differs from the prepared data")
        batches = [stack.enter_context(closing(batch_for(raw, args.slots, resources, args.layout, record=True)))
                   for _, raw in dev]
        write_json(args.out / "config.json", {**serialized_args(args), "physics": physics,
                   "checkpoint_sha256": digest(args.checkpoint.read_bytes()),
                   "dataset_sha256": dataset_digest(args.dataset),
                   "priority_manifest_sha256": priority_sha256,
                   "teacher_sha256": digest(args.teacher.read_bytes()) if args.teacher else None,
                   "runtime": runtime_provenance(),
                   "practice_rotation_ticks": args.rollout_steps * args.groups * args.training_slots * args.rotate,
                   "action_vocabulary": source.actions.tolist()})

        def checkpoint(window, counters):
            nonlocal best, last
            path = args.out / f"window-{window:05}.pt"
            actor = export_joint(source, model.policy)
            save_actor(path, actor)
            last = {**assess(actor, path, window, None, dev, batches, args, start, ghosts=True), **counters}
            log(args.out / "evaluations.jsonl", last)
            if best is None or best["counter"] == 0 or last["score"] > best["score"]:
                best = last
                write_json(args.out / "best.json", best)
            keys = ("counter", "trained_ticks", "native_ticks", "practice_starts", "disturbed_controls", "contact_charges",
                    "contact_stage_visits", "score", "family_scores", "wall_seconds")
            print(json.dumps({key: last[key] for key in keys}), flush=True)

        for begin in range(1, args.windows + 1, args.rotate):
            rotation = (begin - 1) // args.rotate
            with ExitStack() as segment:
                batch, group_specs = rotation_batch(segment, deck, rotation, args, resources)
                env = ParkourVecEnv(batch, action_vocabulary=source.actions.cpu().numpy())
                if model is None:
                    model = joint_ppo(source, env, args)
                    optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.aux_lr)
                    if args.critic_warmup:
                        set_actor_updates(model.policy, False)
                    checkpoint(0, dict.fromkeys(("trained_ticks", "native_ticks", "practice_starts",
                                                 "disturbed_controls", "contact_charges", "contact_stage_visits"), 0))
                else:
                    model.set_env(env, force_reset=True)
                log(args.out / "rotations.jsonl", {"rotation": rotation, "first_window": begin, "groups": group_specs})
                for window in range(begin, min(begin + args.rotate, args.windows + 1)):
                    if status != "budget complete":
                        break
                    if args.critic_warmup and window == args.critic_warmup + 1:
                        set_actor_updates(model.policy, True)
                    progress = (window - 1) / max(1, args.windows - 1)
                    rate_scale = 1. - progress + progress * args.final_lr_scale
                    if args.final_lr_scale != 1.:
                        model.lr_schedule = lambda _, rate=args.lr * rate_scale: rate
                        for group in optimizer.param_groups:
                            group["lr"] = args.aux_lr * rate_scale
                    metrics = model.learn_window(model.n_steps * env.num_envs, env, callback=RecordDurations())
                    actor_updates = window > args.critic_warmup
                    loss = kl = prior_kl = live_kl = None
                    if actor_updates:
                        live_obs = (torch.from_numpy(model.rollout_buffer.observations).reshape(-1, obs.shape[1])
                                    if args.live_prior_kl else None)
                        loss, kl, prior_kl, live_kl = rehearsal(
                            model.policy, optimizer, obs, labels, families, weights, args.aux_batches, rng, teacher,
                            args.distill, symmetry, args.reflection_weight, source, args.prior_kl,
                            live_obs=live_obs, live_rng=live_rng, live_prior_kl=args.live_prior_kl,
                        )
                    trained = prior_policy + batch.policy_ticks
                    native = prior_native + batch.native_ticks
                    practice = prior_practice + sum(group.practice_starts for group in batch.groups)
                    disturbed = prior_disturbed
                    if args.arrival_disturbance:
                        disturbed += sum(group.arrivals.changed_ticks for group in batch.groups if group.arrivals is not None)
                    contacts = prior_contacts + (sum(group.contact_charges for group in batch.groups) if track_contacts else 0)
                    visits = prior_contact_visits + (sum(group.contact_visits for group in batch.groups) if track_contacts else 0)
                    counters = {"trained_ticks": trained, "native_ticks": native, "practice_starts": practice,
                                "disturbed_controls": disturbed, "contact_charges": contacts, "contact_stage_visits": visits}
                    log(args.out / "updates.jsonl", {"window": window, **metrics, **counters,
                                                     "actor_updates": actor_updates, "rehearsal_loss": loss,
                                                     "rehearsal_learning_rate": args.aux_lr * rate_scale,
                                                     "teacher_kl": kl, "prior_kl": prior_kl, "live_prior_kl": live_kl})
                    status = status_at(args)
                    if window % args.every == 0 or window == args.windows or status != "budget complete":
                        checkpoint(window, counters)
                prior_policy += batch.policy_ticks
                prior_native += batch.native_ticks
                prior_practice += sum(group.practice_starts for group in batch.groups)
                if args.arrival_disturbance:
                    prior_disturbed += sum(group.arrivals.changed_ticks for group in batch.groups if group.arrivals is not None)
                if track_contacts:
                    prior_contacts += sum(group.contact_charges for group in batch.groups)
                    prior_contact_visits += sum(group.contact_visits for group in batch.groups)
            if status != "budget complete":
                break
    write_json(args.out / "summary.json", {"status": status, "best": best, "last": last})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dev_arguments(parser)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=LAYOUTS, required=True)
    parser.add_argument("--seed", type=positive, default=7733204)
    parser.add_argument("--windows", type=positive, default=640)
    parser.add_argument("--every", type=positive, default=40)
    parser.add_argument("--rotate", type=positive, default=24)
    parser.add_argument("--groups", type=positive, default=12)
    parser.add_argument("--training-slots", type=positive, default=4)
    parser.add_argument("--live-ordinary-fraction", type=float,
                        help="ordinary course share in live rollouts, separate from rehearsal")
    parser.add_argument("--spawn-jitter-scale", type=float, default=1.,
                        help="scale position and yaw offsets for jittered live spawns")
    parser.add_argument("--rollout-steps", type=positive, default=64, help="native policy steps per slot and PPO window")
    parser.add_argument("--gae-lambda", type=float, default=.95, help="GAE trace decay per native tick")
    parser.add_argument("--critic-warmup", type=int, default=0, help="initial PPO windows with the actor frozen")
    parser.add_argument("--minimum-course-jumps", type=positive, default=4)
    parser.add_argument("--short-course-fraction", type=float, default=0.,
                        help="share of course groups drawn from available two- and three-jump drills within each family")
    parser.add_argument("--priority-manifest", type=Path, help="training-only worklist for prioritized course rotations")
    parser.add_argument("--priority-fraction", type=float, default=0., help="priority share within each eligible family")
    parser.add_argument("--focus-family", choices=FAMILIES[1:], help="give one obstacle family more live training groups")
    parser.add_argument("--focus-fraction", type=float, default=0., help="focused family's share of unusual live groups")
    parser.add_argument("--lookback", type=positive, default=2)
    parser.add_argument("--practice-probability", type=float, default=.65)
    parser.add_argument("--arrival-disturbance", type=float, default=0.,
                        help="per-rollout chance of a two-tick control disturbance after an ordered landing")
    parser.add_argument("--arrival-scope", choices=("all", "obstacles"), default="all",
                        help="restrict disturbances to arrivals immediately before annotated obstacles")
    parser.add_argument("--practice-group-fraction", type=float,
                        help="fraction of course groups with enabled practice resets")
    parser.add_argument("--practice-approach-prefixes", action="store_true",
                        help="include verified grounded prelaunch states and correction handoffs in practice")
    parser.add_argument("--obstacle-practice", type=float, default=.50,
                        help="fraction of unusual practice groups assigned to an annotated obstacle")
    parser.add_argument("--lr", type=float, default=.000075)
    parser.add_argument("--final-lr-scale", type=float, default=1.,
                        help="linearly vary PPO and rehearsal learning rates to this final multiplier")
    parser.add_argument("--entropy", type=float, default=.0015)
    parser.add_argument("--progress", type=float, default=.07)
    parser.add_argument("--unusual-progress-scale", type=float, default=1.,
                        help="scale direct target-approach shaping on unusual routes")
    parser.add_argument("--flank-weight", type=float, default=0.,
                        help="reward closer approaches to witness crossings beside annotated walls or Neo posts")
    parser.add_argument("--contact-penalty", type=float, default=0.,
                        help="charge the first native horizontal hit at an annotated wall or Neo stage")
    parser.add_argument("--track-contacts", action="store_true",
                        help="count horizontal contacts and annotated stage visits without changing rewards")
    parser.add_argument("--contact-scope", choices=("all", "wall"), default="all",
                        help="apply contact measurement to wall and Neo stages, or only wall stages")
    parser.add_argument("--landing", type=float, default=.12)
    parser.add_argument("--challenge-reward", type=float, default=0.,
                        help="extra reward for ordered landings after annotated obstacles")
    parser.add_argument("--launch", type=float, default=0., help="takeoff alignment shaping for ordinary and beam courses")
    parser.add_argument("--wall-launch-weight", type=float, default=0.,
                        help="flank-directed horizontal momentum bonus on the first native wall launch")
    parser.add_argument("--walkoff-penalty", type=float, default=0.,
                        help="penalty for leaving an annotated beam, ceiling or Neo runway without a native jump")
    parser.add_argument("--fall", type=float, default=.12)
    parser.add_argument("--aux-batches", type=positive, default=3)
    parser.add_argument("--aux-lr", type=float, default=.00009)
    parser.add_argument("--teacher", type=Path, help="clearance actor for ordinary-state distillation during rehearsal")
    parser.add_argument("--distill", type=float, default=.55)
    parser.add_argument("--prior-kl", type=float, default=0.,
                        help="preserve the initial actor distribution on rehearsal states using KL divergence")
    parser.add_argument("--live-prior-kl", type=float, default=0.,
                        help="preserve the initial actor distribution on live rollout states during rehearsal")
    parser.add_argument("--extend-vocabulary", action="store_true",
                        help="initialize new joint packets when continuing with additional witnesses")
    args = parser.parse_args()
    if (args.groups < 2 or args.minimum_course_jumps < 2 or not 0 <= args.critic_warmup < args.windows
            or not 0 <= args.gae_lambda <= 1
            or (args.last_archive_share is not None and not 0 < args.last_archive_share < 1)
            or not 0 <= args.short_course_fraction <= 1
            or not 0 <= args.priority_fraction <= 1
            or bool(args.priority_manifest) != bool(args.priority_fraction)
            or not 0 <= args.focus_fraction < 1 or bool(args.focus_family) != bool(args.focus_fraction)
            or (args.short_course_fraction and args.minimum_course_jumps >= 4)
            or not 0 < args.ordinary_fraction < 1 or not 0 < args.practice_probability <= 1
            or (args.live_ordinary_fraction is not None and not 0 < args.live_ordinary_fraction < 1)
            or not np.isfinite(args.spawn_jitter_scale) or args.spawn_jitter_scale <= 0.
            or not 0 <= args.arrival_disturbance <= 1
            or (args.practice_group_fraction is not None and not 0 <= args.practice_group_fraction <= 1)
            or not 0 <= args.obstacle_practice <= 1
            or any(not np.isfinite(x) or x <= 0
                   for x in (args.lr, args.aux_lr, args.final_lr_scale, args.challenge_emphasis, args.launch_emphasis))
            or any(not np.isfinite(x) or x < 0 for x in (args.entropy, args.progress, args.unusual_progress_scale,
                                                       args.flank_weight, args.reflection_weight, args.contact_penalty,
                                                       args.landing, args.launch, args.wall_launch_weight,
                                                       args.challenge_reward, args.walkoff_penalty,
                                                       args.fall, args.distill, args.prior_kl, args.live_prior_kl))):
        parser.error("invalid reward weights, optimizer settings, or course coverage")
    configure_runtime()
    run(args)


if __name__ == "__main__":
    main()

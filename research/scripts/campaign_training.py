"""Prepare matched Horizon demonstrations and pretrain/calibrate joint-action actors."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version
import json
from math import log as natural_log
import os
from pathlib import Path
from random import Random
from subprocess import check_output
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from campaign_exposure import check_exposure_row, exposure_path
from horizon_parkour import Resources, _native, staged
from horizon_parkour.research import joint_policy, route_policy, voxel_observation
from horizon_parkour.research.joint_policy import JointPolicy, VOXEL_ENCODERS
from horizon_parkour.ppo import configure_runtime
from horizon_parkour.research.reflection import action_reflection, fold_reflection, observation_reflection
from horizon_parkour.research.voxel_observation import PROPRIO_WIDTH, VOXEL_LAYOUT, VOXEL_WIDTH
from multicourse_policy import batch_for, digest, geometry, mirror_course, replay_name, trace_data
from train_report import write_json
from physics_provenance import load_snapshot, physics_snapshot
from staged_training import PROJECT, evaluate, log, positive, publish_ghost, rank


CLEARANCE_WIDTH = 44
LAYOUT_WIDTHS = {"clearance": CLEARANCE_WIDTH, "clearance_3d": 89, "clearance_3d_route": 103,
                 route_policy.RUNWAY_LAYOUT: 103 + getattr(_native, "RUNWAY_WIDTH", 52)}
if hasattr(_native, "FLANK_WIDTH"):
    LAYOUT_WIDTHS[route_policy.FLANK_LAYOUT] = LAYOUT_WIDTHS[route_policy.RUNWAY_LAYOUT] + _native.FLANK_WIDTH
if hasattr(_native, "VOXEL_SHAPE"):
    LAYOUT_WIDTHS[VOXEL_LAYOUT] = VOXEL_WIDTH
LAYOUTS = tuple(LAYOUT_WIDTHS)
FAMILIES = ("ordinary", "low_ceiling", "wall_wrap", "neo_left", "neo_right", "beam_takeoff", "connected_strange")
SPECIALIST_FAMILIES = {family: (FAMILIES.index(family),) for family in FAMILIES[1:] if not family.startswith("neo_")}
SPECIALIST_FAMILIES["neo"] = (FAMILIES.index("neo_left"), FAMILIES.index("neo_right"))


def resources_for(stack):
    source = Path(os.environ.get("HORIZON_RESOURCES", PROJECT / "minecraft/resources/26.3"))
    snapshot, physics = stack.enter_context(physics_snapshot(source))
    return load_snapshot(Resources, snapshot), physics


def runtime_provenance():
    sources = tuple(Path(module.__file__) for module in (_native, joint_policy, route_policy, staged, voxel_observation))
    return {"git_head": check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
            "horizon_commit": check_output(["git", "-C", "minecraft/horizon", "rev-parse", "HEAD"], cwd=PROJECT,
                                          text=True).strip(),
            "source_sha256": {path.name: digest(path.read_bytes()) for path in sources},
            "dependencies": {name: version(name) for name in ("horizon-parkour", "numpy", "torch", "stable-baselines3")}}


def parse_aware(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise argparse.ArgumentTypeError("deadline requires an explicit timezone")
    return stamp


def status_at(args):
    if (args.out / "stop.requested").exists():
        return "stop requested"
    if args.deadline and datetime.now(timezone.utc) >= args.deadline:
        return "wall deadline"
    return "budget complete"


def dump_torch(path, value):
    temporary = path.with_name("." + path.name)
    torch.save(value, temporary)
    temporary.replace(path)


def dataset_digest(directory):
    with (directory / "dataset.pt").open("rb") as archive:
        return file_digest(archive, "sha256").hexdigest()


def save_actor(path, actor):
    temporary = path.with_name("." + path.name)
    actor.save(temporary)
    temporary.replace(path)


def bytes_at(path, expected):
    raw = Path(path).read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"source digest changed: {path}")
    return raw


def read_development(path, manifest=None):
    path = exposure_path(path)
    suite = json.loads(path.read_bytes() if manifest is None else manifest)
    if suite.get("schema") != 1 or suite.get("split") != "development" or not suite.get("courses"):
        raise ValueError("training requires a nonempty development suite")
    rows = []
    used_ids = set()
    for row in suite["courses"]:
        check_exposure_row(row)
        if row["family"] not in FAMILIES or row["id"] in used_ids or not row["source_template"]:
            raise ValueError("invalid development family, ID, or source template")
        used_ids.add(row["id"])
        raw = bytes_at(exposure_path(path.parent / row["path"]), row["course_sha256"])
        if json.loads(raw)["id"] != row["id"] or geometry(raw) != row["canonical_geometry_sha256"]:
            raise ValueError(f"development identity changed: {row['id']}")
        rows.append((row, raw))
    return rows


def read_training(manifests, historical, historical_count, seed):
    rows = []
    for manifest in manifests:
        for line in exposure_path(manifest).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            check_exposure_row(row)
            if row.get("split") not in ("training", "train") or row["family"] not in FAMILIES:
                raise ValueError(f"expected verified training rows in {manifest}")
            rows.append({**row, "course_file": str(PROJECT / row["course_file"]),
                         "replay_file": str(PROJECT / row["replay_file"])})
    if historical_count:
        historical_rows = json.loads(exposure_path(historical).read_bytes())["training"]
        historical_rows = Random(seed).sample(historical_rows, min(historical_count, len(historical_rows)))
        rows.extend({"id": None, "family": "ordinary", "source_template": None,
                     "course_file": row["course"], "replay_file": row["trace"],
                     "course_sha256": row["course_sha256"], "replay_sha256": row["trace_sha256"],
                     "canonical_geometry_sha256": row["geometry_sha256"], "historical_training": True}
                    for row in historical_rows)
    unique = {row["replay_sha256"]: row for row in rows}
    if not unique:
        raise ValueError("empty training witness catalog")
    return list(unique.values())


def samples_for_rows(rows, dev, resources, layout, out):
    forbidden_geometry = {geometry(raw) for _, raw in dev}
    forbidden_source = {row["source_template"] for row, _ in dev}
    observations, actions, families, challenges = [], [], [], []
    validated = []
    for i, row in enumerate(rows):
        raw = bytes_at(exposure_path(row["course_file"]), row["course_sha256"])
        course = json.loads(raw)
        trace = json.loads(bytes_at(exposure_path(row["replay_file"]), row["replay_sha256"]))
        canonical = geometry(raw)
        if canonical != row["canonical_geometry_sha256"] or row["id"] not in (None, course["id"]):
            raise ValueError(f"training identity changed: {row['course_file']}")
        if canonical in forbidden_geometry or row["source_template"] in forbidden_source:
            raise ValueError(f"training overlaps development: {row['course_file']}")
        if trace["course"] != course["id"] or trace["action_version"] != 7:
            raise ValueError(f"invalid Action v7 witness: {row['replay_file']}")
        validated.append({**row, "id": course["id"], "jump_count": len(course["route"]["targets"]) + 1})
        for mirrored in (False, True):
            data, ticks = trace_data(mirror_course(raw) if mirrored else raw, trace, resources, layout, mirror=mirrored)
            log(out / "demonstrations.jsonl", {"id": course["id"], "family": row["family"], "mirrored": mirrored,
                                               "native_ticks": ticks, "label_ticks": 0 if data is None else len(data[0]),
                                               "replay_sha256": row["replay_sha256"]})
            if data is not None:
                observations.append(data[0])
                actions.append(data[1])
                families.append(np.full(len(data[0]), FAMILIES.index(row["family"]), dtype=np.int64))
                challenges.append(challenge_frames(row, trace, len(data[0])))
        if (i + 1) % 50 == 0:
            print(f"replayed {i + 1}/{len(rows)} witnesses", flush=True)
    return tuple(torch.from_numpy(np.concatenate(values)) for values in (observations, actions, families, challenges)), validated


def challenge_frames(row, trace, count):
    """Annotate samples from approach through obstacle arrival for rehearsal weighting."""
    mask = np.zeros(count, dtype=bool)
    for _, window in challenge_segments(row, trace, count, grace=4):
        mask |= window
    return mask


def challenge_segments(row, trace, count, *, grace=0):
    challenge = row.get("challenge", {})
    jumps = row.get("verified_jumps", [])
    if not jumps or not challenge:
        return
    excluded = set(trace.get("excluded_imitation_ticks", []))
    ticks = np.asarray([frame["tick"] for frame in trace["frames"][1:] if frame["tick"] not in excluded])[:count]
    for item in challenge.get("sequence", [challenge]):
        jump = item["jump"]
        start = jumps[jump - 2]["landing_tick"] if jump > 1 else 0
        end = jumps[jump - 1]["landing_tick"] + grace
        yield item, (ticks > start) & (ticks <= end)


def prepare(args):
    manifest = args.dev.read_bytes() if args.dev else None
    dev = read_development(args.dev, manifest) if args.dev else []
    rows = read_training(args.train, args.historical, args.historical_count, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        (obs, packets, families, challenges), rows = samples_for_rows(rows, dev, resources, args.layout, args.out)
    dump_torch(args.out / "dataset.pt", {"observations": obs, "packets": packets, "families": families,
                                         "challenges": challenges, "layout": args.layout})
    config = {"layout": args.layout, "source_training": rows, "physics": physics,
              "dev_manifest_sha256": digest(manifest) if manifest is not None else None,
              "seed": args.seed, "witnesses": len(rows), "label_ticks": len(obs), "runtime": runtime_provenance(),
              "challenge_label_ticks": int(challenges.sum()),
              "family_label_ticks": dict(zip(FAMILIES, torch.bincount(families, minlength=len(FAMILIES)).tolist()))}
    write_json(args.out / "config.json", config)
    print(json.dumps({k: v for k, v in config.items() if k not in ("source_training", "physics")}), flush=True)


class VoxelRows:
    """Keep binary voxels compact on disk and unpack only each sampled minibatch."""

    def __init__(self, proprio, voxels):
        self.shape = (len(proprio), VOXEL_WIDTH)
        if (proprio.shape != (len(proprio), PROPRIO_WIDTH) or proprio.dtype != torch.float32
                or voxels.shape != (len(proprio), VOXEL_WIDTH - PROPRIO_WIDTH) or voxels.dtype != torch.uint8):
            raise ValueError("packed voxel tensor dimensions or dtypes differ from the observation contract")
        self.proprio = proprio
        self.voxels = voxels

    @property
    def grounded(self):
        return self.proprio[:, 3]

    def __getitem__(self, rows):
        return torch.cat((self.proprio[rows], self.voxels[rows].float()), dim=-1)


def observation_prefix(data, layout):
    """Return a prefix view. Training gathers fresh rows for each minibatch."""
    if VOXEL_LAYOUT in (layout, data["layout"]):
        if layout != data["layout"]:
            raise ValueError("voxel and clearance observations do not share a prefix")
        if "voxels" in data:
            return VoxelRows(data["proprio"], data["voxels"])
    observations = data["observations"]
    expected = LAYOUT_WIDTHS[layout]
    available = LAYOUT_WIDTHS[data["layout"]]
    if observations.shape[1] != available or expected > available:
        raise ValueError("prepared data cannot provide the requested clearance observation prefix")
    return observations[:, :expected]


def clearance_teacher_rows(config, observations):
    if config["layout"] != VOXEL_LAYOUT:
        return observations[:, :CLEARANCE_WIDTH]
    archive = config.get("reencoded_archive")
    if not archive:
        raise ValueError("voxel distillation requires the aligned source clearance archive")
    path = exposure_path(archive["path"])
    if dataset_digest(path) != archive["dataset_sha256"]:
        raise ValueError("aligned source clearance archive changed")
    source = torch.load(path / "dataset.pt", weights_only=True, mmap=True)
    return observation_prefix(source, "clearance")


def packet_vocabulary(*parts):
    """Sort Action v7 packets as integer keys without sorting full rows."""
    for packets in parts:
        if packets.ndim != 2 or packets.shape[1] != 7 or packets.dtype != torch.int64:
            return torch.unique(torch.cat(parts), dim=0, sorted=True, return_inverse=True)
        if packets.numel():
            low, high = torch.aminmax(packets)
            if low < 0 or high >= 8:
                return torch.unique(torch.cat(parts), dim=0, sorted=True, return_inverse=True)
    places = parts[0].new_tensor([8**i for i in reversed(range(7))])
    keys, labels = torch.unique(torch.cat([packets @ places for packets in parts]), sorted=True, return_inverse=True)
    vocabulary = torch.div(keys[:, None], places, rounding_mode="floor").remainder(8)
    return vocabulary, labels


def face_data(directory, layout, parent, initial, specialist_packets=()):
    data = torch.load(directory / "dataset.pt", weights_only=True, mmap=True)
    observations = observation_prefix(data, layout)
    if initial.observation_width > observations.shape[1]:
        raise ValueError("initial actor expects additional observation channels")
    vocabulary, labels = packet_vocabulary(parent.actions, initial.actions, *specialist_packets, data["packets"])
    if layout == VOXEL_LAYOUT:
        mirrored = vocabulary.clone()
        mirrored[:, 1] = torch.tensor([0, 2, 1])[mirrored[:, 1]]
        mirrored[:, 5] = 6 - mirrored[:, 5]
        vocabulary, indices = packet_vocabulary(vocabulary, mirrored)
        labels = indices[labels]
    specialist_count = sum(map(len, specialist_packets))
    teacher, starting, _, targets = labels.split((len(parent.actions), len(initial.actions), specialist_count,
                                                   len(data["packets"])))
    return observations, targets, data["families"], data.get("challenges"), vocabulary, teacher, starting


def copy_linear_prefix(destination, source):
    outputs, inputs = source.weight.shape
    destination.weight[:outputs].zero_()
    destination.weight[:outputs, :inputs].copy_(source.weight)
    destination.bias[:outputs].copy_(source.bias)


def warm_actor(parent, width, vocabulary, original_labels, *, hidden_width=None, residual_blocks=None,
               obstacle_encoder=False):
    """Copy inherited functions exactly and give previously unseen packets a small prior."""
    hidden_width = parent.hidden_width if hidden_width is None else hidden_width
    residual_blocks = parent.residual_blocks if residual_blocks is None else residual_blocks
    if width < parent.observation_width or hidden_width < parent.hidden_width or residual_blocks < parent.residual_blocks:
        raise ValueError("a warm actor must contain the parent's observation and network dimensions")
    obstacle_branches = max(parent.obstacle_branches, int(obstacle_encoder))
    if parent.obstacle_branches and width != parent.observation_width:
        raise ValueError("an inherited obstacle encoder requires the original observation layout")
    if parent.voxel_encoder and (width != parent.observation_width or hidden_width != parent.hidden_width):
        raise ValueError("an inherited voxel encoder requires the original observation and hidden widths")
    actor = JointPolicy(width, vocabulary, hidden_width, parent.temperature, residual_blocks, obstacle_branches,
                        voxel_encoder=parent.voxel_encoder, voxel_branches=parent.voxel_branches)
    with torch.no_grad():
        if parent.voxel_encoder:
            actor.network[0].load_state_dict(parent.network[0].state_dict())
        else:
            copy_linear_prefix(actor.network[0], parent.network[0])
        if parent.obstacle_branches:
            for branch, previous in zip(actor.network[0].branches, parent.network[0].branches, strict=True):
                branch.depth.load_state_dict(previous.depth.state_dict())
                branch.project.weight[:parent.hidden_width].copy_(previous.project.weight)
        copy_linear_prefix(actor.network[2], parent.network[2])
        for block, inherited_block in zip(actor.network[4:4 + parent.residual_blocks], parent.network[4:-1], strict=True):
            copy_linear_prefix(block.expand, inherited_block.expand)
            copy_linear_prefix(block.project, inherited_block.project)
        inherited_output = parent.network[-1]
        output = actor.network[-1]
        nearest = (vocabulary[:, None] != parent.actions[None]).sum(dim=-1).argmin(dim=-1)
        output.weight.zero_()
        inherited_columns = output.weight[:, :parent.hidden_width]
        inherited_columns.copy_(inherited_output.weight[nearest])
        output.bias.copy_(inherited_output.bias[nearest] - 7 * parent.temperature)
        inherited_columns[original_labels] = inherited_output.weight
        output.bias[original_labels] = inherited_output.bias
    return actor


def family_weights(families, ordinary_fraction, challenges=None, emphasis=1., *,
                   launches=None, launch_emphasis=1.):
    base = torch.ones(len(families), dtype=torch.float64)
    if challenges is not None:
        base[challenges] = emphasis
    if launches is not None:
        base[launches] *= launch_emphasis
    counts = torch.bincount(families, weights=base, minlength=len(FAMILIES))
    obstacle_count = int((counts[1:] > 0).sum())
    mass = torch.zeros(len(FAMILIES), dtype=torch.float64)
    if obstacle_count:
        mass[1:] = (1. - ordinary_fraction if counts[0] else 1.) / obstacle_count
    if counts[0]:
        mass[0] = ordinary_fraction if obstacle_count else 1.
    return mass[families] * base / counts[families]


def demonstration_weights(obs, actions, labels, families, challenges, ordinary_fraction, emphasis, launch_emphasis):
    launches = None
    if launch_emphasis != 1.:
        # The grounded motion feature and Action v7 jump request are shared by all layouts.
        grounded = obs.grounded if isinstance(obs, VoxelRows) else obs[:, 3]
        launches = (families != 0) & (grounded == 1.) & (actions[:, 2][labels] == 1)
    return family_weights(families, ordinary_fraction, challenges, emphasis,
                          launches=launches, launch_emphasis=launch_emphasis)


def last_archive_weights(weights, families, config, share):
    """Change the recovery shard's share within families present in both archives."""
    if share is None:
        return weights
    shards = config.get("merged_archives", [])
    if len(shards) < 2 or not 0 < shards[-1]["label_ticks"] < len(weights):
        raise ValueError("a last-archive share requires two nonempty merged imitation archives")
    pivot = len(weights) - shards[-1]["label_ticks"]
    prefix = torch.bincount(families[:pivot], weights=weights[:pivot], minlength=len(FAMILIES))
    tail = torch.bincount(families[pivot:], weights=weights[pivot:], minlength=len(FAMILIES))
    both = (prefix > 0) & (tail > 0)
    mass = prefix[both] + tail[both]
    prefix_factor = torch.ones_like(prefix)
    tail_factor = torch.ones_like(tail)
    prefix_factor[both] = (1. - share) * mass / prefix[both]
    tail_factor[both] = share * mass / tail[both]
    return torch.cat((weights[:pivot] * prefix_factor[families[:pivot]],
                      weights[pivot:] * tail_factor[families[pivot:]]))


def reflection_map(width, vocabulary):
    columns, signs = observation_reflection(width)
    return torch.tensor(columns), torch.tensor(signs), torch.tensor(action_reflection(vocabulary))


def reflection_loss(predict, states, logits, symmetry, temperature=1.):
    """Measure Jensen–Shannon divergence between native and reflected decisions."""
    columns, signs, partners = symmetry
    mirrored = predict(states[:, columns] * signs)[:, partners]
    original_log = F.log_softmax(logits / temperature, dim=-1)
    mirrored_log = F.log_softmax(mirrored / temperature, dim=-1)
    mixture_log = torch.logaddexp(original_log, mirrored_log) - natural_log(2.)
    divergence = original_log.exp() * (original_log - mixture_log) + mirrored_log.exp() * (mirrored_log - mixture_log)
    return .5 * divergence.sum(dim=-1).mean()


def jump_decision_loss(logits, labels, jump_packets):
    """Match the jump decision across all compatible joint packets."""
    jump_mass = logits[:, jump_packets].logsumexp(dim=-1)
    ground_mass = logits[:, ~jump_packets].logsumexp(dim=-1)
    return F.binary_cross_entropy_with_logits(jump_mass - ground_mass, jump_packets[labels].float())


def specialist_path(value):
    family, separator, checkpoint = value.partition("=")
    if not separator or family not in SPECIALIST_FAMILIES or not checkpoint:
        raise argparse.ArgumentTypeError(f"expected family=checkpoint for {', '.join(SPECIALIST_FAMILIES)}")
    return family, Path(checkpoint)


def archive_witness_segments(directory, config, families):
    """Bind the last prepared shard's witness sequence to the corresponding training rows."""
    archive = directory
    shards = config.get("merged_archives", [])
    if shards:
        leaf = shards[-1]
        archive = exposure_path(leaf["path"])
        config = json.loads(bytes_at(archive / "config.json", leaf["config_sha256"]))
        if config.get("merged_archives") or config["label_ticks"] != leaf["label_ticks"]:
            raise ValueError("site-specific distillation requires a directly prepared final archive")
    start = len(families) - config["label_ticks"]
    expected = ((row, mirrored) for row in config["source_training"] for mirrored in (False, True))
    with open(exposure_path(archive / "demonstrations.jsonl"), encoding="utf-8") as stream:
        for line, (row, mirrored) in zip(stream, expected, strict=True):
            demo = json.loads(line)
            identity = (row["replay_sha256"], row["family"], mirrored)
            actual = (demo["replay_sha256"], demo["family"], demo["mirrored"])
            stop = start + demo["label_ticks"]
            family = FAMILIES.index(demo["family"])
            if actual != identity or not 0 <= start <= stop <= len(families) or not (families[start:stop] == family).all():
                raise ValueError("site-specific witness evidence differs from the prepared rows")
            yield row, mirrored, slice(start, stop), family
            start = stop
    if start != len(families):
        raise ValueError("site-specific witness evidence does not cover the final shard")


def neo_specialist_tags(directory, config, families, challenges):
    """Recover physical Neo handedness from the final shard's paired witness order."""
    if challenges is None:
        raise ValueError("side-specific Neo distillation requires obstacle decision annotations")
    side_ids = SPECIALIST_FAMILIES["neo"]
    tags = families.clone()
    tags[torch.isin(tags, torch.tensor(side_ids))] = -1
    for _, mirrored, segment, family in archive_witness_segments(directory, config, families):
        if family in side_ids:
            physical_side = side_ids[1 - side_ids.index(family)] if mirrored else family
            tags[segment].masked_fill_(challenges[segment], physical_side)
    if any(not (tags == side).any() for side in side_ids):
        raise ValueError("Neo orientation evidence needs both physical sides")
    return tags


def compound_specialist_tags(directory, config, families, mode):
    """Label embedded obstacle approaches by course or by the actual upcoming obstacle."""
    compound = FAMILIES.index("connected_strange")
    tags = families.clone()
    tags[families == compound] = -1
    covered = False
    for row, _, segment, family in archive_witness_segments(directory, config, families):
        if family != compound or segment.start == segment.stop:
            continue
        trace = json.loads(bytes_at(exposure_path(row["replay_file"]), row["replay_sha256"]))
        for item, window in challenge_segments(row, trace, segment.stop - segment.start):
            selected = compound if mode == "course" else FAMILIES.index(item["family"])
            tags[segment].masked_fill_(torch.from_numpy(window), selected)
            covered = covered or window.any()
    if not covered:
        raise ValueError("embedded-obstacle distillation requires annotated connected courses in the final shard")
    return tags


def specialist_loss(logits, states, families, teachers):
    log_probs = logits.log_softmax(dim=-1)
    divergence = logits.new_zeros(())
    count = 0
    for family_ids, teacher, inherited in teachers:
        rows = torch.isin(families, family_ids)
        if rows.any():
            with torch.no_grad():
                expected = (teacher(states[rows, :teacher.observation_width]) / teacher.temperature).softmax(dim=-1)
            divergence += F.kl_div(log_probs[rows][:, inherited], expected, reduction="sum")
            count += len(expected)
    return divergence / max(count, 1)


def dataset_rng(seed):
    return torch.Generator().manual_seed(seed)


def sweep(actor, checkpoint, dev, batches, args, *, ghosts=False):
    evidence = []
    for i, ((entry, raw), batch) in enumerate(zip(dev, batches, strict=True)):
        batch.record = ghosts
        failures = {}

        def capture(row, frames):
            if not ghosts or row["status"] == "success":
                return
            stage = row["landings"] + 1
            if stage not in failures or rank(row) > rank(failures[stage][0]):
                failures[stage] = (row, frames)

        rows, _, _ = evaluate(actor, batch, args.samples, args.eval_seed + 65537 * i,
                              on_episode=capture if ghosts else None)
        greedy = next(row for row in rows if row["mode"] == "greedy")
        sampled = [row for row in rows if row["mode"] == "sampled"]
        reached = [sum(row["landings"] >= jump for row in sampled) for jump in range(1, batch.stage_count + 1)]
        lost = [before - after for before, after in zip([args.samples, *reached], reached)]
        jump = int(np.argmax(lost)) + 1
        ghost = None
        if jump in failures:
            row, frames = failures[jump]
            ghost = replay_name(checkpoint.stem, entry["id"], f"miss-{jump:02}")
            publish_ghost(args.out / "dev-ghosts", ghost, raw, json.loads(raw), row, frames, str(checkpoint), batch)
        evidence.append({"id": entry["id"], "family": entry["family"], "course_sha256": entry["course_sha256"],
                         "greedy_finish": greedy["status"] == "success", "greedy_landings": greedy["landings"],
                         "sampled_finishes": sum(row["status"] == "success" for row in sampled),
                         "sampled_attempts": args.samples, "reached": reached, "jump_lost": lost,
                         "challenge_jump": entry.get("challenge_jump"), "bottleneck_ghost": ghost})
    return evidence


def family_scores(rows):
    grouped = defaultdict(list)
    for row in rows:
        count = row["sampled_attempts"]
        sampled = row["sampled_finishes"] / count
        survival = sum(row["reached"]) / (count * len(row["reached"]))
        grouped[row["family"]].append((sampled, float(row["greedy_finish"]), survival))
    return {family: np.mean(values, axis=0).tolist() for family, values in grouped.items()}


def selection_key(scores):
    if not scores:
        raise ValueError("checkpoint selection requires development results")
    ordinary = scores.get("ordinary")
    unusual = [value for family, value in scores.items() if family != "ordinary"]
    weights = np.asarray([.60, .25, .15])
    if ordinary is None or not unusual:
        return float(np.mean(list(scores.values()), axis=0) @ weights)
    left = float(ordinary @ weights)
    right = float(np.mean(unusual, axis=0) @ weights)
    return float(2 * left * right / max(left + right, 1e-9))


def assess(actor, path, counter, loss, dev, batches, args, start, *, ghosts=False):
    rows = sweep(actor, path, dev, batches, args, ghosts=ghosts)
    scores = family_scores(rows)
    return {"checkpoint": str(path.resolve()), "counter": counter, "loss": loss,
            "temperature": actor.temperature, "score": selection_key(scores), "family_scores": scores,
            "courses": rows, "wall_seconds": perf_counter() - start}


def clone(args):
    manifest = args.dev.read_bytes()
    dev = read_development(args.dev, manifest)
    parent = JointPolicy.load(args.parent).eval()
    if parent.observation_width != CLEARANCE_WIDTH:
        raise ValueError("the ordinary distillation actor must use the 44-channel clearance prefix")
    initial = JointPolicy.load(args.initialize).eval() if args.initialize else parent
    voxel = args.layout == VOXEL_LAYOUT
    encoder = getattr(args, "voxel_encoder", None)
    if voxel and args.initialize and (initial.voxel_encoder is None or encoder not in (None, initial.voxel_encoder)):
        raise ValueError("voxel cloning requires a matching voxel initialization")
    data_config = json.loads((args.dataset / "config.json").read_bytes())
    if data_config["dev_manifest_sha256"] != digest(manifest):
        raise ValueError("development split differs from the prepared data")
    specialists = {family: JointPolicy.load(path).eval() for family, path in args.specialist}
    if voxel and specialists:
        raise ValueError("specialist distillation requires clearance observations")
    if any(teacher.observation_width not in LAYOUT_WIDTHS.values() or teacher.observation_width > LAYOUT_WIDTHS[args.layout]
           for teacher in specialists.values()):
        raise ValueError("specialist teachers must use an observation prefix available to the actor")
    specialist_packets = [teacher.actions for teacher in specialists.values()]
    obs, labels, families, challenges, vocabulary, inherited, starting = face_data(
        args.dataset, args.layout, parent, initial, specialist_packets,
    )
    teacher_obs = clearance_teacher_rows(data_config, obs) if args.distill and voxel else None
    positions = {tuple(packet): index for index, packet in enumerate(vocabulary.tolist())} if specialists else {}
    teachers = [(torch.tensor(SPECIALIST_FAMILIES[family]), teacher,
                 torch.tensor([positions[tuple(packet)] for packet in teacher.actions.tolist()]))
                for family, teacher in specialists.items()]
    specialist_tags = families
    if args.compound_teacher_sites:
        specialist_tags = compound_specialist_tags(args.dataset, data_config, families, args.compound_teacher_sites)
    elif args.neo_teacher_view:
        grounded_sites = challenges & (obs[:, 3] == 1.) if challenges is not None else None
        specialist_tags = neo_specialist_tags(args.dataset, data_config, families, grounded_sites)
        if args.neo_teacher_target:
            target = FAMILIES.index(f"neo_{args.neo_teacher_target}")
            omitted = next(side for side in SPECIALIST_FAMILIES["neo"] if side != target)
            specialist_tags.masked_fill_(specialist_tags == omitted, -1)
        if args.neo_teacher_view != "native":
            wanted = FAMILIES.index(f"neo_{args.neo_teacher_view}")
            opposite = next(side for side in SPECIALIST_FAMILIES["neo"] if side != wanted)
            teacher = specialists["neo"]
            teachers = [(ids, model, actions) for ids, model, actions in teachers if model is not teacher]
            indices = torch.tensor([positions[tuple(packet)] for packet in teacher.actions.tolist()])
            teachers.extend(((torch.tensor([wanted]), teacher, indices),
                             (torch.tensor([opposite]), fold_reflection(teacher, 1.), indices)))
    torch.manual_seed(args.seed)
    if voxel and not args.initialize:
        actor = JointPolicy(VOXEL_WIDTH, vocabulary, args.hidden_width or 192,
                            residual_blocks=args.residual_blocks or 0, voxel_encoder=encoder or "compact")
    else:
        actor = warm_actor(initial, obs.shape[1], vocabulary, starting,
                           hidden_width=args.hidden_width, residual_blocks=args.residual_blocks,
                           obstacle_encoder=args.obstacle_encoder)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=args.lr, weight_decay=1e-5)
    rng = dataset_rng(args.seed)
    weights = demonstration_weights(obs, vocabulary, labels, families, challenges, args.ordinary_fraction,
                                    args.challenge_emphasis, args.launch_emphasis)
    weights = last_archive_weights(weights, families, data_config, args.last_archive_share)
    symmetry = reflection_map(obs.shape[1], vocabulary) if args.reflection_weight else None
    jump_packets = vocabulary[:, 2] == 1 if args.jump_loss else None
    if jump_packets is not None and (challenges is None or not jump_packets.any() or jump_packets.all()):
        raise ValueError("jump decision loss requires obstacle annotations and both jump and grounded packets")
    args.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    with ExitStack() as stack:
        resources, physics = resources_for(stack)
        if data_config["physics"] != physics:
            raise ValueError("physics differs from the prepared data")
        batches = [stack.enter_context(closing(batch_for(raw, args.slots, resources, args.layout, record=True)))
                   for _, raw in dev]
        write_json(args.out / "config.json", {**serialized_args(args), "physics": physics,
                   "dataset_sha256": dataset_digest(args.dataset),
                   "runtime": runtime_provenance(), "parent_sha256": digest(args.parent.read_bytes()),
                   "initialize_sha256": digest((args.initialize or args.parent).read_bytes()),
                   "specialist_sha256": {family: digest(path.read_bytes()) for family, path in args.specialist},
                   "action_vocabulary": vocabulary.tolist()})
        best = None
        status = status_at(args)
        examples_per_epoch = args.examples_per_epoch or len(weights)
        for epoch in range(args.epochs + 1):
            losses = []
            if epoch:
                actor.train()
                seen = 0
                order = torch.multinomial(weights, examples_per_epoch, replacement=True, generator=rng)
                for index, ids in enumerate(order.split(args.minibatch)):
                    if index % 32 == 0 and status_at(args) != "budget complete":
                        break
                    states = obs[ids].clone()
                    if args.velocity_noise:
                        states[:, :3] += torch.randn(states[:, :3].shape, generator=rng) * args.velocity_noise
                        states[:, :3].clamp_(-1., 1.)
                    outputs = actor(states)
                    logits = outputs / actor.temperature
                    loss = F.cross_entropy(logits, labels[ids])
                    if jump_packets is not None:
                        grounded = challenges[ids] & (states[:, 3] == 1.)
                        if grounded.any():
                            loss += args.jump_loss * jump_decision_loss(logits[grounded], labels[ids[grounded]], jump_packets)
                    if teachers:
                        loss += args.specialist_weight * specialist_loss(logits, states, specialist_tags[ids], teachers)
                    if symmetry is not None:
                        loss += args.reflection_weight * reflection_loss(actor, states, outputs, symmetry, actor.temperature)
                    ordinary = families[ids] == 0
                    if args.distill and ordinary.any():
                        teacher_states = (teacher_obs[ids[ordinary]] if voxel else states[ordinary, :CLEARANCE_WIDTH])
                        with torch.no_grad():
                            expected = (parent(teacher_states) / parent.temperature).softmax(dim=-1)
                        log_probs = (outputs[ordinary] / actor.temperature).log_softmax(dim=-1)[:, inherited]
                        loss += args.distill * F.kl_div(log_probs, expected, reduction="batchmean")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                    seen += len(ids)
                status = status_at(args)
                log(args.out / "updates.jsonl", {"epoch": epoch, "samples": seen,
                    "loss": float(np.mean(losses)) if losses else None, "wall_seconds": perf_counter() - start})
            if epoch % args.every == 0 or epoch == args.epochs or status != "budget complete":
                path = args.out / f"epoch-{epoch:04}.pt"
                save_actor(path, actor)
                row = assess(actor, path, epoch, float(np.mean(losses)) if losses else None,
                             dev, batches, args, start, ghosts=True)
                log(args.out / "evaluations.jsonl", row)
                if best is None or best["counter"] == 0 or row["score"] > best["score"]:
                    best = row
                    write_json(args.out / "best.json", best)
                print(json.dumps({key: row[key] for key in ("counter", "loss", "score", "family_scores", "wall_seconds")}),
                      flush=True)
            if status != "budget complete":
                break
        actor = JointPolicy.load(best["checkpoint"])
        calibration = []
        for temperature in args.temperatures:
            status = status_at(args)
            if status != "budget complete":
                break
            actor.temperature = temperature
            path = args.out / f"calibrated-{temperature:.3f}.pt"
            save_actor(path, actor)
            row = assess(actor, path, best["counter"], best["loss"], dev, batches, args, start)
            calibration.append(row)
            log(args.out / "calibration.jsonl", row)
        calibrated = max(calibration, key=lambda row: row["score"], default=best)
        write_json(args.out / "summary.json", {"status": status, "best": best, "calibrated": calibrated})
        print(json.dumps({key: calibrated[key] for key in ("checkpoint", "temperature", "score", "family_scores")}),
              flush=True)


def serialized_args(args):
    result = {key: str(value) if isinstance(value, (Path, datetime)) else value for key, value in vars(args).items()}
    if "specialist" in result:
        result["specialist"] = {family: str(path) for family, path in args.specialist}
    return result


def add_dev_arguments(parser):
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--eval-seed", type=positive, default=5738000)
    parser.add_argument("--samples", type=positive, default=24)
    parser.add_argument("--slots", type=positive, default=12)
    parser.add_argument("--deadline", type=parse_aware)
    parser.add_argument("--ordinary-fraction", type=float, default=.5)
    parser.add_argument("--challenge-emphasis", type=float, default=1.)
    parser.add_argument("--launch-emphasis", type=float, default=1.,
                        help="rehearsal weight for grounded jump requests on unusual routes")
    parser.add_argument("--last-archive-share", type=float,
                        help="sample fraction from the last merged archive within families seen in both inputs")
    parser.add_argument("--reflection-weight", type=float, default=0.,
                        help="imitation loss weight for agreement across mirrored observations and actions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--seed", type=positive, default=7733204)
    common.add_argument("--layout", choices=LAYOUTS, default="clearance_3d")
    extract = sub.add_parser("prepare", parents=[common])
    extract.add_argument("--train", type=Path, action="append", default=[])
    extract.add_argument("--dev", type=Path)
    extract.add_argument("--historical", type=Path,
                         default=PROJECT / "artifacts/night/runs/joint-refine-rehearsal/config.json")
    extract.add_argument("--historical-count", type=int, default=0,
                         help="historical training witnesses for explicitly labeled diagnostics")
    fit = sub.add_parser("clone", parents=[common])
    add_dev_arguments(fit)
    fit.add_argument("--dataset", type=Path, required=True)
    fit.add_argument("--parent", type=Path, default=PROJECT / "artifacts/night/frozen/policy.pt",
                     help="ordinary distillation teacher and default initialization")
    fit.add_argument("--initialize", type=Path, help="continue cloning from a trained checkpoint")
    fit.add_argument("--epochs", type=positive, default=32)
    fit.add_argument("--hidden-width", type=positive, help="expand the warm actor's hidden layers")
    fit.add_argument("--residual-blocks", type=int, help="expand the warm actor with identity-initialized residual blocks")
    fit.add_argument("--obstacle-encoder", action="store_true", help="embed the runway or flank depth profiles")
    fit.add_argument("--voxel-encoder", choices=VOXEL_ENCODERS, help="spatial encoder for the voxel observation")
    fit.add_argument("--every", type=positive, default=4)
    fit.add_argument("--minibatch", type=positive, default=512)
    fit.add_argument("--examples-per-epoch", type=positive, help="set the sampled label budget between epoch logs")
    fit.add_argument("--lr", type=float, default=.0003)
    fit.add_argument("--distill", type=float, default=.3)
    fit.add_argument("--velocity-noise", type=float, default=.012)
    fit.add_argument("--jump-loss", type=float, default=0.,
                     help="additional jump decision loss at grounded annotated obstacle ticks")
    fit.add_argument("--specialist", type=specialist_path, action="append", default=[],
                     help="obstacle teacher as family=checkpoint, grouping both Neo sides together")
    fit.add_argument("--specialist-weight", type=float, default=0.)
    fit.add_argument("--neo-teacher-view", choices=("native", "left", "right"),
                     help="teach grounded Neo decisions in the last archive with original or one canonical approach side")
    fit.add_argument("--neo-teacher-target", choices=("left", "right"),
                     help="apply Neo teacher loss only on the selected physical side")
    fit.add_argument("--compound-teacher-sites", choices=("course", "obstacle"),
                     help="teach each annotated destination in the final connected-course archive")
    fit.add_argument("--temperatures", type=float, nargs="+", default=(.45, .60, .75, .90, 1.05))
    args = parser.parse_args()
    configure_runtime()
    if args.command == "prepare":
        if args.historical_count < 0:
            parser.error("--historical-count must be nonnegative")
        prepare(args)
    else:
        if (not 0 < args.ordinary_fraction < 1 or not np.isfinite(args.lr) or args.lr <= 0
                or (args.voxel_encoder and args.layout != VOXEL_LAYOUT)
                or (args.obstacle_encoder and args.layout == VOXEL_LAYOUT)
                or (args.residual_blocks is not None and args.residual_blocks < 0)
                or not 0 <= args.distill or not 0 <= args.velocity_noise
                or not np.isfinite(args.jump_loss) or args.jump_loss < 0
                or not np.isfinite(args.specialist_weight) or args.specialist_weight < 0
                or bool(args.specialist_weight) != bool(args.specialist)
                or len(dict(args.specialist)) != len(args.specialist)
                or (args.neo_teacher_view and "neo" not in dict(args.specialist))
                or (args.neo_teacher_target and not args.neo_teacher_view)
                or (args.compound_teacher_sites and (args.neo_teacher_view or not args.specialist))
                or (args.last_archive_share is not None and not 0 < args.last_archive_share < 1)
                or not np.isfinite(args.reflection_weight) or args.reflection_weight < 0
                or any(not np.isfinite(value) or value <= 0
                       for value in (args.challenge_emphasis, args.launch_emphasis))
                or any(not np.isfinite(value) or value <= 0 for value in args.temperatures)
                or len({f"{value:.3f}" for value in args.temperatures}) != len(args.temperatures)):
            parser.error("invalid clone optimizer, augmentation, or calibration settings")
        clone(args)


if __name__ == "__main__":
    main()

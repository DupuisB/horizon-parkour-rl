"""Prepare certified auxiliary observations and regularize the diverse PPO actor."""

from collections import Counter, defaultdict
from contextlib import closing
import json
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

from campaign_ppo import divergence_from_prior
from campaign_regressions import BENCHMARKS
from campaign_training import FAMILIES, bytes_at, dataset_rng
from diverse_splits import digest
from horizon_parkour.staged import Arrival, ArrivalArchive
from multicourse_policy import geometry, trace_data
from parkour_campaign_audit import course_fingerprint
from parkour_native_search import WORLD_SEED
from refine_multicourse import joint_labels


# The primary V3 train manifest listed in the original sealed split audit.
V3_TRAIN_SHA256 = "7d5285a3ed2e01e2d4638735476691013a37064746e8e9d8ecee12ef51a41b63"
BC_HARD_BUCKETS = {"hard_gaps", "ceilings", "flat_aligned_neos", "dense_multi_obstacle", "sparse_route"}


def identities(rows):
    """Compare both file identities and palette-independent canonical occupancies."""
    return {value for row in rows for key, value in row.items()
            if key in ("id", "sha256", "course_sha256", "occupancy_sha256", "canonical_geometry_sha256")}


def v3_rehearsal_rows(path, dataset, frozen, diverse_train, *, seed, per_family):
    raw = path.read_bytes()
    if digest(raw) != V3_TRAIN_SHA256:
        raise ValueError("V3 rehearsal requires the archived V3-only train manifest")
    suite = path.parent.parent / "sealed/suite.json"
    seal = bytes_at(suite, BENCHMARKS["v3-sealed"][1])
    sealed = json.loads(seal)["courses"]
    if len(sealed) != 28 or len({row["canonical_geometry_sha256"] for row in sealed}) != 28:
        raise ValueError("V3 rehearsal requires all 28 sealed exclusions")

    excluded = identities(sealed)
    if excluded & identities(row for row, _ in diverse_train):
        raise ValueError("diverse training contains a sealed V3 course or occupancy")
    for split in ("dev", "held-out"):
        # Read only the exclusion metadata, with the original freeze's digest.
        manifest = bytes_at(dataset / split / "manifest.jsonl", frozen["splits"][split]["manifest_sha256"])
        excluded.update(identities(json.loads(line) for line in manifest.splitlines()))

    families = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        if row["split"] != "train" or row["status"] != "success" or identities([row]) & excluded:
            raise ValueError(f"V3 rehearsal source overlaps an exclusion or is not verified train: {row['id']}")
        families[row["family"]].append(row)
    if set(families) != set(FAMILIES) or any(len(rows) < per_family for rows in families.values()):
        raise ValueError("V3 rehearsal has insufficient certified training courses per family")
    rng = Random(seed)
    return [row for family in FAMILIES
            for row in rng.sample(sorted(families[family], key=lambda row: row["id"]), per_family)]


def checked_witnesses(courses, excluded_fingerprints, excluded_occupancies):
    for row, raw in courses:
        if row["split"] != "train" or digest(raw) != row["sha256"]:
            raise ValueError(f"expected a certified train witness: {row['id']}")
    return [(row, raw) for row, raw in courses if row["fingerprint"] not in excluded_fingerprints
            and row["occupancy_sha256"] not in excluded_occupancies]


def replay_witness(row, batch, archive=None):
    actions = np.asarray([(*action, 0) for action in row["actions"]], dtype=np.int64)
    obs, info = batch.reset(seed=WORLD_SEED)
    states = []
    for i, packet in enumerate(actions):
        states.append(obs[0].copy())
        if archive is not None:
            stage = int(batch.passed[0])
            state = batch._state(info, 0)
        obs, _, terminal, truncated, info = batch.step(packet[None, :])
        if truncated[0] or bool(terminal[0]) != (i + 1 == len(actions)):
            raise ValueError(f"certified witness ended at an unexpected tick: {row['id']}")
        if archive is not None:
            if i and info["jumped"][0]:
                archive.add(stage, Arrival(WORLD_SEED, tuple(map(tuple, row["actions"][:i])), state))
            if not terminal[0] and batch.passed[0] > stage:
                archive.add(stage + 1, Arrival(WORLD_SEED, tuple(map(tuple, row["actions"][:i + 1])),
                                               batch._state(info, 0)))
    if batch.passed[0] != batch.stage_count:
        raise ValueError(f"certified witness missed a marked landing: {row['id']}")
    return states, actions


def witness_tensors(courses, source, resources, layout, batch_for, hard_weight, *, archives=None):
    observations, packets, weights = [], [], []
    ticks = 0
    for row, raw in courses:
        with closing(batch_for(raw, 1, resources, layout)) as batch:
            archive = ArrivalArchive() if archives is not None else None
            states, actions = replay_witness(row, batch, archive)
            ticks += batch.native_ticks
        if archive is not None:
            archives[row["fingerprint"]] = tuple((stage, entry) for stage in sorted(archive.stages)
                                                for entry in archive.at(stage))
        observations.extend(states)
        packets.extend(actions)
        weight = hard_weight if BC_HARD_BUCKETS.intersection(row["buckets"]) else 1.0
        weights.extend([weight / len(actions)] * len(actions))
    return (torch.from_numpy(np.asarray(observations)), joint_labels(np.asarray(packets), source.actions),
            torch.tensor(weights, dtype=torch.float64)), ticks


def v3_observations(path, rows, resources, layout, *, exclusions=(frozenset(), frozenset())):
    observations, weights = [], []
    ticks = 0
    for row in rows:
        identity = row["id"]
        course = bytes_at(path.parent / f"{identity}.course.json", row["course_sha256"])
        occupancy = geometry(course)
        if occupancy != row["canonical_geometry_sha256"]:
            raise ValueError(f"V3 train occupancy changed: {identity}")
        if occupancy in exclusions[1] or course_fingerprint(json.loads(course)) in exclusions[0]:
            raise ValueError(f"V3 rehearsal overlaps the benchmark: {identity}")
        trace = json.loads(bytes_at(path.parent / f"{identity}.json", row["replay_sha256"]))
        (states, _), used = trace_data(course, trace, resources, layout)
        observations.append(states)
        weights.extend([1 / len(states)] * len(states))
        ticks += used
    return (torch.from_numpy(np.concatenate(observations)), torch.tensor(weights, dtype=torch.float64)), ticks


class ActorAuxiliary:
    def __init__(self, policy, prior, witness, v3, args):
        self.policy = policy
        self.prior = prior.eval().requires_grad_(False)
        self.witness = witness
        self.v3 = v3
        self.args = args
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
        self.bc_rng = dataset_rng(args.seed ^ 0x2491)
        self.live_rng = dataset_rng(args.seed ^ 0x411B)
        self.v3_rng = dataset_rng(args.seed ^ 0x7967)

    def state_dict(self):
        return {"optimizer": self.optimizer.state_dict(), "bc_rng": self.bc_rng.get_state(),
                "live_rng": self.live_rng.get_state(), "v3_rng": self.v3_rng.get_state()}

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        for name in ("bc_rng", "live_rng", "v3_rng"):
            getattr(self, name).set_state(state[name])

    def logits(self, states):
        features = self.policy.extract_features(states)
        return self.policy.action_net(self.policy.mlp_extractor.forward_actor(features))

    def update(self, live):
        totals = Counter()
        self.policy.train()
        for _ in range(self.args.aux_batches):
            terms = {}
            if self.witness is not None:
                states, labels, weights = self.witness
                ids = torch.multinomial(weights, 256, replacement=True, generator=self.bc_rng)
                terms["witness_bc"] = F.cross_entropy(self.logits(states[ids]), labels[ids])
            if self.args.live_kl_weight:
                ids = torch.randint(len(live), (256,), generator=self.live_rng)
                states = live[ids]
                terms["live_kl"] = divergence_from_prior(self.logits(states), states, self.prior)
            if self.v3 is not None:
                states, weights = self.v3
                ids = torch.multinomial(weights, 256, replacement=True, generator=self.v3_rng)
                states = states[ids]
                terms["v3_kl"] = divergence_from_prior(self.logits(states), states, self.prior)
            coefficients = {"witness_bc": self.args.bc_weight, "live_kl": self.args.live_kl_weight,
                            "v3_kl": self.args.v3_kl_weight}
            loss = sum(coefficients[key] * value for key, value in terms.items())
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            totals.update({key: float(value.detach()) for key, value in terms.items()})
        return {key: value / self.args.aux_batches for key, value in totals.items()}

"""Single-writer storage policy for newly created managed runs."""

from collections import deque
from hashlib import sha256
import json
import shutil

from best_recording import (
    OptionalReplayPublication, ReplayConflict, geometry_hash, immutable_bytes,
    replace_head, training_manifest, validate_recording,
)
from overnight_report import write_bytes

MIB = 1024 * 1024
POLICY = {
    "version": 1,
    "recent_attempts": 32,
    "selected_successes": 4,
    "evaluation_recordings": 256,
    "trace_bytes": MIB,
    "manifest_bytes": 16 * 1024,
    "staging_files": 2,
    "staging_bytes": MIB,
    "queue_bytes": 0,
    "minimum_free_bytes": 512 * MIB,
}
# Conservative maxima, including independent Best/Latest, an admission
# slot, two heads, and staging. Per-file caps enforce the total byte cap.
_TRAINING_SLOTS = POLICY["recent_attempts"] + POLICY["selected_successes"] + 3
POLICY["max_traces"] = _TRAINING_SLOTS + POLICY["evaluation_recordings"]
POLICY["max_files"] = POLICY["max_traces"] + _TRAINING_SLOTS + 2 + POLICY["staging_files"]
POLICY["max_bytes"] = (POLICY["max_traces"] * POLICY["trace_bytes"]
                       + (_TRAINING_SLOTS + 2) * POLICY["manifest_bytes"] + POLICY["staging_bytes"])


def encode(data):
    return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


class ManagedRecordings:
    """Bound occupancy by reserving room for one transaction before eviction.

    The worker owns a fresh run directory for its entire lifetime. A failed
    transaction can be retried with identical bytes. Persistent errors disable
    optional writes, so leftovers cannot accumulate.
    """

    def __init__(self, run, course, course_sha256, policy, *, record_attempts):
        if policy != POLICY:
            raise ValueError("unsupported replay retention policy")
        self.run = run
        self.course = course
        self.course_sha256 = course_sha256
        self.geometry_sha256 = geometry_hash(course)
        self.record_attempts = record_attempts
        self.publication = OptionalReplayPublication()
        self.recent = deque()
        self.successes = set()
        self.evaluations = {}
        self.best = None
        self.latest = None
        self.committed = None
        self.superseded_best = None
        self.staging = run / "replay-pending"

    def start(self):
        self.staging.mkdir()
        (self.run / "attempts").mkdir()

    def drop(self, reason, identity):
        diagnostics = self.publication.diagnostics
        key = f"dropped_{reason}"
        diagnostics[key] = diagnostics.get(key, 0) + 1
        if diagnostics[key] == 1:
            print(f"Optional replay skipped ({reason}): {identity}", flush=True)

    def allowed(self, identity):
        if self.publication.diagnostics["status"] == "disabled":
            self.drop("disabled", identity)
            return False
        enough = False

        def check():
            nonlocal enough
            # Head replacement can temporarily retain both old and new metadata.
            enough = shutil.disk_usage(self.run).free >= POLICY["minimum_free_bytes"] + 2 * MIB

        if not self.publication.run(check, identity):
            self.drop("storage", identity)
            return False
        if not enough:
            self.drop("disk_reserve", identity)
        return enough

    def payload(self, trace, identity):
        data = encode(trace)
        if len(data) > POLICY["trace_bytes"]:
            self.drop("oversize", identity)
            return None
        return data

    def publish(self, episode, row, trace, *, best):
        """Return (head publication succeeded, newly selected success)."""
        if row["stream"] != "training" or row["id"] != f"train-{episode:08}" or episode < 1:
            raise ValueError("invalid managed training episode")
        selected = (row["status"] == "success" and episode not in self.successes
                    and len(self.successes) < POLICY["selected_successes"])
        if not (best or self.record_attempts or selected) or not self.allowed(row["id"]):
            return False, False
        validate_recording(self.course, row, trace)
        data = self.payload(trace, row["id"])
        if data is None:
            return False, False
        manifest = training_manifest(self.course, self.course_sha256, self.geometry_sha256,
                                     episode, row, sha256(data).hexdigest())
        manifest["retired_through"] = max(0, episode - POLICY["recent_attempts"])
        # Offset zero is the head itself. Absent bits represent known gaps,
        # while a set bit with a missing or corrupt file is a reader error.
        manifest["available_attempts"] = 1 | sum(
            1 << (episode - previous) for previous in self.recent
            if manifest["retired_through"] < previous < episode)
        if self.committed is not None and episode == self.committed[0]["episode"]:
            manifest["available_attempts"] = self.committed[0]["available_attempts"]
        metadata = encode(manifest)
        if len(metadata) > POLICY["manifest_bytes"]:
            raise ValueError("oversized managed replay manifest")
        success = self.publication.run(
            lambda: self.commit(manifest, data, metadata, best, selected), episode)
        if not success:
            self.drop("storage", row["id"])
        return success, success and selected

    def commit(self, manifest, data, metadata, best, selected):
        episode = manifest["episode"]
        identity = manifest["id"]
        if self.committed is not None and episode <= self.committed[0]["episode"]:
            if (manifest, best) != self.committed:
                raise ReplayConflict("managed replay retry differs from committed publication")
        else:
            old_best = self.best
            immutable_bytes(self.run / manifest["trace"], data, staging=self.staging)
            immutable_bytes(self.run / "attempts" / f"{identity}.json", metadata, staging=self.staging)
            if self.record_attempts and self.latest != episode:
                self.write_head("latest-attempt.json", metadata)
                self.latest = episode
            if best and self.best != episode:
                self.write_head("latest-best.json", metadata)
                self.best = episode
            if selected:
                self.successes.add(episode)
            self.recent.append(episode)
            self.committed = manifest, best
            if best and old_best is not None and old_best <= manifest["retired_through"]:
                # Older Best may have been removed from the rolling deque while pinned.
                self.superseded_best = old_best
        if self.superseded_best is not None:
            self.retire(self.superseded_best)
            self.superseded_best = None
        while self.recent and self.recent[0] <= manifest["retired_through"]:
            self.retire(self.recent[0])
            self.recent.popleft()

    def write_head(self, name, metadata):
        write_bytes(self.run / name, metadata, replace_using=replace_head, staging=self.staging)

    def retire(self, episode):
        if episode in self.successes or episode in (self.best, self.latest):
            return
        identity = f"train-{episode:08}.json"
        (self.run / "attempts" / identity).unlink(missing_ok=True)
        (self.run / "replays" / identity).unlink(missing_ok=True)

    def archive_evaluation(self, identity, trace, roles):
        """Archive explicit evaluation representatives once and pin them."""
        if identity in self.evaluations:
            return self.evaluations[identity]
        if "evaluation" not in roles:
            return None
        if len(self.evaluations) >= POLICY["evaluation_recordings"]:
            self.drop("evaluation_capacity", identity)
            return None
        if not self.allowed(identity):
            return None
        data = self.payload(trace, identity)
        if data is None:
            return None
        path = self.run / "replays" / f"{identity}.json"
        if not self.publication.run(lambda: immutable_bytes(path, data, staging=self.staging), identity):
            self.drop("storage", identity)
            return None
        digest = sha256(data).hexdigest()
        self.evaluations[identity] = digest
        return digest

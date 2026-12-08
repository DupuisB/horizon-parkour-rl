"""Additional publication gates for hard, dense and sparse Course v1 layouts."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, prod

from parkour_course_oracle import Receipt, Rejected, assess
from parkour_native_search import aligned_wrap_arc, replay
from parkour_probe_cases import Action, Specimen, xyz


HARD_QUOTAS = ("4+0", "3+1", "4x1", "2bc-gap3", "3bc-gap3")
ALIGNED_QUOTAS = ("neo-1-aligned-dyp0", "neo-2-aligned-dyp0", "neo-3-aligned-dy-2")
OPEN_HARD = {(4, 0, 0): "4+0", (3, 0, 1): "3+1", (4, 1, 0): "4x1", (3, 2, 0): "3x2", (4, 2, -1): "4x2-1"}


@dataclass(frozen=True)
class SparseCut:
    pad: int
    previous_landmark: int
    next_landmark: int
    missing_support_y: int


@dataclass(frozen=True)
class V2Receipt:
    native: Receipt
    mechanics: tuple[tuple[str, ...], ...]
    sparse_route: tuple[SparseCut, ...]
    bounds: tuple[int, int, int]


def studio_bounds(course: dict) -> tuple[int, int, int]:
    xs, ys, zs = zip(*(xyz(block["position"]) for block in course["blocks"]), strict=True)
    dimensions = (max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1)
    if max(dimensions) > 64 or prod(dimensions) > 16_384:
        raise Rejected("studio-bounds", f"course extent {dimensions} exceeds the import limits")
    return dimensions


def stage_mechanics(plan: Specimen) -> tuple[tuple[str, ...], ...]:
    stages = []
    for (source, target), group in zip(pairwise(plan.pads), plan.obstacles, strict=True):
        dx, dy, dz = (b - a for a, b in zip(source[-1], target[0], strict=True))
        major, minor = sorted((max(0, abs(dx) - 1), max(0, abs(dz) - 1)), reverse=True)
        labels = {obstacle.kind for obstacle in group}
        if not group and (key := OPEN_HARD.get((major, minor, dy))) and (minor or not (dx and dz)):
            labels.add(key)
        if (major, minor) == (3, 0) and not (dx and dz):
            labels.update(f"{kind[:3]}-gap3" for kind in tuple(labels) if kind.startswith(("2bc-", "3bc-")))
        stages.append(tuple(sorted(labels)))
    return tuple(stages)


def require_density(stages: tuple[tuple[str, ...], ...]) -> None:
    if len(stages) in (1, 2):
        return
    occupied = {3 * index // len(stages) for index, labels in enumerate(stages) if labels}
    diversity = {label for stage in stages for label in stage}
    if not 6 <= len(stages) <= 12 or occupied != {0, 1, 2} or len(diversity) < 2:
        raise Rejected("density", "long courses need certified mechanics in the opening, middle and finish")


def sparse_shortcut_cuts(course: dict, plan: Specimen, omitted: tuple[int, ...]) -> tuple[SparseCut, ...]:
    """Prove each removed pad disconnects the landmark span, even with indirect detours.

    Action v7 cannot gain two integer support levels in one jump. Include every
    exposed block top, regardless of its distance, headroom or annotated role.
    A missing level therefore makes even the optimistic support graph disconnected.
    """
    if not omitted:
        return ()
    if (len(omitted) > 2 or omitted != tuple(sorted(set(omitted)))
            or any(i <= 0 or i >= len(plan.pads) - 1 for i in omitted)):
        raise Rejected("sparse-route", "omit one or two distinct interior support pads")
    landmarks = set(range(len(plan.pads))) - set(omitted)
    if len(landmarks) < 3:
        raise Rejected("sparse-route", "retain at least one rewarded route target")
    occupied = {xyz(block["position"]) for block in course["blocks"]}
    cuts = []
    for index in omitted:
        before = max(i for i in landmarks if i < index)
        after = min(i for i in landmarks if i > index)
        level = plan.pads[index][0][1]
        if not plan.pads[before][0][1] < level < plan.pads[after][0][1]:
            raise Rejected("sparse-shortcut", f"pad {index} does not separate the landmark elevations")
        remaining = occupied - set(plan.pads[index])
        if any(y == level and (x, y + 1, z) not in remaining for x, y, z in remaining):
            raise Rejected("sparse-shortcut", f"another exposed block can bridge omitted pad {index} at Y={level}")
        cuts.append(SparseCut(index, before, after, level))
    return tuple(cuts)


def certify(course: dict, plan: Specimen, actions: list[Action], resources, *, omitted: tuple[int, ...] = ()) -> V2Receipt:
    native = assess(course, plan, actions, resources, omitted=omitted)
    stages = stage_mechanics(plan)
    require_density(stages)
    if any("-aligned-dy" in label for labels in stages for label in labels):
        frames = replay(course, actions, resources)
        start = 0
        for i, (launch, end) in enumerate(native.jumps):
            for obstacle in plan.obstacles[i]:
                if "-aligned-dy" in obstacle.kind and aligned_wrap_arc(
                    obstacle, plan.pads[i][-1], plan.pads[i + 1][0], frames, actions, start, launch, end
                ) is None:
                    raise Rejected("aligned-neo", f"jump {i + 1} lacks the aligned sprint arc for {obstacle.kind}")
            start = end
    return V2Receipt(native, stages, sparse_shortcut_cuts(course, plan, omitted), studio_bounds(course))


def quota_counts(receipts: list[V2Receipt]) -> Counter:
    return Counter(label for receipt in receipts for label in {label for stage in receipt.mechanics for label in stage})


def require_quotas(receipts: list[V2Receipt]) -> None:
    floor = max(2, ceil(len(receipts) / 12))
    counts = quota_counts(receipts)
    missing = {label: floor - counts[label] for label in (*HARD_QUOTAS, *ALIGNED_QUOTAS) if counts[label] < floor}
    if missing:
        raise Rejected("coverage", f"missing V2 mechanic quotas {missing}")
    sparse = Counter(len(receipt.sparse_route) for receipt in receipts)
    if not (sparse[1] and sparse[2] and sparse[1] + sparse[2] >= floor):
        raise Rejected("coverage", "missing sparse courses with one and two mandatory unmarked pads")
    long = sum(len(receipt.mechanics) >= 6 for receipt in receipts)
    if long * 3 < len(receipts):
        raise Rejected("coverage", "at least a third of the batch must be dense long courses")

"""Compare PPO continuation sources with the training commit recorded in the run."""

import ast
import re
from subprocess import CalledProcessError, check_output


ENTRY_POINT = "research/scripts/diverse_ppo.py"
TRAJECTORY_SOURCES = (
    ENTRY_POINT,
    "research/scripts/campaign_ppo.py",
    "research/scripts/campaign_training.py",
    "research/scripts/diverse_ppo_aux.py",
    "research/scripts/diverse_splits.py",
    "research/scripts/evaluate_diverse_ppo.py",
    "research/scripts/multicourse_policy.py",
    "research/scripts/refine_multicourse.py",
    "research/scripts/staged_training.py",
    "python/horizon_parkour/__init__.py",
    "python/horizon_parkour/experimental_rewards.py",
    "python/horizon_parkour/full_map.py",
    "python/horizon_parkour/ppo.py",
    "python/horizon_parkour/staged.py",
    "python/horizon_parkour/staged_ppo.py",
    "python/horizon_parkour/research/mixed_staged.py",
    "python/horizon_parkour/research/plr.py",
)


def trajectory_source(path, source):
    if path != ENTRY_POINT:
        return source
    # Resume receipt validation can evolve independently of the training trajectory.
    (resume,) = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "carry_run"]
    lines = source.splitlines(keepends=True)
    return "".join(lines[:resume.lineno - 1] + lines[resume.end_lineno:])


def check_resume_sources(root, git_head, *, expanded_pool):
    if not re.fullmatch(r"[0-9a-f]{40}", git_head):
        raise ValueError("resume requires the original training commit")
    paths = (*TRAJECTORY_SOURCES, "research/scripts/diverse_train_pool.py") if expanded_pool else TRAJECTORY_SOURCES
    for path in paths:
        try:
            recorded = check_output(["git", "show", f"{git_head}:{path}"], cwd=root, encoding="utf-8")
        except CalledProcessError as error:
            raise ValueError(f"cannot read original resume source {path} at {git_head}") from error
        current = (root / path).read_text(encoding="utf-8")
        if trajectory_source(path, current) != trajectory_source(path, recorded):
            raise ValueError(f"resume training source differs from {git_head}: {path}")

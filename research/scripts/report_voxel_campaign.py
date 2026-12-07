"""Render matched v4 outcomes, selection evidence, and native failure counts."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from subprocess import check_output

from campaign_results import bottleneck, read_results, table
from finalize_voxel_campaign import REGRESSIONS
from horizon_parkour.research.joint_policy import JointPolicy
from train_report import write_json, write_text
from run_voxel_campaign import json_read, jsonl


ACTORS = ("candidate", "historical", "matched_baseline")
LABELS = ("v4 voxel", "v3 197ch", "v3 matched 44ch")
TRIAL = ("id", "world_seed", "intervention_after_landing", "profile", "delay", "family")
RECOVERY_PROTOCOL = ("dev_manifest_sha256", "seed", "slots", "samples", "profiles", "physics",
                     "practice_starts", "training_updates")


def counts(metric):
    return f"{metric['finishes']:,}/{metric['attempts']:,}"


def percent(metric):
    return f"{counts(metric)} ({metric['finish_rate']:.1%})"


def measure(summary, family):
    groups = summary["groups"]
    return groups["all"]["all"] if family == "All" else groups["family"][family]


def sampled(summary, family="All"):
    return measure(summary, family)["canonical"]["sampled"]


def macro(summary):
    return mean(sampled(summary, family)["finish_rate"] for family in summary["groups"]["family"]
                if family != "ordinary")


def split_section(name, summaries, source):
    rows = []
    for family in (*summaries["candidate"]["groups"]["family"], "All"):
        measures = [measure(summaries[role], family) for role in ACTORS]
        cells = [f"{percent(row['canonical']['sampled'])} · {counts(row['canonical']['greedy'])} · "
                 f"{counts(row['offset']['sampled'])}" for row in measures]
        rows.append([family, str(measures[0]["courses"]), *cells])
    return [f"## {name}", "",
            "Each cell gives original sampled finishes, original greedy finishes, and offset sampled finishes.", "",
            *table(["Family", "Courses", *LABELS], rows), "", f"[Trial protocol]({source})", ""]


def recovery(out, frozen):
    configs, cases = {}, {}
    for role in ACTORS:
        path = out / "recovery" / role
        configs[role] = json_read(path / "config.json")
        summary = json_read(path / "summary.json")
        rows = jsonl(path / "episodes.jsonl")
        cases[role] = {tuple(row[key] for key in TRIAL): row for row in rows}
        actor = next(row for row in frozen["checkpoints"] if row["role"] == role)
        if (len(cases[role]) != len(rows) or len(rows) != summary["all"]["attempts"]
                or configs[role]["checkpoint_sha256"] != actor["sha256"]
                or configs[role]["practice_starts"] or configs[role]["training_updates"]):
            raise ValueError(f"recovery evidence is incomplete for {role}")
    first = ACTORS[0]
    if any(cases[role].keys() != cases[first].keys() or any(configs[role][key] != configs[first][key]
           for key in RECOVERY_PROTOCOL) for role in ACTORS[1:]):
        raise ValueError("post-landing recovery assignments differ")
    by_family = {}
    for family in (*sorted({key[-1] for key in cases[first]}), "All"):
        keys = [key for key in cases[first] if family == "All" or key[-1] == family]
        changed = [key for key in keys if all(cases[role][key]["excluded_imitation_ticks"] for role in ACTORS)]
        by_family[family] = {
            "assignments": len(keys), "all_three_changed": len(changed),
            "finishes": {role: sum(cases[role][key]["status"] == "success" for key in keys) for role in ACTORS},
            "all_changed_finishes": {role: sum(cases[role][key]["status"] == "success" for key in changed)
                                     for role in ACTORS},
        }
    write_json(out / "paired-recovery.json", by_family)
    rows = [[family, str(row["assignments"]), *(str(row["finishes"][role]) for role in ACTORS),
             str(row["all_three_changed"]), *(str(row["all_changed_finishes"][role]) for role in ACTORS)]
            for family, row in by_family.items()]
    seed, attempts = configs[first]["seed"], configs[first]["samples"]
    return ["## Native post-landing recovery", "",
            f"All actors used seed `{seed}` and {attempts} assignments per development course. The last three columns "
            "condition on a changed control for all three actors. They depend on all three reaching the scheduled landing "
            "and having a control available to change.", "",
            *table(["Family", "Assignments", *LABELS, "All changed", *(label + " finished" for label in LABELS)], rows),
            "", "[Paired recovery counts](paired-recovery.json)", ""]


def ablation(out, ranking):
    phase = json_read(out / "cloning-selection.json")
    rows = []
    for encoder, result in phase["best"].items():
        updates = jsonl(out / f"clone-{encoder}/updates.jsonl")
        draws = sum(row["samples"] for row in updates if row["epoch"] <= result["counter"])
        measured = result["family_scores"]
        unusual = mean(row[0] for key, row in measured.items() if key != "ordinary")
        rows.append([encoder, str(result["counter"]), f"{draws:,}", f"{result['score']:.4f}",
                     f"{measured['ordinary'][0]:.1%}", f"{unusual:.1%}"])
    training = []
    tuning = {"compact BC": phase["best"]["compact"], "deep BC": phase["best"]["deep"],
              "PPO start": phase["selected"]}
    for name in ("ppo", "follow-up"):
        path = out / name / "summary.json"
        if path.exists():
            run = json_read(path)
            last = run["last"]
            tuning[name] = run["best"]
            training.append([name, f"{last['wall_seconds'] / 60:.1f}", f"{last['counter']:,}",
                             f"{last['trained_ticks']:,}", f"{last['native_ticks']:,}",
                             f"{last['practice_starts']:,}", f"{last['disturbed_controls']:,}",
                             f"{run['best']['counter']:,}", f"{run['best']['score']:.4f}"])
    decision = json_read(out / "follow-up-decision.json")
    focus = decision["focus"]
    if focus:
        score = decision["families"][focus]
        followup = (f"The follow-up focused on **{focus}** after {score['obstacle_losses']}/"
                    f"{score['obstacle_entries']} tuning attempts failed at the annotated obstacle.")
    else:
        followup = "The tuning bank did not meet the obstacle-loss and completion-gap thresholds for a follow-up."
    finalists = [[Path(row["audit"]).name, Path(row["checkpoint"]).name, str(row["temperature"]), f"{row['score'][2]:.4f}",
                  "yes" if row["ordinary_meets_90_percent_target"] else "no"] for row in ranking["ranked"]]
    tune_rows = [[family, *(f"{result['family_scores'][family][0]:.1%}" for result in tuning.values())]
                 for family in sorted(phase["selected"]["family_scores"])]
    return [
        "## Development selection and ablations", "",
        "The cloning arms used identical draw counts and tuning attempts at each shared comparison epoch.",
        "", *table(["Encoder", "Epoch", "Draws", "Tuning score", "Ordinary sampled", "Unusual macro sampled"], rows),
        "", f"The encoder selection chose **{phase['encoder']}**. {followup} "
        "[Cloning decision](cloning-selection.json) · [Follow-up decision](follow-up-decision.json)", "",
        *table(["PPO phase", "Minutes", "Windows", "Policy ticks", "Native ticks", "Practice starts", "Changed controls",
                "Best tuning window", "Best tuning score"], training),
        "", "Original-spawn sampled finishes at the selected tuning checkpoints.", "",
        *table(["Family", *tuning], tune_rows),
        "", "The full 132-course development audit ranked the shortlisted checkpoints with the v3 robustness rule.",
        "", *table(["Finalist", "Checkpoint", "Temperature", "Robustness", "Ordinary gate"], finalists),
        "", "[Full development ranking](development-ranking.json)", "",
    ]


def failures(sealed, night, development):
    obstacles = []
    for family in sorted(sealed["candidate"]["challenge_survival"]):
        values = [sealed[role]["challenge_survival"][family]["canonical"]["sampled"] for role in ACTORS]
        obstacles.append([family, *(f"{row['landed']}/{row['entered']}" for row in values)])
    failure_rows, gap_rows = [], []
    for family in sorted(sealed["candidate"]["groups"]["family"]):
        categories = Counter(sampled(sealed["candidate"], family)["failures"])
        failure_rows.append([family, ", ".join(f"{label} {count}" for label, count in categories.most_common(3)) or "None"])
        gap = [sampled(sealed[role], family)["finish_rate"] - sampled(development[role], family)["finish_rate"]
               for role in ACTORS]
        gap_rows.append([family, *(f"{100 * delta:+.1f} pp" for delta in gap)])
    night_rows = [[courses[0]["course"], *(percent(row["canonical"]["sampled"]) for row in courses),
                   *(bottleneck(row["canonical"]) for row in courses)]
                  for courses in zip(*(night[role]["courses"] for role in ACTORS), strict=True)]
    return [
        "## Failure analysis", "",
        "The archived v3 sealed suite reports sampled landings over entries at annotated jumps.",
        "", *table(["Obstacle", *LABELS], obstacles), "",
        *table(["v3 sealed family", "Most frequent v4 terminal failure categories"], failure_rows), "",
        "The overnight bottleneck marks the jump with the largest loss count at each original spawn.",
        "", *table(["Overnight course", *LABELS, "v4 bottleneck", "197ch bottleneck", "44ch bottleneck"], night_rows),
        "", "These differences subtract the development sampled finish rate from the archived v3 sealed rate.",
        "", *table(["Family", *LABELS], gap_rows), "",
    ]


def render(out):
    frozen = json_read(out / "frozen/selection.json")
    ranking = json_read(out / "development-ranking.json")
    development = {row["role"]: json_read(Path(row["development_audit"]["summary"])) for row in frozen["checkpoints"]}
    regressions = {name: read_results(out / "regressions" / name, split="regression", samples=samples)[1]
                   for name, (_, samples) in REGRESSIONS.items()}
    sealed = regressions["v3-sealed"]
    actor = JointPolicy.load(out / "frozen/voxel.pt")
    git_head = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    winner = ranking["ranked"][0]
    lines = [
        "# Horizon parkour v4 voxel representation experiment", "",
        f"The frozen **{actor.voxel_encoder}** CNN came from `{Path(winner['audit']).name}` at "
        f"temperature {actor.temperature:g}. On the archived v3 sealed bank, original-spawn sampled results were "
        f"**{percent(sampled(sealed['candidate']))}** for v4, **{percent(sampled(sealed['historical']))}** for v3 197ch, "
        f"and **{percent(sampled(sealed['matched_baseline']))}** for matched 44ch. [Frozen identity](frozen/selection.json)",
        "",
        f"Unusual-family macro sampled finishes on development were {', '.join(f'{macro(development[role]):.1%}' for role in ACTORS)} "
        f"in actor order. The same statistic on the v3 sealed regression was "
        f"{', '.join(f'{macro(sealed[role]):.1%}' for role in ACTORS)}. The freeze was published at `{frozen['frozen_utc']}`. "
        "The v3 sealed, v2 final, and overnight banks were evaluated as regressions after freeze. This run reused their "
        "published trial protocols and created no new sealed bank.",
        "",
        "The Rust encoder supplies a binary 8×17×11 target-aligned grid and 17 proprioceptive values. Both CNNs use only "
        "those inputs at inference. The 44-channel rehearsal teacher used its archived representation during training. "
        "Re-encoding reused 4,949 v3 witnesses across 3,620 canonical geometries, including inherited training geometries, "
        "and matched all 1,692,629 retained labels. No training geometry was added. [Re-encode log](logs/reencode-final.log)", "",
    ]
    lines.extend(ablation(out, ranking))
    lines.extend(split_section("Full development", development, "development-ranking.json"))
    for name, summaries in regressions.items():
        lines.extend(split_section(name + " regression", summaries, f"regressions/{name}.json"))
    lines.extend(failures(sealed, regressions["overnight-holdout"], development))
    lines.extend(recovery(out, frozen))
    lines.extend([
        "## Runtime verification and reproduction", "",
        f"The experiment head is `{git_head}`. Horizon was pinned at `41f822b659789780f58d32c63ddfb6887ea1b8bf`. "
        "The three local Studio evaluation edits were excluded from experiment commits.", "",
        "```powershell",
        r".\scripts\setup-windows.ps1 -SkipBuild",
        r".\scripts\build-windows.ps1 -PythonOnly",
        r".\.venv\Scripts\python.exe research/run.py reencode_voxel_archive --archive artifacts/v3-campaign/full-data-revised --dev artifacts/v3-campaign/dev/suite-tune.json --out artifacts/v4-repro/data --workers 8",
        r".\.venv\Scripts\python.exe research/run.py run_voxel_campaign --out artifacts/v4-repro --dataset artifacts/v4-repro/data --clone-minutes 48 --ppo-minutes 108 --follow-up-minutes 50",
        r".\.venv\Scripts\python.exe research/run.py finalize_voxel_campaign --out artifacts/v4-repro",
        r".\scripts\verify-windows.ps1",
        r".\.venv\Scripts\python.exe -m unittest discover -s tests/ppo -p test_voxel_policy.py -v",
        "```", "",
        "The [command ledger](logs/commands.jsonl) records exact child commands and deadlines. "
        "Wall-time limits can select different epochs or windows on another machine. [Worker exits](logs/worker-exits.jsonl)", "",
    ])
    for name in ("throughput.md", "verification.md"):
        path = out / name
        if path.exists():
            lines.extend([path.read_text(encoding="utf-8").strip(), ""])
    write_text(out / "REPORT.md", "\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)

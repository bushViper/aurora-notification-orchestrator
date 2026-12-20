"""
Project Aurora — Full Pipeline Orchestrator
===========================================
Usage:
  python codebase/run_pipeline.py [--data user_behavioral_data.csv] [--kb company_kb.md]
                                  [--experiment experiment_results.csv] [--skip-task3] [--check]

Pipeline: Task1 -> Theme Engine -> Template Generator -> Timing Optimizer
          -> Schedule Generator (Iter 0) -> Task3 (RL + Iter 1 + Delta Report)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # codebase/
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)                 # project root

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from aurora_utils import find_behavioral_csv

ITER0_DIR = os.path.join(PROJECT_ROOT, "iteration_0_before_learning")
ITER1_DIR = os.path.join(PROJECT_ROOT, "iteration_1_after_learning")


def ensure_dirs() -> None:
    os.makedirs(ITER0_DIR, exist_ok=True)
    os.makedirs(ITER1_DIR, exist_ok=True)


def step_banner(num: int, title: str) -> None:
    print(f"\n{'='*70}\n  STEP {num}: {title}\n{'='*70}\n")


def copy_iter0_to_iter1() -> None:
    """Copy files that remain unchanged between iterations into iter1."""
    copies = ("user_segments.csv", "communication_themes.csv", "timing_recommendations.csv")
    for name in copies:
        src = os.path.join(ITER0_DIR, name)
        dst = os.path.join(ITER1_DIR, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"   Copied {name} -> iteration_1_after_learning/")


def _run_step(cmd: list[str], label: str) -> bool:
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"\n[ERROR] {label} failed with exit code {result.returncode}.")
        return False
    print(f"\n[OK] {label} complete.")
    return True


def run_full_pipeline(
    data_path: str | None = None,
    kb_path: str | None = None,
    experiment_path: str | None = None,
    skip_task3: bool = False,
    run_check: bool = False,
) -> int:
    pipeline_start = time.time()
    ensure_dirs()

    # ── STEP 1: Task 1 ──────────────────────────────────────────────────────
    step_banner(1, "Task 1 — System Architecture & Intelligence Design")
    t1_cmd = [sys.executable, os.path.join(SCRIPT_DIR, "task1_aurora.py")]
    if data_path:
        t1_cmd += ["--data", data_path]
    if kb_path:
        t1_cmd += ["--kb", kb_path]
    if not _run_step(t1_cmd, "Task 1"):
        return 1

    if data_path is None:
        detected = find_behavioral_csv(PROJECT_ROOT)
        data_path = detected if os.path.exists(detected) else None

    # ── STEP 2: Theme Engine ─────────────────────────────────────────────────
    step_banner(2, "Theme Engine — Octalysis Drive Assignment")
    t_theme_cmd = [sys.executable, os.path.join(SCRIPT_DIR, "theme_engine.py")]
    if not _run_step(t_theme_cmd, "Theme Engine"):
        return 1

    # ── STEP 3: Template Generator ───────────────────────────────────────────
    step_banner(3, "Template Generator — Bilingual Notification Templates")
    t2_cmd = [sys.executable, os.path.join(SCRIPT_DIR, "generate_templates.py")]
    if not _run_step(t2_cmd, "Template Generator"):
        return 1

    # ── STEP 4: Timing Optimizer ─────────────────────────────────────────────
    step_banner(4, "Timing Optimizer — Notification Timing")
    from timing_optimizer import run_timing_optimizer
    orig_cwd = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        run_timing_optimizer(behavioral_path=data_path)
    finally:
        os.chdir(orig_cwd)
    print("\n[OK] Timing Optimizer complete.")

    # ── STEP 5: Schedule Generator (Iteration 0) ─────────────────────────────
    step_banner(5, "Schedule Generator — User Notification Schedules (Iter 0)")
    sched_cmd = [sys.executable, os.path.join(SCRIPT_DIR, "schedule_generator.py")]
    if data_path:
        sched_cmd += ["--data", data_path]
    if not _run_step(sched_cmd, "Schedule Generator (Iter 0)"):
        return 1

    copy_iter0_to_iter1()

    # ── STEP 6: Task 3 — RL + iter1 templates + iter1 schedule + delta ──────
    if skip_task3:
        print("\n[SKIP] Task 3 skipped (--skip-task3).")
    else:
        step_banner(6, "Task 3 — RL Learning + Iter1 Generation + Delta Report")
        exp_path = experiment_path or os.path.join(PROJECT_ROOT, "experiment_results.csv")
        if not os.path.exists(exp_path):
            print(f"[ERROR] Experiment results CSV not found: {exp_path}")
            print("        Provide --experiment <path> or re-run with --skip-task3.")
            return 1
        t3_cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "task3_learning_engine.py"),
            "--experiment",
            exp_path,
        ]
        if not _run_step(t3_cmd, "Task 3"):
            return 1

    # ── OPTIONAL HEALTHCHECK ─────────────────────────────────────────────────
    if run_check:
        step_banner(7, "Artifact Healthcheck & Schema Validation")
        iter_mode = "iter0" if skip_task3 else "all"
        hc_cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, "healthcheck.py"),
            "--root",
            PROJECT_ROOT,
            "--iter",
            iter_mode,
        ]
        if not _run_step(hc_cmd, "Healthcheck"):
            return 1

    elapsed = time.time() - pipeline_start
    mins, secs = divmod(int(elapsed), 60)
    print(f"\n{'='*70}")
    print(f"  PIPELINE COMPLETE — {mins}m {secs}s")
    print(f"{'='*70}")

    for d in (ITER0_DIR, ITER1_DIR):
        if os.path.exists(d):
            print(f"\n  {d}/")
            for f in sorted(os.listdir(d)):
                size = os.path.getsize(os.path.join(d, f))
                print(f"    {f:<45} {size:>10,} bytes")
    for f in ("experiment_results.csv", "learning_delta_report.csv", "README.txt"):
        fpath = os.path.join(PROJECT_ROOT, f)
        if os.path.exists(fpath):
            print(f"  {f:<47} {os.path.getsize(fpath):>10,} bytes")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project Aurora — Full Pipeline")
    parser.add_argument("--data", default=None, help="Path to user_behavioral_data.csv")
    parser.add_argument("--kb", default=None, help="Path to company_kb.md")
    parser.add_argument("--experiment", default=None, help="Path to experiment_results.csv for Task 3")
    parser.add_argument("--skip-task3", action="store_true", help="Stop after Iteration 0 outputs")
    parser.add_argument("--check", action="store_true", help="Run artifact healthcheck after pipeline")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(
        run_full_pipeline(
            data_path=args.data,
            kb_path=args.kb,
            experiment_path=args.experiment,
            skip_task3=args.skip_task3,
            run_check=args.check,
        )
    )

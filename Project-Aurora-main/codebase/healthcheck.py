"""
Project Aurora — Artifact Health & Schema Validator
===================================================
Validates generated Iteration 0, Iteration 1, and delta report artifacts
without calling any external LLM APIs.

Usage:
    python codebase/healthcheck.py [--root .] [--iter iter0|iter1|all]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aurora_utils import read_csv_dicts, validate_template_row

REQUIRED_SEGMENT_COLS = (
    "user_id",
    "segment_id",
    "segment_name",
    "segment_description",
    "lifecycle_stage",
    "activeness_score",
    "churn_risk",
    "dominant_propensity",
    "propensity_gamification",
    "propensity_ai_tutor",
    "propensity_leaderboard",
    "propensity_social",
)

REQUIRED_GOAL_COLS = (
    "segment_id",
    "segment_name",
    "lifecycle_stage",
    "primary_goal",
    "sub_goal",
    "messaging_focus",
    "D0_focus",
    "D1_focus",
    "D8_focus",
    "D30_focus",
    "D30_focus_churned",
    "D30_focus_inactive",
)

REQUIRED_TEMPLATE_COLS = (
    "segment_id",
    "lifecycle_stage",
    "theme_used",
    "template_id",
    "message_title_en",
    "message_title_hi",
    "message_body_en",
    "message_body_hi",
    "cta_text_en",
    "cta_text_hi",
)


def _check_json(path: str, required_keys: tuple[str, ...] = ()) -> tuple[bool, str]:
    if not os.path.exists(path):
        return False, f"MISSING: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        return False, f"INVALID JSON ({path}): {exc}"
    if required_keys and isinstance(data, dict):
        missing = [k for k in required_keys if k not in data]
        if missing:
            return False, f"MISSING KEYS {missing} in {path}"
    return True, f"OK: {path}"


def _check_csv(path: str, required_cols: tuple[str, ...]) -> tuple[bool, list[dict[str, str]], str]:
    if not os.path.exists(path):
        return False, [], f"MISSING: {path}"
    rows = read_csv_dicts(path)
    if not rows:
        return False, [], f"EMPTY CSV: {path}"
    missing = [c for c in required_cols if c not in rows[0]]
    if missing:
        return False, rows, f"MISSING COLUMNS {missing} in {path}"
    return True, rows, f"OK: {path} ({len(rows)} rows)"


def validate_iteration(base_dir: str, label: str) -> dict[str, Any]:
    """Validate all CSV/JSON artifacts inside an iteration directory."""
    checks: list[tuple[str, bool, str]] = []
    warnings: list[str] = []

    if label == "iter0":
        for fname, keys in (
            ("company_north_star.json", ("metric", "justification", "measurable_proxy")),
            ("feature_goal_map.json", ()),
            ("allowed_tone_hook_matrix.json", ("allowed_tones", "disallowed_tones", "octalysis_hooks")),
        ):
            ok, msg = _check_json(os.path.join(base_dir, fname), keys)
            checks.append((fname, ok, msg))

    ok, seg_rows, msg = _check_csv(os.path.join(base_dir, "user_segments.csv"), REQUIRED_SEGMENT_COLS)
    checks.append(("user_segments.csv", ok, msg))
    if ok:
        user_ids = [r["user_id"] for r in seg_rows]
        if len(user_ids) != len(set(user_ids)):
            warnings.append(f"[{label}] Duplicate user_id entries detected in user_segments.csv")
        null_segs = sum(1 for r in seg_rows if not str(r.get("segment_id", "")).strip())
        if null_segs:
            warnings.append(f"[{label}] {null_segs} rows missing segment_id in user_segments.csv")

    ok, _, msg = _check_csv(os.path.join(base_dir, "segment_goals.csv"), REQUIRED_GOAL_COLS)
    checks.append(("segment_goals.csv", ok, msg))

    ok, _, msg = _check_csv(
        os.path.join(base_dir, "communication_themes.csv"),
        ("segment_id", "drive_1", "drive_2", "drive_3", "reasoning"),
    )
    checks.append(("communication_themes.csv", ok, msg))

    ok, tpl_rows, msg = _check_csv(os.path.join(base_dir, "message_templates.csv"), REQUIRED_TEMPLATE_COLS)
    checks.append(("message_templates.csv", ok, msg))
    if ok:
        bad_tpls = 0
        for row in tpl_rows:
            if validate_template_row(row):
                bad_tpls += 1
        if bad_tpls:
            warnings.append(
                f"[{label}] {bad_tpls}/{len(tpl_rows)} templates have quality warnings (length/missing/placeholder)"
            )

    timing_path = os.path.join(base_dir, "timing_recommendations.csv")
    if os.path.exists(timing_path):
        t_rows = read_csv_dicts(timing_path)
        checks.append(("timing_recommendations.csv", bool(t_rows), f"{'OK' if t_rows else 'EMPTY'}: {timing_path} ({len(t_rows)} rows)"))
    else:
        checks.append(("timing_recommendations.csv", False, f"MISSING: {timing_path}"))

    sched_path = os.path.join(base_dir, "user_notification_schedule.csv")
    ok, _, msg = _check_csv(sched_path, ("user_id", "time", "template_id", "channel"))
    checks.append(("user_notification_schedule.csv", ok, msg))

    passed = sum(1 for _, ok_flag, _ in checks if ok_flag)
    return {
        "label": label,
        "directory": base_dir,
        "checks": checks,
        "warnings": warnings,
        "passed": passed,
        "total": len(checks),
        "all_ok": passed == len(checks),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Project Aurora pipeline outputs")
    parser.add_argument("--root", default=".", help="Project root directory containing iteration_* folders")
    parser.add_argument("--iter", choices=("iter0", "iter1", "all"), default="all")
    args = parser.parse_args(argv)

    targets = []
    if args.iter in ("iter0", "all"):
        targets.append(("iter0", os.path.join(args.root, "iteration_0_before_learning")))
    if args.iter in ("iter1", "all"):
        targets.append(("iter1", os.path.join(args.root, "iteration_1_after_learning")))

    overall_ok = True
    for label, path in targets:
        report = validate_iteration(path, label)
        overall_ok = overall_ok and report["all_ok"]
        print(f"\n=== {label.upper()} ({report['passed']}/{report['total']} checks passed) ===")
        for _, ok_flag, msg in report["checks"]:
            prefix = "[PASS]" if ok_flag else "[FAIL]"
            print(f"  {prefix} {msg}")
        for w in report["warnings"]:
            print(f"  [WARN] {w}")

    if args.iter == "all":
        delta_path = os.path.join(args.root, "learning_delta_report.csv")
        ok, _, msg = _check_csv(
            delta_path,
            ("entity_type", "entity_id", "change_type", "metric_trigger", "before_value", "after_value", "explanation"),
        )
        print(f"\n=== DELTA REPORT ===")
        print(f"  {'[PASS]' if ok else '[FAIL]'} {msg}")
        overall_ok = overall_ok and ok

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

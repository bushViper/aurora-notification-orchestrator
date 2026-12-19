#!/usr/bin/env python3
"""
Learning Delta Report Generator — Project Aurora
================================================
Compares Iteration 0 (pre-learning) vs Iteration 1 (post-learning) artifacts
and emits a structured ``learning_delta_report.csv``.

Supports both:
  - Long-form schedule CSVs (one row per notification, joined to user_segments.csv)
  - Wide-form schedule CSVs (with ``notif_*`` or ``notif_count`` columns)
  - User-level Iter 0 timing CSVs (``user_id``, ``top_zone_1``)
  - Segment-level timing CSVs (``segment_id``, ``primary_window``)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aurora_utils import ZONE_TO_WINDOW, read_csv_dicts, safe_float, safe_int, setup_logger

logger = setup_logger("aurora.delta_report")

ITER0_DIR = "iteration_0_before_learning"
ITER1_DIR = "iteration_1_after_learning"

DEFAULTS = {
    "iter0_templates": os.path.join(ITER0_DIR, "message_templates.csv"),
    "iter1_templates": os.path.join(ITER1_DIR, "message_templates.csv"),
    "iter0_schedule": os.path.join(ITER0_DIR, "user_notification_schedule.csv"),
    "iter1_schedule": os.path.join(ITER1_DIR, "user_notification_schedule.csv"),
    "iter0_timing": os.path.join(ITER0_DIR, "timing_recommendations.csv"),
    "iter1_timing": os.path.join(ITER1_DIR, "timing_recommendations.csv"),
    "user_segments": os.path.join(ITER0_DIR, "user_segments.csv"),
    "experiment": "experiment_results.csv",
    "output": "learning_delta_report.csv",
}

FIELDNAMES = [
    "entity_type",
    "entity_id",
    "change_type",
    "metric_trigger",
    "before_value",
    "after_value",
    "explanation",
]


def _user_to_segment_map(user_segments: list[dict[str, str]] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in user_segments or []:
        uid = str(row.get("user_id", "")).strip()
        seg = str(row.get("segment_id", "")).strip()
        if uid and seg:
            mapping[uid] = seg
    return mapping


def _timing_by_segment(
    timing_rows: list[dict[str, str]],
    user_seg_map: dict[str, str],
) -> dict[str, str]:
    """Return ``{segment_id: primary_window}`` for either segment- or user-level CSVs."""
    if not timing_rows:
        return {}

    sample = timing_rows[0]
    if "segment_id" in sample and ("primary_window" in sample or "optimal_window" in sample):
        out: dict[str, str] = {}
        for r in timing_rows:
            seg = str(r.get("segment_id", "")).strip()
            win = str(r.get("optimal_window", r.get("primary_window", ""))).strip()
            if seg and win:
                out[seg] = win
        return out

    # User-level fallback: aggregate mode of top_zone_1 per segment
    per_seg: dict[str, Counter[str]] = {}
    for r in timing_rows:
        uid = str(r.get("user_id", "")).strip()
        seg = str(r.get("segment_id", "")).strip() or user_seg_map.get(uid, "")
        zone = safe_int(r.get("top_zone_1", r.get("top1_zone", 0)))
        win = ZONE_TO_WINDOW.get(zone, "")
        if seg and win:
            per_seg.setdefault(seg, Counter())[win] += 1
    return {seg: counter.most_common(1)[0][0] for seg, counter in per_seg.items() if counter}


def detect_template_changes(iter0, iter1, experiment):
    deltas = []
    exp_by_tid = {r.get("template_id", ""): r for r in experiment if r.get("template_id")}
    iter0_by_tid = {r.get("template_id", ""): r for r in iter0 if r.get("template_id")}
    iter1_by_tid = {r.get("template_id", ""): r for r in iter1 if r.get("template_id")}

    for tid in sorted(set(iter0_by_tid) | set(iter1_by_tid)):
        t0 = iter0_by_tid.get(tid)
        t1 = iter1_by_tid.get(tid)
        exp = exp_by_tid.get(tid, {})

        perf = exp.get("performance_status", "").upper()
        ctr = safe_float(exp.get("ctr", 0))
        eng = safe_float(exp.get("engagement_rate", 0))
        metric = f"CTR={ctr:.1%}, engagement_rate={eng:.1%}" if exp else "no experiment data"

        if t0 and not t1:
            change = "suppressed" if perf == "BAD" else "removed"
            deltas.append({
                "entity_type": "template",
                "entity_id": tid,
                "change_type": change,
                "metric_trigger": metric,
                "before_value": f"active | {t0.get('theme_used', '?')} | seg={t0.get('segment_id', '?')}",
                "after_value": f"{change} — removed from rotation",
                "explanation": (
                    f"Template {tid} ({t0.get('theme_used', '?')}) for segment "
                    f"{t0.get('segment_id', '?')} {change} after experiment results showed {metric}"
                    + (", falling below BAD thresholds (CTR<5% or engagement<20%)." if perf == "BAD" else ".")
                ),
            })
        elif t1 and not t0:
            deltas.append({
                "entity_type": "template",
                "entity_id": tid,
                "change_type": "template_added",
                "metric_trigger": f"promoted as reference — {metric}" if perf == "GOOD" else "new template added post-learning",
                "before_value": "did not exist",
                "after_value": f"active | {t1.get('theme_used', '?')} | seg={t1.get('segment_id', '?')}",
                "explanation": (
                    f"Template {tid} ({t1.get('theme_used', '?')}) introduced in Iteration 1 "
                    f"for segment {t1.get('segment_id', '?')} to replace suppressed templates, "
                    f"modelled on patterns from GOOD-performing templates in the same segment."
                ),
            })
        elif t0 and t1:
            changed_fields = [
                f
                for f in (
                    "message_title_en",
                    "message_title_hi",
                    "message_body_en",
                    "message_body_hi",
                    "cta_text_en",
                    "cta_text_hi",
                    "theme_used",
                )
                if t0.get(f, "") != t1.get(f, "")
            ]
            if changed_fields and perf in ("BAD", "NEUTRAL"):
                deltas.append({
                    "entity_type": "template",
                    "entity_id": tid,
                    "change_type": "template_replaced",
                    "metric_trigger": metric,
                    "before_value": f"body_en='{t0.get('message_body_en', '')[:60]}...'",
                    "after_value": f"body_en='{t1.get('message_body_en', '')[:60]}...'",
                    "explanation": (
                        f"Template {tid} updated across {len(changed_fields)} field(s) "
                        f"({', '.join(changed_fields)}) after {perf} classification ({metric}). "
                        f"Rewritten using tone and hook patterns from GOOD templates in the same segment x lifecycle."
                    ),
                })
            elif perf == "GOOD" and not changed_fields:
                deltas.append({
                    "entity_type": "template",
                    "entity_id": tid,
                    "change_type": "promoted",
                    "metric_trigger": metric,
                    "before_value": "active (unverified)",
                    "after_value": "promoted as reference template",
                    "explanation": (
                        f"Template {tid} ({t0.get('theme_used', '?')}) confirmed GOOD ({metric}). "
                        f"Retained unchanged in Iteration 1 and flagged as a reference pattern "
                        f"for generating new templates in the same segment x lifecycle."
                    ),
                })

    return deltas


def detect_timing_changes(iter0_timing, iter1_timing, experiment, user_segments=None):
    deltas = []
    user_seg_map = _user_to_segment_map(user_segments)

    window_ctr: dict[tuple[str, str], list[float]] = {}
    for r in experiment:
        seg = str(r.get("segment_id", "")).strip()
        win = str(r.get("notification_window", "")).strip()
        ctr = safe_float(r.get("ctr", 0))
        if seg and win:
            window_ctr.setdefault((seg, win), []).append(ctr)
    avg_window_ctr = {k: sum(v) / len(v) for k, v in window_ctr.items()}

    win0_by_seg = _timing_by_segment(iter0_timing, user_seg_map)
    win1_by_seg = _timing_by_segment(iter1_timing, user_seg_map)

    for seg in sorted(set(win0_by_seg) | set(win1_by_seg)):
        win0 = win0_by_seg.get(seg, "")
        win1 = win1_by_seg.get(seg, "")
        if win0 and win1 and win0 != win1:
            old_ctr = avg_window_ctr.get((seg, win0))
            new_ctr = avg_window_ctr.get((seg, win1))
            metric = (
                f"window '{win0}' avg_CTR={old_ctr:.1%}"
                if old_ctr is not None
                else f"window '{win0}' — no CTR data"
            )
            deltas.append({
                "entity_type": "timing",
                "entity_id": f"seg={seg}",
                "change_type": "timing_shift",
                "metric_trigger": metric,
                "before_value": win0,
                "after_value": win1,
                "explanation": (
                    f"Segment {seg} optimal delivery window shifted from '{win0}' to '{win1}'. "
                    + (
                        f"Experiment showed '{win0}' yielding avg CTR={old_ctr:.1%}"
                        + (f" vs '{win1}' at {new_ctr:.1%}." if new_ctr is not None else ".")
                        if old_ctr is not None
                        else "Timing updated based on learned engagement patterns for this segment."
                    )
                ),
            })

    return deltas


def _avg_notifs_per_segment(schedule: list[dict[str, str]], user_seg_map: dict[str, str]) -> dict[str, float]:
    """
    Compute average daily notifications per user for each segment.

    Handles both:
      - Wide-form schedules (``notif_*`` columns or ``notif_count``/``daily_notifs``)
      - Long-form schedules (one row per scheduled notification)
    """
    if not schedule:
        return {}

    sample_keys = set(schedule[0].keys())
    is_wide = any(k.startswith("notif_") and k != "notif_count" for k in sample_keys) or (
        "notif_count" in sample_keys or "daily_notifs" in sample_keys
    )

    per_seg: dict[str, dict[str, int]] = {}
    if is_wide:
        for row in schedule:
            uid = str(row.get("user_id", "")).strip()
            seg = str(row.get("segment_id", row.get("segment", ""))).strip() or user_seg_map.get(uid, "")
            if not seg or not uid:
                continue
            count = sum(1 for k in row if k.startswith("notif_") and k != "notif_count" and row[k] and row[k].strip())
            if not count:
                count = int(safe_float(row.get("notif_count", row.get("daily_notifs", 0))))
            per_seg.setdefault(seg, {})[uid] = count
    else:
        for row in schedule:
            uid = str(row.get("user_id", "")).strip()
            seg = str(row.get("segment_id", row.get("segment", ""))).strip() or user_seg_map.get(uid, "")
            if not seg or not uid:
                continue
            seg_users = per_seg.setdefault(seg, {})
            seg_users[uid] = seg_users.get(uid, 0) + 1

    return {s: sum(u.values()) / len(u) for s, u in per_seg.items() if u}


def detect_frequency_changes(iter0_schedule, iter1_schedule, experiment, user_segments=None):
    deltas = []
    user_seg_map = _user_to_segment_map(user_segments)

    uninstall_by_seg: dict[str, list[float]] = {}
    for r in experiment:
        seg = str(r.get("segment_id", "")).strip()
        ur = safe_float(r.get("uninstall_rate", 0))
        if seg:
            uninstall_by_seg.setdefault(seg, []).append(ur)
    avg_uninstall = {s: sum(v) / len(v) for s, v in uninstall_by_seg.items()}

    avg0 = _avg_notifs_per_segment(iter0_schedule, user_seg_map)
    avg1 = _avg_notifs_per_segment(iter1_schedule, user_seg_map)

    for seg in sorted(set(avg0) | set(avg1)):
        a0 = avg0.get(seg, 0.0)
        a1 = avg1.get(seg, 0.0)
        unin = avg_uninstall.get(seg)
        if abs(a0 - a1) >= 0.5:
            guardrail = unin is not None and unin > 0.02
            deltas.append({
                "entity_type": "frequency",
                "entity_id": f"seg={seg}",
                "change_type": "frequency_change",
                "metric_trigger": (
                    f"uninstall_rate={unin:.1%} > 2% guardrail triggered"
                    if guardrail
                    else "activeness-based frequency rebalancing"
                ),
                "before_value": f"{a0:.1f} notifs/day",
                "after_value": f"{a1:.1f} notifs/day",
                "explanation": (
                    f"Segment {seg} daily notification frequency changed from {a0:.1f} to {a1:.1f} notifs/day. "
                    + (
                        f"Uninstall rate of {unin:.1%} exceeded the 2% guardrail, "
                        f"triggering a mandatory -2/day reduction regardless of activeness score."
                        if guardrail
                        else "Frequency rebalanced based on revised activeness score from experiment engagement patterns."
                    )
                ),
            })

    return deltas


def detect_segment_changes(iter0, iter1, experiment):
    deltas = []
    good_themes: dict[str, list[str]] = {}
    bad_themes: dict[str, list[str]] = {}
    for r in experiment:
        seg = str(r.get("segment_id", "")).strip()
        theme = str(r.get("theme", "")).strip()
        status = r.get("performance_status", "").upper()
        if seg and theme:
            if status == "GOOD":
                good_themes.setdefault(seg, []).append(theme)
            elif status == "BAD":
                bad_themes.setdefault(seg, []).append(theme)

    def _dominant_theme(templates, seg):
        counts: Counter[str] = Counter()
        for t in templates:
            if str(t.get("segment_id", "")).strip() == seg:
                theme = t.get("theme_used", "")
                if theme:
                    counts[theme] += 1
        return counts.most_common(1)[0][0] if counts else "unknown"

    all_segs = {str(t.get("segment_id", "")).strip() for t in iter0 + iter1 if t.get("segment_id")}
    for seg in sorted(all_segs):
        dom0 = _dominant_theme(iter0, seg)
        dom1 = _dominant_theme(iter1, seg)
        good = list(dict.fromkeys(good_themes.get(seg, [])))
        bad = list(dict.fromkeys(bad_themes.get(seg, [])))

        if dom0 != dom1:
            deltas.append({
                "entity_type": "segment",
                "entity_id": f"seg={seg}",
                "change_type": "theme_preference_updated",
                "metric_trigger": (
                    f"GOOD themes: {good} | BAD themes: {bad}" if (good or bad) else "theme distribution shift"
                ),
                "before_value": f"dominant_theme={dom0}",
                "after_value": f"dominant_theme={dom1}",
                "explanation": (
                    f"Segment {seg} dominant theme shifted from '{dom0}' to '{dom1}' in Iteration 1. "
                    + (
                        f"Experiment confirmed '{', '.join(good)}' as high-performing and "
                        f"'{', '.join(bad)}' as underperforming. "
                        if good or bad
                        else ""
                    )
                    + "Template mix updated to weight proven themes more heavily."
                ),
            })

    return deltas


def _summary_row(all_deltas, experiment):
    good = sum(1 for r in experiment if r.get("performance_status", "").upper() == "GOOD")
    bad = sum(1 for r in experiment if r.get("performance_status", "").upper() == "BAD")
    neut = sum(1 for r in experiment if r.get("performance_status", "").upper() == "NEUTRAL")
    total = len(experiment)

    suppressed = sum(1 for d in all_deltas if d["change_type"] == "suppressed")
    added = sum(1 for d in all_deltas if d["change_type"] == "template_added")
    replaced = sum(1 for d in all_deltas if d["change_type"] == "template_replaced")
    promoted = sum(1 for d in all_deltas if d["change_type"] == "promoted")

    return [{
        "entity_type": "system",
        "entity_id": "iteration_summary",
        "change_type": "learning_cycle_complete",
        "metric_trigger": f"experiment_results: {total} templates evaluated — GOOD={good}, NEUTRAL={neut}, BAD={bad}",
        "before_value": "Iteration 0 (pre-learning)",
        "after_value": "Iteration 1 (post-learning)",
        "explanation": (
            f"Learning cycle completed. Of {total} evaluated templates: "
            f"{good} GOOD (CTR>15%, engagement>40%), {neut} NEUTRAL, {bad} BAD (CTR<5%, engagement<20%). "
            f"Actions: {suppressed} suppressed, {promoted} promoted as references, "
            f"{added} new templates generated, {replaced} rewritten. "
            f"Iteration 1 removes underperforming content and amplifies proven patterns."
        ),
    }]


def generate_delta_report(
    iter0_templates_path,
    iter1_templates_path,
    iter0_schedule_path,
    iter1_schedule_path,
    iter0_timing_path,
    iter1_timing_path,
    experiment_path,
    output_path,
    user_segments_path=None,
):
    iter0_templates = read_csv_dicts(iter0_templates_path)
    iter1_templates = read_csv_dicts(iter1_templates_path)
    iter0_schedule = read_csv_dicts(iter0_schedule_path)
    iter1_schedule = read_csv_dicts(iter1_schedule_path)
    iter0_timing = read_csv_dicts(iter0_timing_path)
    iter1_timing = read_csv_dicts(iter1_timing_path)
    experiment = read_csv_dicts(experiment_path)

    seg_path = user_segments_path or DEFAULTS["user_segments"]
    user_segments = read_csv_dicts(seg_path)

    template_deltas = detect_template_changes(iter0_templates, iter1_templates, experiment)
    timing_deltas = detect_timing_changes(iter0_timing, iter1_timing, experiment, user_segments=user_segments)
    frequency_deltas = detect_frequency_changes(iter0_schedule, iter1_schedule, experiment, user_segments=user_segments)
    segment_deltas = detect_segment_changes(iter0_templates, iter1_templates, experiment)

    all_deltas = template_deltas + timing_deltas + frequency_deltas + segment_deltas
    final_rows = _summary_row(all_deltas, experiment) + sorted(
        all_deltas, key=lambda x: (x["entity_type"], x["entity_id"])
    )

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(final_rows)

    logger.info(
        "Delta report saved -> %s (%d changes: %d template, %d timing, %d frequency, %d segment)",
        output_path,
        len(all_deltas),
        len(template_deltas),
        len(timing_deltas),
        len(frequency_deltas),
        len(segment_deltas),
    )
    return final_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Aurora — Learning Delta Report")
    parser.add_argument("--iter0-templates", default=DEFAULTS["iter0_templates"])
    parser.add_argument("--iter1-templates", default=DEFAULTS["iter1_templates"])
    parser.add_argument("--iter0-schedule", default=DEFAULTS["iter0_schedule"])
    parser.add_argument("--iter1-schedule", default=DEFAULTS["iter1_schedule"])
    parser.add_argument("--iter0-timing", default=DEFAULTS["iter0_timing"])
    parser.add_argument("--iter1-timing", default=DEFAULTS["iter1_timing"])
    parser.add_argument("--user-segments", default=DEFAULTS["user_segments"])
    parser.add_argument("--experiment", default=DEFAULTS["experiment"])
    parser.add_argument("--output", default=DEFAULTS["output"])
    args = parser.parse_args()

    generate_delta_report(
        iter0_templates_path=args.iter0_templates,
        iter1_templates_path=args.iter1_templates,
        iter0_schedule_path=args.iter0_schedule,
        iter1_schedule_path=args.iter1_schedule,
        iter0_timing_path=args.iter0_timing,
        iter1_timing_path=args.iter1_timing,
        experiment_path=args.experiment,
        output_path=args.output,
        user_segments_path=args.user_segments,
    )

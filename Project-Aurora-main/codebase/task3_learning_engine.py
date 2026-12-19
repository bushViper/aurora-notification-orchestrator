"""
Task 3 — RL Learning Engine & Iteration 1 Generator (Project Aurora)
====================================================================
Evaluates experiment_results.csv with a reward-based RL classifier,
updates segment goals, regenerates bilingual templates, generates
Iteration 1 timing recommendations & schedule, and produces the
learning_delta_report.csv via ``generate_delta_report.py``.

Usage:
    python codebase/task3_learning_engine.py --experiment experiment_results.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aurora_utils import (
    read_csv_dicts,
    require_env_key,
    setup_logger,
    validate_required_columns,
    validate_template_row,
)
from generate_delta_report import generate_delta_report
from schedule_generator import schedule_generator_iteration_1
from timing_optimizer import generate_segment_timing_top3

logger = setup_logger("aurora.task3")

ITER0_DIR = "iteration_0_before_learning"
ITER1_DIR = "iteration_1_after_learning"

MODEL_GEMINI = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_REST_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_GEMINI}:generateContent"

LIFECYCLE_ORDER = ["trial", "paid", "churned", "inactive"]

ITER0_SEGMENT_GOALS = os.path.join(ITER0_DIR, "segment_goals.csv")
ITER0_USER_SEGMENTS = os.path.join(ITER0_DIR, "user_segments.csv")
ITER0_COMM_THEMES = os.path.join(ITER0_DIR, "communication_themes.csv")
ITER0_TONE_HOOK_MATRIX = os.path.join(ITER0_DIR, "allowed_tone_hook_matrix.json")

EXPERIMENT_RESULTS = "experiment_results.csv"
ITER1_SEGMENT_GOALS = os.path.join(ITER1_DIR, "segment_goals.csv")
ITER0_MESSAGE_TEMPLATES = os.path.join(ITER0_DIR, "message_templates.csv")
ITER1_MESSAGE_TEMPLATES = os.path.join(ITER1_DIR, "message_templates.csv")
ITER0_TIMING_RECS = os.path.join(ITER0_DIR, "timing_recommendations.csv")
ITER1_TIMING_RECS = os.path.join(ITER1_DIR, "timing_recommendations.csv")
ITER0_NOTIF_SCHEDULE = os.path.join(ITER0_DIR, "user_notification_schedule.csv")
ITER1_NOTIF_SCHEDULE = os.path.join(ITER1_DIR, "user_notification_schedule.csv")
LEARNING_DELTA_REPORT = "learning_delta_report.csv"

REQUIRED_EXP_COLS = (
    "template_id",
    "notification_window",
    "segment_id",
    "lifecycle_stage",
    "ctr",
    "engagement_rate",
    "uninstall_rate",
    "total_opens",
    "total_engagements",
)

BATCH_SIZE = 1
MAX_WORKERS = 12


def _mode(values):
    counts: dict[str, int] = {}
    for v in values:
        if v:
            counts[v] = counts.get(v, 0) + 1
    return max(counts, key=counts.get) if counts else ""


# ── 1. RL LEARNING AGENT ──────────────────────────────────────────────────────

def _evaluate_weights(data: pd.DataFrame, w_ctr: float, w_eng: float, w_uni: float) -> float:
    reward = data["ctr"] * w_ctr + data["engagement_rate"] * w_eng - data["uninstall_rate"] * w_uni
    temp = data.assign(reward=reward)
    n = max(1, int(len(temp) * 0.3))
    top = temp.nlargest(n, "reward")
    bottom = temp.nsmallest(n, "reward")

    def _score(s: pd.DataFrame) -> float:
        return float(s["ctr"].mean() + s["engagement_rate"].mean() - s["uninstall_rate"].mean())

    return _score(top) - _score(bottom)


def _learn_optimal_weights(data: pd.DataFrame) -> tuple[float, float, float]:
    best_score, best_weights = -np.inf, (0.4, 0.6, 2.0)
    for w_ctr in (0.1, 0.2, 0.3, 0.4, 0.5):
        w_eng = 1.0 - w_ctr
        for w_uni in np.arange(1.0, 3.5, 0.5):
            score = _evaluate_weights(data, w_ctr, w_eng, float(w_uni))
            if score > best_score:
                best_score, best_weights = score, (w_ctr, w_eng, float(w_uni))
    return best_weights


def run_rl_scoring(exp_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score experiment arms, assign traffic budgets, and compute safety/timing strategies."""
    validate_required_columns(exp_df.columns, REQUIRED_EXP_COLS, context="experiment_results.csv")
    if exp_df.empty:
        raise ValueError("experiment_results.csv is empty — cannot run RL learning.")

    exp_df = exp_df.copy()
    exp_df["arm_id"] = exp_df["template_id"].astype(str) + "_" + exp_df["notification_window"].astype(str)

    w_ctr, w_eng, w_uni = _learn_optimal_weights(exp_df)
    logger.info("Learned reward weights: w_ctr=%.2f, w_eng=%.2f, w_uni=%.2f", w_ctr, w_eng, w_uni)
    exp_df["rl_reward"] = (
        exp_df["ctr"] * w_ctr
        + exp_df["engagement_rate"] * w_eng
        - exp_df["uninstall_rate"] * w_uni
    )

    reward_q70 = exp_df["rl_reward"].quantile(0.70)
    reward_q30 = exp_df["rl_reward"].quantile(0.30)
    min_confidence = 10

    classifications = []
    for _, row in exp_df.iterrows():
        opens = float(row["total_opens"])
        successes = float(row["total_engagements"])
        failures = max(opens - successes, 0.0)
        rl_reward = float(row["rl_reward"])
        expected_engagement = (1.0 + successes) / (2.0 + successes + failures)

        if opens < min_confidence:
            label, reason = "NEUTRAL", "Insufficient data"
        elif rl_reward >= reward_q70:
            label, reason = (
                ("GOOD", "High reward + good engagement")
                if expected_engagement > 0.15
                else ("NEUTRAL", "High reward but low engagement")
            )
        elif rl_reward <= reward_q30:
            label, reason = "BAD", "Low reward"
        else:
            label, reason = "NEUTRAL", "Mid-range reward"

        classifications.append({
            "arm_id": row["arm_id"],
            "template_id": row["template_id"],
            "notification_window": row["notification_window"],
            "segment_id": row["segment_id"],
            "lifecycle_stage": row["lifecycle_stage"],
            "ctr": row["ctr"],
            "engagement_rate": row["engagement_rate"],
            "uninstall_rate": row["uninstall_rate"],
            "rl_reward": round(rl_reward, 4),
            "expected_engagement": round(expected_engagement, 4),
            "confidence": int(opens),
            "rl_classification": label,
            "classification_reason": reason,
            "existing_classification": row.get("performance_status", "UNKNOWN"),
        })

    rl_df = pd.DataFrame(classifications)
    budget = {"GOOD": 0.70, "NEUTRAL": 0.25, "BAD": 0.05}
    counts = rl_df["rl_classification"].value_counts()
    rl_df["allocation_weight"] = rl_df["rl_classification"].map(
        lambda c: round(budget[c] / counts[c], 6)
    )
    rl_df["allocation_percentage"] = (rl_df["allocation_weight"] * 100).round(3)
    rl_df["action"] = rl_df["rl_classification"].map(
        {"GOOD": "PROMOTE", "NEUTRAL": "MAINTAIN", "BAD": "SUPPRESS"}
    )

    # Safety strategy
    safety_rows = []
    for seg_id in sorted(rl_df["segment_id"].unique()):
        seg = rl_df[rl_df["segment_id"] == seg_id]
        avg_uninst = float(seg["uninstall_rate"].mean())
        if avg_uninst > 0.02:
            freq_adj, freq_action, risk = -2, "REDUCE_BY_2", "HIGH_UNINSTALL_RISK"
        elif avg_uninst > 0.015:
            freq_adj, freq_action, risk = -1, "REDUCE_BY_1", "MODERATE_UNINSTALL_RISK"
        else:
            freq_adj, freq_action, risk = 0, "MAINTAIN", "SAFE_ZONE"
        safety_rows.append({
            "segment_id": seg_id,
            "avg_uninstall_rate": round(avg_uninst, 4),
            "frequency_adjustment": freq_adj,
            "frequency_action": freq_action,
            "risk_level": risk,
        })
    safety_df = pd.DataFrame(safety_rows)

    # Timing strategy
    timing_rows = []
    for seg_id in sorted(rl_df["segment_id"].unique()):
        seg_good = rl_df[(rl_df["segment_id"] == seg_id) & (rl_df["rl_classification"] == "GOOD")]
        seg_data = seg_good if not seg_good.empty else rl_df[rl_df["segment_id"] == seg_id]
        confidence_note = "GOOD arms" if not seg_good.empty else "all arms (no GOOD found)"
        window_perf = (
            seg_data.groupby("notification_window")
            .agg(
                rl_reward=("rl_reward", "mean"),
                ctr=("ctr", "mean"),
                expected_engagement=("expected_engagement", "mean"),
                arm_count=("template_id", "count"),
            )
            .sort_values("rl_reward", ascending=False)
        )
        primary = window_perf.index[0]
        secondary = window_perf.index[1] if len(window_perf) > 1 else primary
        timing_rows.append({
            "segment_id": seg_id,
            "primary_window": primary,
            "primary_reward": round(float(window_perf.loc[primary, "rl_reward"]), 4),
            "primary_ctr": round(float(window_perf.loc[primary, "ctr"]), 4),
            "secondary_window": secondary,
            "secondary_reward": round(float(window_perf.loc[secondary, "rl_reward"]), 4),
            "timing_confidence": confidence_note,
        })
    times_df = pd.DataFrame(timing_rows)

    merged = rl_df.merge(
        safety_df[["segment_id", "frequency_adjustment", "frequency_action", "risk_level", "avg_uninstall_rate"]],
        on="segment_id",
        how="left",
    ).merge(
        times_df[["segment_id", "primary_window", "secondary_window", "primary_reward", "primary_ctr", "timing_confidence"]],
        on="segment_id",
        how="left",
    )

    def _make_reasoning(row):
        cls = row["rl_classification"]
        if cls == "GOOD":
            return (
                f"GOOD: reward={row['rl_reward']:.4f}, CTR={row['ctr']:.2%}, "
                f"engagement={row['expected_engagement']:.2%} -> allocated {row['allocation_percentage']:.3f}% traffic (PROMOTE)"
            )
        if cls == "NEUTRAL":
            return (
                f"NEUTRAL: reward={row['rl_reward']:.4f} (mid-range), confidence={row['confidence']} obs "
                f"-> allocated {row['allocation_percentage']:.3f}% traffic (MAINTAIN/EXPLORE)"
            )
        return (
            f"BAD: reward={row['rl_reward']:.4f}, CTR={row['ctr']:.2%}, "
            f"uninstall={row['uninstall_rate']:.2%} -> minimised to {row['allocation_percentage']:.3f}% traffic (SUPPRESS)"
        )

    merged["classification_reasoning"] = merged.apply(_make_reasoning, axis=1)
    merged = merged.rename(columns={"primary_window": "recommended_window", "secondary_window": "backup_window"})

    rl_comprehensive = merged[[
        "template_id", "segment_id", "notification_window", "arm_id", "lifecycle_stage",
        "rl_classification", "action", "allocation_weight", "allocation_percentage",
        "rl_reward", "ctr", "engagement_rate", "expected_engagement", "uninstall_rate", "confidence",
        "recommended_window", "backup_window", "timing_confidence",
        "frequency_action", "frequency_adjustment", "risk_level", "avg_uninstall_rate",
        "classification_reasoning",
    ]]
    return rl_comprehensive, safety_df, times_df


# ── 2. SEGMENT GOALS UPDATE ───────────────────────────────────────────────────

_SEGMENT_GOALS_PROMPT = """You are a segment goal optimization engine for Project Aurora (SpeakX).

## FILE 1: segment_goals.csv (current goals — one row per segment x lifecycle)
{segment_goals_csv}

## FILE 2: DECISION TABLE (pre-computed from RL data)
Columns: segment_id, lifecycle_stage, dominant_class, avg_reward, avg_engagement, top_arm_ctr

{decision_table_csv}

dominant_class meanings:
- GOOD    = performing well — copy goals verbatim, no changes
- NEUTRAL = mid-range — create two A/B variant rows with different messaging strategies
- BAD     = underperforming — rewrite goals to reduce friction and improve engagement

## INSTRUCTIONS

For every row in FILE 1, look up its (segment_id, lifecycle_stage) in the DECISION TABLE:

### If dominant_class = GOOD
Output 1 row. Copy ALL fields exactly from FILE 1. Set ab_variant = "control"

### If dominant_class = BAD
Output 1 row. Rewrite fields below. Set ab_variant = "updated"
Focus on lower friction, re-establishing habit, gentle re-engagement.

### If dominant_class = NEUTRAL
Output 2 rows. Set ab_variant = "A" (conservative) and "B" (aggressive).
Variant A: gentle habit-building, low-pressure nudges, streak continuity, small wins.
Variant B: urgency and loss-framing, strong CTAs, reward/challenge framing.

FIELDS TO REWRITE for BAD and NEUTRAL:
- primary_goal, sub_goal, messaging_focus, D1_focus, D8_focus, D30_focus, D30_focus_churned, D30_focus_inactive

FIELDS TO PRESERVE for all:
- segment_id, segment_name, lifecycle_stage, dominant_propensity, D0_focus
- D2_focus through D7_focus, D10_focus, D15_focus, D20_focus, D25_focus, D45_focus, D60_focus, D90_focus

## OUTPUT FORMAT
Return ONLY raw CSV. No explanation, no markdown, no code fences.
- First column: ab_variant, then all original columns from FILE 1 in the same order.
- Row order: segment_id ascending, then lifecycle (trial, paid, churned, inactive), then A before B.
- Quote any field containing a comma with double quotes.
- Output exactly {expected_rows} rows excluding the header.
"""


def _call_gemini_sdk(prompt: str) -> str:
    from google import genai
    from google.genai import types as genai_types

    api_key = require_env_key("GEMINI_API_KEY", "Required by Task 3 Learning Engine.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_GEMINI,
        contents=prompt,
        config=genai_types.GenerateContentConfig(temperature=0.2),
    )
    return response.text


def _clean_sg_response(raw: str, output_columns: list[str]) -> str:
    clean = re.sub(r"```[^\n]*\n?", "", raw).strip()
    expected_cols = len(output_columns)
    repaired = []
    for i, line in enumerate(clean.splitlines()):
        if i == 0:
            repaired.append(line)
            continue
        try:
            parts = next(csv.reader([line]))
        except Exception:
            repaired.append(line)
            continue
        if len(parts) <= expected_cols:
            repaired.append(line)
        else:
            overflow = expected_cols - 1
            fixed_parts = parts[:overflow] + [",".join(parts[overflow:])]
            repaired.append(",".join(f'"{p}"' if "," in p else p for p in fixed_parts))
    return "\n".join(repaired)


def run_segment_goals_update(rl_comprehensive: pd.DataFrame) -> pd.DataFrame:
    sg_df = pd.read_csv(ITER0_SEGMENT_GOALS)
    sg_output_columns = ["ab_variant"] + list(sg_df.columns)

    decision_table = (
        rl_comprehensive.groupby(["segment_id", "lifecycle_stage"])
        .agg(
            dominant_class=("rl_classification", lambda x: x.value_counts().index[0]),
            best_window=("recommended_window", lambda x: x.value_counts().index[0]),
            avg_reward=("rl_reward", "mean"),
            avg_engagement=("engagement_rate", "mean"),
            top_arm_ctr=("ctr", "max"),
        )
        .reset_index()
        .round(3)
    )

    missing = set(sg_df["segment_id"].astype(str).unique()) - set(rl_comprehensive["segment_id"].astype(str).unique())
    if missing:
        missing_rows = (
            sg_df[sg_df["segment_id"].astype(str).isin(missing)][["segment_id", "lifecycle_stage"]]
            .drop_duplicates()
            .copy()
        )
        missing_rows["dominant_class"] = "GOOD"
        missing_rows["best_window"] = "evening"
        missing_rows["avg_reward"] = 0.0
        missing_rows["avg_engagement"] = 0.0
        missing_rows["top_arm_ctr"] = 0.0
        decision_table = pd.concat([decision_table, missing_rows], ignore_index=True)

    n_good = int((decision_table["dominant_class"] == "GOOD").sum())
    n_neutral = int((decision_table["dominant_class"] == "NEUTRAL").sum())
    n_bad = int((decision_table["dominant_class"] == "BAD").sum())
    expected_rows = n_good + (n_neutral * 2) + n_bad

    with open(ITER0_SEGMENT_GOALS, "r", encoding="utf-8") as f:
        sg_csv = f.read()

    prompt = _SEGMENT_GOALS_PROMPT.format(
        segment_goals_csv=sg_csv,
        decision_table_csv=decision_table.to_csv(index=False),
        expected_rows=expected_rows,
    )
    raw = _call_gemini_sdk(prompt)
    csv_text = _clean_sg_response(raw, sg_output_columns)

    df = pd.read_csv(io.StringIO(csv_text), engine="python", on_bad_lines="warn")
    validate_required_columns(df.columns, sg_output_columns, context="updated segment_goals.csv")
    df = df[sg_output_columns]

    lc_order = {lc: i for i, lc in enumerate(LIFECYCLE_ORDER)}
    var_order = {"control": 0, "updated": 0, "A": 0, "B": 1}
    df["_lc"] = df["lifecycle_stage"].astype(str).str.lower().map(lc_order).fillna(99)
    df["_var"] = df["ab_variant"].map(var_order).fillna(0)
    df = df.sort_values(["segment_id", "_lc", "_var"]).drop(columns=["_lc", "_var"]).reset_index(drop=True)
    df.to_csv(ITER1_SEGMENT_GOALS, index=False)
    logger.info("Saved updated segment_goals -> %s (%d rows)", ITER1_SEGMENT_GOALS, len(df))
    return df


# ── 3. TEMPLATE GENERATION FOR ITERATION 1 ────────────────────────────────────

_TEMPLATE_PROMPT_BODY = """
## ROLE
You are an expert mobile notification copywriter specializing in behavioral psychology and user engagement for language-learning apps. You write push notifications in English and natural Hinglish (Roman script).

## TASK
For each input row below, generate **15 notification templates** across 3 assigned themes (5 bilingual templates per theme).

## RULES
- Title <= 40 characters | Body <= 90 characters
- Allowed dynamic variables: `{coins_balance}`, `{streak_current}`, `{exercises_completed_7d}`, `{sessions_last_7d}`
- One goal per message. No compound CTAs.
- Bookend emoji method: 1-3 emojis, lead emoji in first 10 chars.
- Tone ALLOWED: <<ALLOWED_TONES>> | NEVER USE: <<DISALLOWED_TONES>>
- Hinglish: Roman script only, warm aap/aapki/aapka tone, written fresh (not translated).
- CTA: 3-10 words, action verb, creates urgency.

## OCTALYSIS THEMES
<<OCTALYSIS_TABLE>>

## OUTPUT FORMAT (STRICT)
Return ONLY a valid JSON array. No markdown, no code fences.
[
  {
    "segment_id": "<seg>",
    "lifecycle_stage": "<lc>",
    "themes": [
      {
        "theme": "<Theme1>",
        "templates": [
          {"title_en": "...", "title_hi": "...", "body_en": "...", "body_hi": "...", "cta_en": "...", "cta_hi": "..."}
        ]
      }
    ]
  }
]
"""


def _build_template_system_prompt() -> str:
    with open(ITER0_TONE_HOOK_MATRIX, "r", encoding="utf-8") as f:
        data = json.load(f)
    oct_rows = ["| # | Theme | Example Hook |", "|---|---|---|"]
    for i, (theme, hook) in enumerate(data["octalysis_hooks"].items(), 1):
        oct_rows.append(f'| {i} | {theme} | "{hook}" |')
    return (
        _TEMPLATE_PROMPT_BODY
        .replace("<<ALLOWED_TONES>>", ", ".join(data["allowed_tones"]))
        .replace("<<DISALLOWED_TONES>>", ", ".join(data["disallowed_tones"]))
        .replace("<<OCTALYSIS_TABLE>>", "\n".join(oct_rows))
    )


def _load_template_data(segment_goals_path: str, user_segments_path: str, communication_themes_path: str) -> list[dict]:
    sg_rows = read_csv_dicts(segment_goals_path)
    us_rows = read_csv_dicts(user_segments_path)
    th_rows = read_csv_dicts(communication_themes_path)

    us_by_seg: dict[str, dict] = {}
    for r in us_rows:
        sid = str(r.get("segment_id", ""))
        us_by_seg.setdefault(sid, {"segment_description": r.get("segment_description", ""), "age_bands": [], "regions": []})
        us_by_seg[sid]["age_bands"].append(r.get("age_band", ""))
        us_by_seg[sid]["regions"].append(r.get("region", ""))

    th_by_seg = {
        str(r.get("segment_id", "")): {
            "theme_1": r.get("drive_1", "Accomplishment"),
            "theme_2": r.get("drive_2", "Ownership"),
            "theme_3": r.get("drive_3", "Loss Avoidance"),
            "theme_reasoning": r.get("reasoning", ""),
        }
        for r in th_rows
    }

    rows = []
    for r in sg_rows:
        sid = str(r.get("segment_id", ""))
        us = us_by_seg.get(sid, {})
        th = th_by_seg.get(sid, {})
        rows.append({
            "segment_id": sid,
            "ab_variant": r.get("ab_variant", ""),
            "segment_name": r.get("segment_name", ""),
            "segment_description": us.get("segment_description", ""),
            "lifecycle_stage": r.get("lifecycle_stage", ""),
            "kb_feature_outcome": r.get("kb_feature_outcome", "") or "N/A",
            "primary_goal": r.get("primary_goal", ""),
            "sub_goal": r.get("sub_goal", ""),
            "messaging_focus": r.get("messaging_focus", ""),
            "theme_1": th.get("theme_1", "Accomplishment"),
            "theme_2": th.get("theme_2", "Ownership"),
            "theme_3": th.get("theme_3", "Loss Avoidance"),
            "theme_reasoning": th.get("theme_reasoning", ""),
        })
    return rows


def _flatten_themes(themes_list: list[dict]) -> list[dict]:
    templates = []
    for group in themes_list:
        theme = group.get("theme", "")
        for t in group.get("templates", []):
            templates.append({
                "theme_used": theme,
                "message_title_en": t.get("title_en", ""),
                "message_title_hi": t.get("title_hi", ""),
                "message_body_en": t.get("body_en", ""),
                "message_body_hi": t.get("body_hi", ""),
                "cta_text_en": t.get("cta_en", ""),
                "cta_text_hi": t.get("cta_hi", ""),
            })
    return templates


def _parse_template_response(text: str, rows: list[dict]) -> list[tuple[dict, list[dict]]]:
    cleaned = re.sub(r"```json\s*|```\s*", "", text).strip()
    cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse JSON from response:\n{cleaned[:300]}")
        parsed = json.loads(match.group())

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Parsed JSON is not a non-empty list")

    results = []
    if isinstance(parsed[0], dict) and "themes" in parsed[0]:
        row_lookup = {(str(r.get("segment_id", "")), r.get("lifecycle_stage", "")): r for r in rows}
        for i, entry in enumerate(parsed):
            sid = str(entry.get("segment_id", ""))
            lc = entry.get("lifecycle_stage", "")
            matched = row_lookup.get((sid, lc)) or (rows[i] if i < len(rows) else rows[-1])
            results.append((matched, _flatten_themes(entry.get("themes", []))))
    elif isinstance(parsed[0], dict) and "templates" in parsed[0]:
        results.append((rows[0], _flatten_themes(parsed)))
    else:
        raise ValueError(f"Unexpected JSON format. Keys: {list(parsed[0].keys())}")
    return results


def _generate_template_batch(rows: list[dict], system_prompt: str, max_retries: int = 5) -> list[tuple[dict, list[dict]]]:
    import requests as _requests

    api_key = require_env_key("GEMINI_API_KEY", "Required by Task 3 Template Generator.")
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    parts = [f"Generate templates for the following {len(rows)} input row(s).\n"]
    for idx, row in enumerate(rows, 1):
        parts.append(
            f"### INPUT ROW {idx}\n"
            f"- **Segment:** {row.get('segment_id', '')}\n"
            f"- **Lifecycle Stage:** {row.get('lifecycle_stage', '')}\n"
            f"- **A/B Variant:** {row.get('ab_variant', 'control')}\n"
            f"- **Sub Goal:** {row.get('sub_goal', '')}\n"
            f"- **Messaging Focus:** {row.get('messaging_focus', '')}\n"
            f"- **Theme 1:** {row.get('theme_1') or 'Accomplishment'}\n"
            f"- **Theme 2:** {row.get('theme_2') or 'Ownership'}\n"
            f"- **Theme 3:** {row.get('theme_3') or 'Loss Avoidance'}\n"
        )
    user_msg = "\n".join(parts)
    max_tok = min(16384 * len(rows), 65536)

    for attempt in range(1, max_retries + 1):
        try:
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": user_msg}]}],
                "generationConfig": {"maxOutputTokens": max_tok},
            }
            resp = _requests.post(GEMINI_REST_URL, headers=headers, json=payload, timeout=300)
            if resp.status_code != 200:
                raise RuntimeError(f"Gemini API {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            candidates = data.get("candidates", [])
            finish_reason = candidates[0].get("finishReason", "") if candidates else ""
            if finish_reason == "MAX_TOKENS" and attempt < max_retries and max_tok < 65536:
                max_tok = min(max_tok + 4096, 65536)
                time.sleep(1)
                continue
            content_parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            response_text = content_parts[0].get("text", "") if content_parts else ""
            if not response_text:
                raise RuntimeError(f"Empty Gemini response (finishReason={finish_reason or 'UNKNOWN'})")
            return _parse_template_response(response_text, rows)
        except Exception as exc:
            err_str = str(exc)
            if "API_KEY_INVALID" in err_str or "invalid api key" in err_str.lower():
                raise
            if ("quota" in err_str.lower() or "429" in err_str) and attempt < max_retries:
                m = re.search(r"retry in ([\d.]+)s", err_str)
                time.sleep(float(m.group(1)) + 5 if m else 60)
            elif attempt < max_retries:
                time.sleep(2 ** attempt)
            else:
                raise


def _load_completed_pairs(csv_path: str) -> tuple[set[tuple[str, str]], int]:
    done: set[tuple[str, str]] = set()
    max_tid = 0
    if not os.path.exists(csv_path):
        return done, max_tid
    for row in read_csv_dicts(csv_path):
        done.add((str(row.get("segment_id", "")), row.get("lifecycle_stage", "")))
        tid = row.get("template_id", "")
        if tid.startswith("TPL_"):
            try:
                max_tid = max(max_tid, int(tid.split("_")[1]))
            except ValueError:
                pass
    return done, max_tid


def run_template_generation(resume_file: str | None = None) -> list[dict]:
    system_prompt = _build_template_system_prompt()
    reader = _load_template_data(ITER1_SEGMENT_GOALS, ITER0_USER_SEGMENTS, ITER0_COMM_THEMES)
    fieldnames = [
        "segment_id", "lifecycle_stage", "theme_used", "template_id",
        "message_title_en", "message_title_hi",
        "message_body_en", "message_body_hi",
        "cta_text_en", "cta_text_hi", "generated_at",
    ]

    if resume_file:
        output_path = resume_file if os.sep in resume_file else os.path.join(ITER1_DIR, resume_file)
        done_pairs, max_tid = _load_completed_pairs(output_path)
        reader = [r for r in reader if (str(r.get("segment_id", "")), r.get("lifecycle_stage", "")) not in done_pairs]
    else:
        output_path = ITER1_MESSAGE_TEMPLATES
        max_tid = 0

    if not reader:
        logger.info("No Iteration 1 template rows to generate.")
        return []

    batches = [reader[i:i + BATCH_SIZE] for i in range(0, len(reader), BATCH_SIZE)]
    errors: list[dict] = []
    quality_warnings = [0]
    write_lock = threading.Lock()
    errors_lock = threading.Lock()
    tid_counter = [max_tid + 1]

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    file_mode = "a" if resume_file and os.path.exists(output_path) else "w"
    with open(output_path, file_mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if file_mode == "w":
            writer.writeheader()
        csv_file.flush()

        def process_batch(batch_idx: int, batch_rows: list[dict]):
            try:
                results = _generate_template_batch(batch_rows, system_prompt)
                with write_lock:
                    for row, templates in results:
                        rows_to_write = []
                        for t in templates:
                            if validate_template_row(t):
                                quality_warnings[0] += 1
                            rows_to_write.append({
                                "segment_id": row.get("segment_id", ""),
                                "lifecycle_stage": row.get("lifecycle_stage", ""),
                                "theme_used": t.get("theme_used", ""),
                                "template_id": f"TPL_{tid_counter[0]:04d}",
                                "message_title_en": t.get("message_title_en", ""),
                                "message_title_hi": t.get("message_title_hi", ""),
                                "message_body_en": t.get("message_body_en", ""),
                                "message_body_hi": t.get("message_body_hi", ""),
                                "cta_text_en": t.get("cta_text_en", ""),
                                "cta_text_hi": t.get("cta_text_hi", ""),
                                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                            })
                            tid_counter[0] += 1
                        writer.writerows(rows_to_write)
                    csv_file.flush()
            except Exception as exc:
                logger.error("Batch %d failed: %s", batch_idx, exc)
                with errors_lock:
                    for r in batch_rows:
                        errors.append({
                            "batch": batch_idx,
                            "segment": r.get("segment_id", ""),
                            "lifecycle": r.get("lifecycle_stage", ""),
                            "error": str(exc),
                        })

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(process_batch, idx, batch) for idx, batch in enumerate(batches, 1)]
            for future in as_completed(futures):
                future.result()

    if quality_warnings[0]:
        logger.warning("Template quality checks flagged %d Iteration 1 template(s).", quality_warnings[0])
    if errors:
        logger.error("%d template row(s) failed during Iteration 1 generation.", len(errors))
    return errors


# ── 4. ORCHESTRATION ──────────────────────────────────────────────────────────

def run_task3(
    experiment_path: str | None = None,
    resume_file: str | None = None,
    skip_goals: bool = False,
    skip_templates: bool = False,
    skip_schedule: bool = False,
) -> dict:
    os.makedirs(ITER0_DIR, exist_ok=True)
    os.makedirs(ITER1_DIR, exist_ok=True)

    exp_path = experiment_path or EXPERIMENT_RESULTS
    if not os.path.exists(exp_path):
        raise FileNotFoundError(
            f"Experiment results CSV not found: '{exp_path}'. "
            "Pass --experiment <path> or place experiment_results.csv in project root."
        )

    exp_df = pd.read_csv(exp_path)
    if os.path.abspath(exp_path) != os.path.abspath(EXPERIMENT_RESULTS):
        exp_df.to_csv(EXPERIMENT_RESULTS, index=False)

    rl_comprehensive, _, _ = run_rl_scoring(exp_df)

    if skip_goals and os.path.exists(ITER1_SEGMENT_GOALS):
        goals_df = pd.read_csv(ITER1_SEGMENT_GOALS)
        logger.info("Reusing existing %s", ITER1_SEGMENT_GOALS)
    else:
        goals_df = run_segment_goals_update(rl_comprehensive)

    template_errors: list[dict] = []
    if not skip_templates:
        template_errors = run_template_generation(resume_file=resume_file)

    timing_recs_df = generate_segment_timing_top3(rl_comprehensive, output_path=ITER1_TIMING_RECS)

    if not skip_schedule:
        schedule_generator_iteration_1(rl_comprehensive, goals_df)

    generate_delta_report(
        iter0_templates_path=ITER0_MESSAGE_TEMPLATES,
        iter1_templates_path=ITER1_MESSAGE_TEMPLATES,
        iter0_schedule_path=ITER0_NOTIF_SCHEDULE,
        iter1_schedule_path=ITER1_NOTIF_SCHEDULE,
        iter0_timing_path=ITER0_TIMING_RECS,
        iter1_timing_path=ITER1_TIMING_RECS,
        experiment_path=EXPERIMENT_RESULTS,
        output_path=LEARNING_DELTA_REPORT,
    )
    logger.info("Task 3 complete. Delta report saved -> %s", LEARNING_DELTA_REPORT)

    return {
        "rl_rows": len(rl_comprehensive),
        "goals_rows": len(goals_df),
        "timing_segments": len(timing_recs_df),
        "template_errors": template_errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Aurora — Task 3 RL Learning Engine")
    parser.add_argument("--experiment", default=None, help="Path to experiment_results.csv")
    parser.add_argument("--resume", default=None, help="Resume Iteration 1 template CSV")
    parser.add_argument("--skip-goals", action="store_true", help="Reuse existing iter1 segment_goals.csv")
    parser.add_argument("--skip-templates", action="store_true", help="Skip regenerating iter1 templates")
    parser.add_argument("--skip-schedule", action="store_true", help="Skip regenerating iter1 schedule")
    args = parser.parse_args()

    summary = run_task3(
        experiment_path=args.experiment,
        resume_file=args.resume,
        skip_goals=args.skip_goals,
        skip_templates=args.skip_templates,
        skip_schedule=args.skip_schedule,
    )
    if summary["template_errors"]:
        raise SystemExit(1)

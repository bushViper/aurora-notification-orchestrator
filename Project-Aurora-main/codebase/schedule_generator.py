"""
Notification Schedule Generator — Project Aurora
================================================
Generates personalized notification schedules for Iteration 0 (pre-learning)
and Iteration 1 (post-RL learning).

All execution is strictly inside functions so importing
``schedule_generator_iteration_1`` never triggers Iteration 0 or API calls.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from typing import Any

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aurora_utils import (
    ZONE_TIME_MAP,
    find_behavioral_csv,
    require_env_key,
    setup_logger,
)

logger = setup_logger("aurora.schedule")

MODEL_NAME = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

ITER0_DIR = "iteration_0_before_learning"
ITER1_DIR = "iteration_1_after_learning"

ZONE_CHANNEL_MAP = {
    1: "push",
    2: "push",
    3: "in_app",
    4: "in_app",
    5: "push",
    6: "push",
}

PLACEHOLDERS = (
    "coins_balance",
    "streak_current",
    "exercises_completed_7d",
    "sessions_last_7d",
)
MESSAGE_FIELDS = (
    "message_title_en",
    "message_title_hi",
    "message_body_en",
    "message_body_hi",
)


def _get_anthropic_client():
    import anthropic

    api_key = require_env_key(
        "ANTHROPIC_API_KEY", "Required by Schedule Generator."
    )
    return anthropic.Anthropic(api_key=api_key)


def _find_behavioral_csv() -> str:
    return find_behavioral_csv(".")


def _repair_truncated_json(raw: str) -> dict[str, Any]:
    """
    Repair JSON that was truncated mid-stream by the LLM hitting max_tokens.

    Strategy:
      1. Strip markdown fences and whitespace.
      2. Try parsing as-is.
      3. Trim to last complete object/array boundary and close open delimiters.
      4. Regex-extract ``"segment|lifecycle": {"Drive": score, ...}`` blocks.
    """
    raw = raw.strip()
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"^```\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    text = raw
    last_good = len(text)
    brace_depth = 0
    bracket_depth = 0
    in_string = False
    escape_next = False
    depth_at_last_good = (0, 0)

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth >= 0:
                last_good = i + 1
                depth_at_last_good = (brace_depth, bracket_depth)
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth >= 0:
                last_good = i + 1
                depth_at_last_good = (brace_depth, bracket_depth)

    trimmed = re.sub(r",\s*$", "", text[:last_good])
    open_braces, open_brackets = depth_at_last_good
    closers = "}" * max(open_braces, 0) + "]" * max(open_brackets, 0)

    try:
        return json.loads(trimmed + closers)
    except json.JSONDecodeError:
        pass

    pattern = r'"([^"]+)"\s*:\s*\{([^}]*)\}'
    matches = re.findall(pattern, raw)
    if matches:
        result: dict[str, dict[str, float]] = {}
        for key, inner in matches:
            drives: dict[str, float] = {}
            for drive_name, score_str in re.findall(r'"([^"]+)"\s*:\s*([\d.]+)', inner):
                try:
                    drives[drive_name] = float(score_str)
                except ValueError:
                    drives[drive_name] = 0.5
            if drives:
                result[key] = drives
        if result:
            return result

    raise json.JSONDecodeError(
        f"Could not repair truncated JSON. Raw starts with: {raw[:200]}...",
        raw,
        0,
    )


def engagement_state(activeness: float) -> str:
    if activeness > 0.7:
        return "high"
    if activeness > 0.4:
        return "medium"
    return "low"


def activeness_multiplier(state: str) -> dict[str, float]:
    if state == "low":
        return {
            "Loss Avoidance": 1.5,
            "Scarcity": 1.4,
            "Social Influence": 1.2,
            "Empowerment": 1.1,
            "Ownership": 1.0,
            "Epic Meaning": 1.0,
            "Unpredictability": 1.0,
            "Accomplishment": 0.7,
        }
    if state == "high":
        return {
            "Accomplishment": 1.5,
            "Ownership": 1.3,
            "Empowerment": 1.2,
            "Social Influence": 1.1,
            "Epic Meaning": 1.1,
            "Unpredictability": 1.0,
            "Scarcity": 0.8,
            "Loss Avoidance": 0.7,
        }
    return {
        "Loss Avoidance": 1.0,
        "Scarcity": 1.0,
        "Social Influence": 1.0,
        "Empowerment": 1.0,
        "Ownership": 1.0,
        "Epic Meaning": 1.0,
        "Unpredictability": 1.0,
        "Accomplishment": 1.0,
    }


def get_notification_count(activeness: float) -> int:
    if activeness < 0.2:
        return 3
    if activeness < 0.4:
        return 4
    if activeness < 0.55:
        return 5
    if activeness <= 0.7:
        return 6
    if activeness <= 0.8:
        return 7
    if activeness <= 0.9:
        return 8
    return 9


def _get_channel(
    user_id: Any,
    zone: Any,
    lifecycle: str,
    whatsapp_sent: dict[Any, bool],
) -> str:
    zone_int = int(zone)
    lc = str(lifecycle).lower().strip()
    if lc == "churned":
        if not whatsapp_sent.get(user_id, False):
            whatsapp_sent[user_id] = True
            return "whatsapp"
        return "push" if zone_int in (1, 2, 3, 4) else "sms"
    if lc == "inactive":
        if not whatsapp_sent.get(user_id, False):
            whatsapp_sent[user_id] = True
            return "whatsapp"
        return "sms" if zone_int in (3, 4, 5) else "push"
    if lc == "trial":
        if zone_int == 5 and not whatsapp_sent.get(user_id, False):
            whatsapp_sent[user_id] = True
            return "whatsapp"
        if zone_int in (1, 3):
            return "push"
        if zone_int in (2, 4):
            return "in_app"
        return "push"
    return ZONE_CHANNEL_MAP.get(zone_int, "push")


def _merge_timings(df: pd.DataFrame, timings_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge timing recommendations supporting both:
      - User-level schema:    ``user_id, top_zone_1, top_zone_2, top_zone_3``
      - Segment-level schema: ``segment_id, top1_zone, top2_zone, top3_zone``
    """
    cols = set(timings_df.columns)
    if {"user_id", "top_zone_1", "top_zone_2", "top_zone_3"}.issubset(cols):
        slim = timings_df[["user_id", "top_zone_1", "top_zone_2", "top_zone_3"]].drop_duplicates("user_id")
        return df.merge(slim, on="user_id", how="left")

    if {"segment_id", "top1_zone", "top2_zone", "top3_zone"}.issubset(cols):
        slim = timings_df[["segment_id", "top1_zone", "top2_zone", "top3_zone"]].copy()
        slim["segment_id"] = slim["segment_id"].astype(str)
        slim = slim.drop_duplicates("segment_id").rename(
            columns={
                "top1_zone": "top_zone_1",
                "top2_zone": "top_zone_2",
                "top3_zone": "top_zone_3",
            }
        )
        return df.merge(slim, on="segment_id", how="left")

    raise ValueError(
        f"Unrecognized timing_recommendations.csv schema. Columns found: {sorted(cols)}"
    )


def _score_drives_with_llm(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    tasks = []
    for (segment, lifecycle), group in df.groupby(["segment_id", "lifecycle_stage"]):
        sample = group.iloc[0]
        tasks.append({
            "segment": segment,
            "lifecycle": lifecycle,
            "text": f"GOAL:\n{sample['primary_goal']}\n\nSUBGOAL:\n{sample['sub_goal']}",
            "drives": [sample["drive_1"], sample["drive_2"], sample["drive_3"]],
        })

    prompt_parts = [
        "Score Octalysis drive effectiveness for each task.",
        "Return ONLY JSON.",
        'FORMAT:\n{\n"segment|lifecycle": {\n"DriveName": score\n}\n}',
        "Scores must be between 0 and 1.",
        "TASKS:",
    ]
    for t in tasks:
        prompt_parts.append(
            f"\nSEGMENT: {t['segment']}\nLIFECYCLE: {t['lifecycle']}\n"
            f"TEXT:\n{t['text']}\n"
            f"DRIVES:\n{t['drives'][0]}\n{t['drives'][1]}\n{t['drives'][2]}"
        )

    client = _get_anthropic_client()
    response = client.messages.create(
        model=MODEL_NAME,
        max_tokens=8192,
        temperature=0,
        messages=[{"role": "user", "content": [{"type": "text", "text": "\n".join(prompt_parts)}]}],
    )
    raw = response.content[0].text.strip()
    return _repair_truncated_json(raw)


def _allocate_drive_counts(df: pd.DataFrame, drive_scores: dict[str, dict[str, float]]) -> pd.DataFrame:
    for i in range(1, 4):
        df[f"score_final_drive_{i}"] = 0.0

    for index, row in df.iterrows():
        key = f"{row['segment_id']}|{row['lifecycle_stage']}"
        segment_scores = drive_scores.get(key, {})
        drives = [row["drive_1"], row["drive_2"], row["drive_3"]]
        state = engagement_state(float(row["activeness_score"]))
        multiplier = activeness_multiplier(state)
        values = [float(segment_scores.get(d, 0.5)) * multiplier.get(d, 1.0) for d in drives]
        total = sum(values) or 1.0

        notif = int(row["notification_count"])
        scaled = [(v / total) * notif for v in values]
        floors = [int(x) for x in scaled]
        remainder = notif - sum(floors)
        order = sorted(range(3), key=lambda i: scaled[i] - floors[i], reverse=True)
        for i in range(max(remainder, 0)):
            floors[order[i]] += 1

        for i in range(3):
            df.at[index, f"score_final_drive_{i + 1}"] = floors[i]
    return df


def _enrich_notifications(
    output: pd.DataFrame,
    templates_df: pd.DataFrame,
    user_behavior_df: pd.DataFrame,
) -> pd.DataFrame:
    if output.empty:
        return pd.DataFrame(columns=[
            "user_id", "time", "template_id", "channel",
            "template_message_title_en", "template_message_title_hi",
            "template_message_body_en", "template_message_body_hi",
        ])

    message_cols = ["template_id", *MESSAGE_FIELDS]
    template_text = templates_df[message_cols].copy()
    template_text["template_id"] = template_text["template_id"].astype(str)
    output = output.copy()
    output["template_id"] = output["template_id"].astype(str)
    output = output.merge(template_text, on="template_id", how="left")

    behavior_cols = ["user_id", *PLACEHOLDERS]
    output = output.merge(user_behavior_df[behavior_cols].drop_duplicates("user_id"), on="user_id", how="left")

    def _replace_placeholders(row):
        for col in MESSAGE_FIELDS:
            val = row[col]
            text = "" if pd.isna(val) else str(val)
            for ph in PLACEHOLDERS:
                ph_val = row[ph]
                replacement = "" if pd.isna(ph_val) else str(ph_val)
                text = text.replace(f"{{{ph}}}", replacement)
            row[col] = text
        return row

    output = output.apply(_replace_placeholders, axis=1)
    output = output.drop(columns=list(PLACEHOLDERS))
    return output.rename(columns={
        "message_title_en": "template_message_title_en",
        "message_title_hi": "template_message_title_hi",
        "message_body_en": "template_message_body_en",
        "message_body_hi": "template_message_body_hi",
    })


def _build_schedule_df(
    df: pd.DataFrame,
    templates_df: pd.DataFrame,
    template_scores: dict[str, int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    rng = random.Random(seed)
    template_lookup: dict[tuple[str, str, str], list[str]] = {}
    for _, row in templates_df.iterrows():
        key = (str(row["segment_id"]), str(row["lifecycle_stage"]).lower().strip(), str(row["theme_used"]))
        template_lookup.setdefault(key, []).append(str(row["template_id"]))

    for i in range(1, 4):
        df[f"template_drive_{i}"] = ""

    for index, row in df.iterrows():
        for i in range(1, 4):
            key = (str(row["segment_id"]), str(row["lifecycle_stage"]).lower().strip(), str(row[f"drive_{i}"]))
            df.at[index, f"template_drive_{i}"] = ",".join(template_lookup.get(key, []))

    whatsapp_sent: dict[Any, bool] = {}
    notifications: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        selected: list[str] = []
        for i in range(1, 4):
            count = int(row[f"score_final_drive_{i}"])
            if count <= 0:
                continue
            pool = [t for t in str(row[f"template_drive_{i}"]).split(",") if t]
            if not pool:
                continue
            if template_scores is not None:
                scored = sorted(
                    ((t, template_scores.get(t, 1)) for t in pool),
                    key=lambda x: x[1],
                    reverse=True,
                )
                take = min(count, len(scored))
                selected.extend(t for t, _ in scored[:take])
            else:
                take = min(count, len(pool))
                selected.extend(rng.sample(pool, take))

        rng.shuffle(selected)
        if not selected:
            continue

        zone_buckets = {
            "top_zone_1": selected[:1],
            "top_zone_2": selected[1:2],
            "top_zone_3": selected[2:],
        }
        for zone_col, t_list in zone_buckets.items():
            zone = row.get(zone_col)
            if pd.isna(zone) or not t_list:
                continue
            zone_int = int(zone)
            start, end = ZONE_TIME_MAP.get(zone_int, (18, 21))
            interval = (end - start) / (len(t_list) + 1)
            for idx, tid in enumerate(t_list):
                time_value = start + interval * (idx + 1)
                hour = int(time_value) % 24
                minute = int((time_value - int(time_value)) * 60)
                channel = _get_channel(row["user_id"], zone_int, row["lifecycle_stage"], whatsapp_sent)
                notifications.append({
                    "user_id": row["user_id"],
                    "time": f"{hour:02d}:{minute:02d}",
                    "template_id": tid,
                    "channel": channel,
                })

    if not notifications:
        return pd.DataFrame(columns=["user_id", "time", "template_id", "channel"])

    output = pd.DataFrame(notifications)
    output["time_dt"] = pd.to_datetime(output["time"], format="%H:%M")
    return output.sort_values(["user_id", "time_dt"]).drop(columns=["time_dt"])


def _prepare_user_frame(
    segments: pd.DataFrame,
    themes: pd.DataFrame,
    goals: pd.DataFrame,
    timings: pd.DataFrame,
) -> pd.DataFrame:
    df = segments[["user_id", "segment_id", "lifecycle_stage", "activeness_score"]].copy()
    df["segment_id"] = df["segment_id"].astype(str)
    df["lifecycle_stage"] = df["lifecycle_stage"].astype(str).str.lower().str.strip()

    themes_clean = themes[["segment_id", "drive_1", "drive_2", "drive_3"]].copy()
    themes_clean["segment_id"] = themes_clean["segment_id"].astype(str)
    themes_clean = themes_clean.drop_duplicates("segment_id")

    goals_clean = goals[["segment_id", "lifecycle_stage", "primary_goal", "sub_goal"]].copy()
    goals_clean["segment_id"] = goals_clean["segment_id"].astype(str)
    goals_clean["lifecycle_stage"] = goals_clean["lifecycle_stage"].astype(str).str.lower().str.strip()
    goals_clean = goals_clean.drop_duplicates(["segment_id", "lifecycle_stage"])

    df = df.merge(themes_clean, on="segment_id", how="left")
    df = df.merge(goals_clean, on=["segment_id", "lifecycle_stage"], how="left")
    df = _merge_timings(df, timings)
    return df


def schedule_generator_iteration_0(
    behavioral_path: str | None = None,
    output_path: str = os.path.join(ITER0_DIR, "user_notification_schedule.csv"),
    seed: int = 42,
) -> pd.DataFrame:
    """Build Iteration 0 (pre-learning) personalized notification schedule."""
    behavioral_path = behavioral_path or _find_behavioral_csv()
    segments = pd.read_csv(os.path.join(ITER0_DIR, "user_segments.csv"))
    goal = pd.read_csv(os.path.join(ITER0_DIR, "segment_goals.csv"))
    timings = pd.read_csv(os.path.join(ITER0_DIR, "timing_recommendations.csv"))
    themes = pd.read_csv(os.path.join(ITER0_DIR, "communication_themes.csv"))
    templates = pd.read_csv(os.path.join(ITER0_DIR, "message_templates.csv"))
    user_behavior = pd.read_csv(behavioral_path)

    df = _prepare_user_frame(segments, themes, goal, timings)
    drive_scores = _score_drives_with_llm(df)
    df["notification_count"] = df["activeness_score"].apply(get_notification_count)
    df = _allocate_drive_counts(df, drive_scores)

    output = _build_schedule_df(df, templates, template_scores=None, seed=seed)
    output = _enrich_notifications(output, templates, user_behavior)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    output.to_csv(output_path, index=False)
    logger.info("Saved Iteration 0 schedule -> %s (%d rows)", output_path, len(output))
    return output


def schedule_generator_iteration_1(
    rl_strategy: pd.DataFrame,
    goals_df: pd.DataFrame,
    behavioral_path: str | None = None,
    output_path: str = os.path.join(ITER1_DIR, "user_notification_schedule.csv"),
    seed: int = 42,
) -> pd.DataFrame:
    """Build Iteration 1 (post-RL learning) personalized notification schedule."""
    behavioral_path = behavioral_path or _find_behavioral_csv()
    segments = pd.read_csv(os.path.join(ITER1_DIR, "user_segments.csv"))
    timings_path = os.path.join(ITER1_DIR, "timing_recommendations.csv")
    if not os.path.exists(timings_path):
        timings_path = os.path.join(ITER0_DIR, "timing_recommendations.csv")
    timings = pd.read_csv(timings_path)
    themes = pd.read_csv(os.path.join(ITER0_DIR, "communication_themes.csv"))
    templates_rl = pd.read_csv(os.path.join(ITER1_DIR, "message_templates.csv"))
    user_behavior_rl = pd.read_csv(behavioral_path)

    df_rl = _prepare_user_frame(segments, themes, goals_df, timings)
    drive_scores = _score_drives_with_llm(df_rl)

    template_scores: dict[str, int] = {}
    for _, r in rl_strategy.iterrows():
        score = 1
        if r["rl_classification"] == "GOOD":
            score += 1
        elif r["rl_classification"] == "BAD":
            score -= 1
        template_scores[str(r["template_id"])] = score

    # FIX: uninstall_rate is a fraction (0.02 = 2%), NOT a percentage > 2.
    segment_uninstall_rate = rl_strategy.groupby(rl_strategy["segment_id"].astype(str))["uninstall_rate"].mean()
    high_uninstall_segments = set(segment_uninstall_rate[segment_uninstall_rate > 0.02].index)

    df_rl["notification_count"] = df_rl["activeness_score"].apply(get_notification_count)
    if high_uninstall_segments:
        mask = df_rl["segment_id"].astype(str).isin(high_uninstall_segments)
        df_rl.loc[mask, "notification_count"] = (df_rl.loc[mask, "notification_count"] - 2).clip(lower=1)
        logger.info("Applied -2/day safety cap to %d high-uninstall segment(s): %s",
                    len(high_uninstall_segments), sorted(high_uninstall_segments))

    df_rl = _allocate_drive_counts(df_rl, drive_scores)

    output = _build_schedule_df(df_rl, templates_rl, template_scores=template_scores, seed=seed)
    output = _enrich_notifications(output, templates_rl, user_behavior_rl)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    output.to_csv(output_path, index=False)
    logger.info("Saved Iteration 1 schedule -> %s (%d rows)", output_path, len(output))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Aurora — Iteration 0 Schedule Generator")
    parser.add_argument("--data", default=None, help="Path to user behavioral CSV")
    parser.add_argument("--output", default=os.path.join(ITER0_DIR, "user_notification_schedule.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    schedule_generator_iteration_0(behavioral_path=args.data, output_path=args.output, seed=args.seed)

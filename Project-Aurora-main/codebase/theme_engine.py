"""
Theme Engine — Project Aurora
==============================
Reads segment_goals.csv from iteration_0_before_learning/
Uses Gemini (google-genai SDK) to assign top-3 Octalysis drives per segment.
Outputs communication_themes.csv to iteration_0_before_learning/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from aurora_utils import require_env_key, setup_logger

logger = setup_logger("aurora.theme_engine")

# ── Configuration ─────────────────────────────────────────────────────────────
ITER0_DIR = "iteration_0_before_learning"
SEGMENT_GOALS_CSV = os.path.join(ITER0_DIR, "segment_goals.csv")
OUTPUT_CSV = os.path.join(ITER0_DIR, "communication_themes.csv")
MODEL_ID = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

ALLOWED_DRIVES = [
    "Epic Meaning",
    "Accomplishment",
    "Empowerment",
    "Ownership",
    "Social Influence",
    "Scarcity",
    "Unpredictability",
    "Loss Avoidance",
]
DEFAULT_DRIVES = ["Accomplishment", "Ownership", "Loss Avoidance"]


def _normalize_drives(raw_drives) -> list[str]:
    """Ensure exactly 3 unique allowed Octalysis drives are returned."""
    if not isinstance(raw_drives, list):
        return list(DEFAULT_DRIVES)

    canonical_map = {d.lower(): d for d in ALLOWED_DRIVES}
    cleaned: list[str] = []
    for item in raw_drives:
        key = str(item or "").strip().lower()
        match = canonical_map.get(key)
        if match and match not in cleaned:
            cleaned.append(match)
        if len(cleaned) == 3:
            break

    for fallback in DEFAULT_DRIVES + ALLOWED_DRIVES:
        if len(cleaned) == 3:
            break
        if fallback not in cleaned:
            cleaned.append(fallback)
    return cleaned[:3]


def _serialize_segment_id(segment_id):
    """Convert numpy/pandas scalar segment IDs to JSON-safe Python values."""
    text = str(segment_id)
    try:
        return int(segment_id) if float(text).is_integer() else text
    except (TypeError, ValueError):
        return text


def run_theme_engine(
    segment_goals_csv: str = SEGMENT_GOALS_CSV,
    output_csv: str = OUTPUT_CSV,
    api_key: str | None = None,
    max_retries: int = 3,
):
    from google import genai
    from google.genai import types as genai_types

    resolved_key = api_key or require_env_key(
        "GEMINI_API_KEY", "Required by Theme Engine."
    )
    client = genai.Client(api_key=resolved_key)

    segment_goals = pd.read_csv(segment_goals_csv)
    logger.info("Loaded segment_goals: %s", segment_goals.shape)

    segment_profiles = []
    for segment_id, group in segment_goals.groupby("segment_id"):
        profile = {
            "segment_id": _serialize_segment_id(segment_id),
            "segment_name": str(group["segment_name"].iloc[0]),
            "segment_data": group.to_dict(orient="records"),
        }
        segment_profiles.append(profile)

    prompt = f"""
You are an expert in behavioral design, EdTech retention, and the Octalysis Framework.
I have a dataset of user segments. Each segment profile contains all temporal data (D0 to D90 focus), propensity scores, and a specific goal hierarchy.

Analyze EACH segment profile provided in the JSON array below. For each unique 'segment_id', synthesize all the provided data and select exactly the 3 most effective Octalysis Core Drives from the allowed list to motivate them globally across their lifecycle.

Allowed Octalysis Core Drives:
{chr(10).join(f"- {d}" for d in ALLOWED_DRIVES)}

When making your decision, heavily weigh:
1. The specific propensity scores and dominant propensity for each segment.
2. The hierarchical relationship between the 'primary_goal' (which shifts based on their lifecycle period) and their 'sub_goal' (which is unique to their behavioral segment).
3. The progression of their messaging focuses from D0 through D90.

Here are the segment profiles:
{json.dumps(segment_profiles, indent=2, default=str)}

Return a JSON array of objects with this strict structure. Return exactly ONE object per unique 'segment_id':
[
  {{
    "segment_id": "string or int",
    "top_3_drives": ["drive1", "drive2", "drive3"],
    "reasoning": "A 1-sentence explanation synthesizing why these 3 drives perfectly align this segment's specific subgoals with the broader lifecycle primary goals."
  }}
]
"""

    mapped_drives = None
    for attempt in range(1, max_retries + 1):
        try:
            logger.info("Sending %d segment profiles to Gemini (%s) [attempt %d/%d]...",
                        len(segment_profiles), MODEL_ID, attempt, max_retries)
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            mapped_drives = json.loads(response.text)
            if not isinstance(mapped_drives, list) or not mapped_drives:
                raise ValueError("Gemini returned empty or non-list JSON for themes.")
            break
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Theme Engine failed after {max_retries} attempts: {exc}"
                ) from exc
            wait = 2 ** attempt
            logger.warning("Attempt %d failed (%s). Retrying in %ds...", attempt, exc, wait)
            time.sleep(wait)

    rows = []
    for entry in mapped_drives:
        d1, d2, d3 = _normalize_drives(entry.get("top_3_drives"))
        rows.append({
            "segment_id": str(entry.get("segment_id", "")),
            "drive_1": d1,
            "drive_2": d2,
            "drive_3": d3,
            "reasoning": str(entry.get("reasoning", "")).strip(),
        })

    output_df = pd.DataFrame(rows).drop_duplicates(subset=["segment_id"])
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    output_df.to_csv(output_csv, index=False)
    logger.info("Saved communication_themes.csv -> %s (%d segments)", output_csv, len(output_df))
    return output_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Project Aurora — Theme Engine")
    parser.add_argument("--input", default=SEGMENT_GOALS_CSV, help="Path to segment_goals.csv")
    parser.add_argument("--output", default=OUTPUT_CSV, help="Path to output communication_themes.csv")
    args = parser.parse_args()
    run_theme_engine(segment_goals_csv=args.input, output_csv=args.output)

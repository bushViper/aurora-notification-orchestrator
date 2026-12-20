"""
Stdlib unit tests for Project Aurora core utilities, delta reporting,
healthcheck validation, and CLI parsing.

Runs with zero third-party packages or API keys:
    python -m unittest discover -s Project-Aurora-main/tests -v
"""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODEBASE = os.path.join(ROOT, "codebase")
if CODEBASE not in sys.path:
    sys.path.insert(0, CODEBASE)

import aurora_utils
import generate_delta_report as gdr
import healthcheck
import run_pipeline


class TestAuroraUtils(unittest.TestCase):
    def test_parse_bool_variants(self):
        for truthy in (True, 1, 1.0, "true", " TRUE ", "Yes", "y", "1"):
            self.assertTrue(aurora_utils.parse_bool(truthy), f"Expected True for {truthy!r}")
        for falsy in (False, 0, 0.0, "false", " FALSE ", "No", "n", "0", "", None, float("nan")):
            self.assertFalse(aurora_utils.parse_bool(falsy), f"Expected False for {falsy!r}")

    def test_safe_float_and_int(self):
        self.assertEqual(aurora_utils.safe_float("3.14"), 3.14)
        self.assertEqual(aurora_utils.safe_float("bad", 1.5), 1.5)
        self.assertEqual(aurora_utils.safe_float(float("nan"), 2.0), 2.0)
        self.assertEqual(aurora_utils.safe_int("7.0"), 7)
        self.assertEqual(aurora_utils.safe_int("nope", 9), 9)

    def test_find_behavioral_csv_excludes_derived_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "user_segments.csv",
                "user_notification_schedule.csv",
                "user_behavioral_data.csv",
                "experiment_results.csv",
            ):
                open(os.path.join(tmp, name), "w", encoding="utf-8").close()
            found = aurora_utils.find_behavioral_csv(tmp)
            self.assertEqual(os.path.basename(found), "user_behavioral_data.csv")

    def test_validate_template_row(self):
        good = {
            "theme_used": "Accomplishment",
            "message_title_en": "Keep Your Streak!",
            "message_title_hi": "Yaar Streak Bachao!",
            "message_body_en": "You have {streak_current} days active.",
            "message_body_hi": "Aapki {streak_current} din ki streak ready hai.",
            "cta_text_en": "Practice Now Today",
            "cta_text_hi": "Abhi Practice Karo",
        }
        self.assertEqual(aurora_utils.validate_template_row(good), [])

        bad = dict(good)
        bad["message_title_en"] = "X" * 45
        bad["message_body_en"] = "Check {unknown_var} now"
        bad["cta_text_hi"] = ""
        warnings = aurora_utils.validate_template_row(bad)
        self.assertTrue(any("title_too_long" in w for w in warnings))
        self.assertTrue(any("unknown_placeholder" in w for w in warnings))
        self.assertTrue(any("missing_field:cta_text_hi" in w for w in warnings))


class TestDeltaReport(unittest.TestCase):
    def test_frequency_changes_long_form_schedule(self):
        user_segments = [
            {"user_id": "u1", "segment_id": "0"},
            {"user_id": "u2", "segment_id": "0"},
        ]
        # Iter0: 3 notifs per user; Iter1: 1 notif per user
        iter0_sched = [{"user_id": uid, "time": "08:00", "template_id": f"T{i}", "channel": "push"}
                       for uid in ("u1", "u2") for i in range(3)]
        iter1_sched = [{"user_id": uid, "time": "08:00", "template_id": "T1", "channel": "push"}
                       for uid in ("u1", "u2")]
        experiment = [{"segment_id": "0", "uninstall_rate": "0.03"}]

        deltas = gdr.detect_frequency_changes(iter0_sched, iter1_sched, experiment, user_segments=user_segments)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(deltas[0]["before_value"], "3.0 notifs/day")
        self.assertEqual(deltas[0]["after_value"], "1.0 notifs/day")
        self.assertIn("guardrail", deltas[0]["metric_trigger"])

    def test_timing_changes_mixed_user_and_segment_schemas(self):
        user_segments = [
            {"user_id": "u1", "segment_id": "0"},
            {"user_id": "u2", "segment_id": "0"},
        ]
        iter0_timing = [
            {"user_id": "u1", "top_zone_1": "1"},  # early_morning
            {"user_id": "u2", "top_zone_1": "1"},
        ]
        iter1_timing = [
            {"segment_id": "0", "primary_window": "evening"},
        ]
        experiment = [
            {"segment_id": "0", "notification_window": "early_morning", "ctr": "0.05"},
            {"segment_id": "0", "notification_window": "evening", "ctr": "0.20"},
        ]
        deltas = gdr.detect_timing_changes(iter0_timing, iter1_timing, experiment, user_segments=user_segments)
        self.assertEqual(len(deltas), 1)
        self.assertEqual(deltas[0]["before_value"], "early_morning")
        self.assertEqual(deltas[0]["after_value"], "evening")
        self.assertIn("20.0%", deltas[0]["explanation"])


class TestHealthcheckAndPipelineCLI(unittest.TestCase):
    def test_healthcheck_reports_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = healthcheck.main(["--root", tmp, "--iter", "iter0"])
            self.assertEqual(code, 1)

    def test_healthcheck_passes_valid_iter0(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "iteration_0_before_learning")
            os.makedirs(d)
            with open(os.path.join(d, "company_north_star.json"), "w", encoding="utf-8") as f:
                json.dump({"metric": "m", "justification": "j", "measurable_proxy": "p"}, f)
            with open(os.path.join(d, "feature_goal_map.json"), "w", encoding="utf-8") as f:
                json.dump([], f)
            with open(os.path.join(d, "allowed_tone_hook_matrix.json"), "w", encoding="utf-8") as f:
                json.dump({"allowed_tones": ["warm"], "disallowed_tones": ["rude"], "octalysis_hooks": {}}, f)

            def _write_csv(name, headers, row):
                with open(os.path.join(d, name), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=headers)
                    w.writeheader()
                    w.writerow(row)

            _write_csv("user_segments.csv", healthcheck.REQUIRED_SEGMENT_COLS, {c: "0" for c in healthcheck.REQUIRED_SEGMENT_COLS})
            _write_csv("segment_goals.csv", healthcheck.REQUIRED_GOAL_COLS, {c: "x" for c in healthcheck.REQUIRED_GOAL_COLS})
            _write_csv("communication_themes.csv", ("segment_id", "drive_1", "drive_2", "drive_3", "reasoning"),
                       {"segment_id": "0", "drive_1": "a", "drive_2": "b", "drive_3": "c", "reasoning": "r"})
            _write_csv("message_templates.csv", healthcheck.REQUIRED_TEMPLATE_COLS,
                       {c: "ok" for c in healthcheck.REQUIRED_TEMPLATE_COLS})
            _write_csv("timing_recommendations.csv", ("user_id", "top_zone_1"), {"user_id": "0", "top_zone_1": "1"})
            _write_csv("user_notification_schedule.csv", ("user_id", "time", "template_id", "channel"),
                       {"user_id": "0", "time": "08:00", "template_id": "T1", "channel": "push"})

            code = healthcheck.main(["--root", tmp, "--iter", "iter0"])
            self.assertEqual(code, 0)

    def test_pipeline_cli_parser(self):
        args = run_pipeline.build_parser().parse_args([
            "--data", "users.csv",
            "--kb", "kb.md",
            "--experiment", "exp.csv",
            "--skip-task3",
            "--check",
        ])
        self.assertEqual(args.data, "users.csv")
        self.assertEqual(args.kb, "kb.md")
        self.assertEqual(args.experiment, "exp.csv")
        self.assertTrue(args.skip_task3)
        self.assertTrue(args.check)


if __name__ == "__main__":
    unittest.main()

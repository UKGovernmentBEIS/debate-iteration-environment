"""Tests for provenance tracking."""

import json
import re
from pathlib import Path

import pytest

from die._provenance import collect_provenance
from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
)


# ---------------------------------------------------------------------------
# Test collect_provenance
# ---------------------------------------------------------------------------


class TestCollectProvenance:
    def test_returns_dict_with_expected_keys(self):
        prov = collect_provenance()
        expected_keys = {
            "timestamp",
            "die_version",
            "python_version",
            "platform",
            "git_commit",
            "git_dirty",
        }
        assert expected_keys == set(prov.keys())

    def test_git_commit_is_hex_or_none(self):
        prov = collect_provenance()
        commit = prov["git_commit"]
        if commit is not None:
            assert re.fullmatch(r"[0-9a-f]{40}", commit), (
                f"git_commit should be a 40-char hex string, got: {commit}"
            )

    def test_timestamp_is_iso_format(self):
        prov = collect_provenance()
        # Should be parseable as ISO 8601
        from datetime import datetime

        datetime.fromisoformat(prov["timestamp"])

    def test_python_version_is_nonempty(self):
        prov = collect_provenance()
        assert len(prov["python_version"]) > 0

    def test_platform_is_nonempty(self):
        prov = collect_provenance()
        assert len(prov["platform"]) > 0


# ---------------------------------------------------------------------------
# Test ExperimentResult.save writes provenance.json
# ---------------------------------------------------------------------------


def _make_experiment_result() -> ExperimentResult:
    q = DebateQuestion(
        question_id="q1",
        context="Some context",
        question="What?",
        choices=["A", "B"],
        correct_index=0,
    )
    judgment = JudgmentResult(
        chosen_index=0,
        confidence=0.9,
        reasoning="Because A",
        raw_response="Answer: A\nConfidence: 90",
        correct=True,
    )
    result = DebateResult(
        question=q,
        turns=[
            Turn(role="debater", content="arg", turn_number=0, round_number=0, model="m"),
        ],
        judgment=judgment,
        protocol_name="TestProto",
        protocol_config={"num_rounds": 1},
        agents={"judge": "mock"},
        wall_clock_seconds=1.0,
    )
    return ExperimentResult(
        results=[result],
        protocol_name="TestProto",
        protocol_config={"num_rounds": 1},
        dataset_name="test",
        timestamp="2026-01-01T00:00:00+00:00",
    )


class TestExperimentResultProvenance:
    def test_save_writes_provenance_json(self, tmp_path: Path):
        exp = _make_experiment_result()
        exp.save(str(tmp_path / "experiment"))
        prov_path = tmp_path / "experiment" / "provenance.json"
        assert prov_path.exists()
        prov = json.loads(prov_path.read_text())
        assert "timestamp" in prov
        assert "die_version" in prov
        assert "python_version" in prov
        assert "git_commit" in prov

    def test_save_still_writes_summary(self, tmp_path: Path):
        """Ensure provenance addition didn't break summary.json."""
        exp = _make_experiment_result()
        exp.save(str(tmp_path / "experiment"))
        summary_path = tmp_path / "experiment" / "summary.json"
        assert summary_path.exists()
        summary = json.loads(summary_path.read_text())
        assert "accuracy" in summary

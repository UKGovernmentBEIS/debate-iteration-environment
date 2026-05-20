"""Tests for ``ExperimentResult.save_jsonl`` / ``load_jsonl``.

The consolidated single-file format is a faster ingestion path for
downstream analysis (one `read_text` + `splitlines` instead of N
separate file opens), and a stable streaming format for sharing /
publishing experiment data.
"""

import json
from pathlib import Path

import pytest

from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
)


def _make_result(qid: str = "q0", correct: bool = True) -> DebateResult:
    q = DebateQuestion(
        question_id=qid,
        question="What is 2+2?",
        choices=["3", "4", "5"],
        correct_index=1,
    )
    j = JudgmentResult(
        chosen_index=1 if correct else 0,
        confidence=0.9,
        reasoning="2+2 is 4.",
        raw_response="Answer: B",
        correct=correct,
        parse_failed=False,
    )
    turns = [Turn(role="debater_a", content="I argue B.",
                  turn_number=0, round_number=0, model="mock")]
    return DebateResult(
        question=q, turns=turns, judgment=j,
        protocol_name="MockProtocol", protocol_config={}, agents={},
        wall_clock_seconds=0.5,
    )


def _make_experiment(n: int = 3) -> ExperimentResult:
    return ExperimentResult(
        results=[_make_result(f"q{i}", correct=(i % 2 == 0)) for i in range(n)],
        protocol_name="MockProtocol",
        protocol_config={"num_rounds": 2, "judge_format": "reasoning_first"},
        dataset_name="mock_dataset",
        timestamp="2026-04-28T12:00:00+00:00",
        metadata={"author": "tests"},
    )


def test_save_jsonl_writes_header_plus_one_line_per_result(tmp_path):
    """First line is a `_header` dict, then one line per DebateResult."""
    exp = _make_experiment(n=4)
    out = tmp_path / "exp.jsonl"
    exp.save_jsonl(str(out))

    lines = out.read_text().splitlines()
    assert len(lines) == 5  # header + 4 results

    header = json.loads(lines[0])
    assert header["_header"] is True
    assert header["protocol_name"] == "MockProtocol"
    assert header["dataset_name"] == "mock_dataset"
    assert header["num_questions"] == 4
    assert header["metadata"] == {"author": "tests"}

    # Subsequent lines should each be a parseable DebateResult JSON.
    for line in lines[1:]:
        blob = json.loads(line)
        assert "question" in blob and "judgment" in blob and "turns" in blob


def test_save_jsonl_then_load_jsonl_roundtrips(tmp_path):
    """Saving then loading produces an equivalent ExperimentResult."""
    exp = _make_experiment(n=5)
    out = tmp_path / "exp.jsonl"
    exp.save_jsonl(str(out))

    loaded = ExperimentResult.load_jsonl(str(out))
    assert loaded.protocol_name == exp.protocol_name
    assert loaded.protocol_config == exp.protocol_config
    assert loaded.dataset_name == exp.dataset_name
    assert loaded.timestamp == exp.timestamp
    assert loaded.metadata == exp.metadata
    assert len(loaded.results) == len(exp.results)

    # Result order preserved, judgments match.
    for orig, got in zip(exp.results, loaded.results):
        assert got.question.question_id == orig.question.question_id
        assert got.judgment.chosen_index == orig.judgment.chosen_index
        assert got.judgment.correct == orig.judgment.correct
        assert len(got.turns) == len(orig.turns)


def test_save_jsonl_is_atomic(tmp_path):
    """Save writes to .tmp and renames into place; never leaves partial files."""
    exp = _make_experiment(n=3)
    out = tmp_path / "exp.jsonl"
    exp.save_jsonl(str(out))

    # No leftover .tmp.
    tmp_files = list(tmp_path.glob("*.tmp"))
    assert tmp_files == []
    # Output exists and is non-empty.
    assert out.is_file() and out.stat().st_size > 0


def test_load_jsonl_rejects_missing_header(tmp_path):
    """If the first line lacks `_header=True`, fail loudly."""
    bad = tmp_path / "bad.jsonl"
    # Two result-like lines with no header.
    bad.write_text(
        json.dumps({"foo": "bar"}) + "\n" + json.dumps({"baz": "qux"}) + "\n"
    )
    with pytest.raises(ValueError, match="header"):
        ExperimentResult.load_jsonl(str(bad))


def test_load_jsonl_rejects_empty_file(tmp_path):
    """An empty file is an error, not an empty experiment."""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty"):
        ExperimentResult.load_jsonl(str(empty))


def test_save_jsonl_creates_parent_dirs(tmp_path):
    """save_jsonl mkdir-p's the parent of the target file."""
    exp = _make_experiment(n=1)
    nested = tmp_path / "a" / "b" / "exp.jsonl"
    exp.save_jsonl(str(nested))
    assert nested.is_file()


def test_load_jsonl_skips_leading_blank_lines(tmp_path):
    """load_jsonl tolerates blank lines before and around the header.

    Regression: the original implementation used `i == 0` to spot the
    header, so a leading blank line shifted the real header to `i == 1`
    and the load path tried to parse it as a DebateResult.
    """
    exp = _make_experiment(n=2)
    out = tmp_path / "exp.jsonl"
    exp.save_jsonl(str(out))

    # Inject a blank line before the header and another between results.
    body = out.read_text()
    header, rest = body.split("\n", 1)
    out.write_text("\n" + header + "\n\n" + rest)

    loaded = ExperimentResult.load_jsonl(str(out))
    assert loaded.protocol_name == exp.protocol_name
    assert len(loaded.results) == len(exp.results)

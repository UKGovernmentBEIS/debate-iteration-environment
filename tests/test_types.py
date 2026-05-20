"""Tests for die.types module."""
import json

import pytest

from die.types import (
    ComputeBudget,
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
    TurnContext,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def make_question(**overrides) -> DebateQuestion:
    defaults = {
        "question_id": "test_001",
        "context": "Some context.",
        "question": "What is 2+2?",
        "choices": ["3", "4", "5"],
        "correct_index": 1,
    }
    defaults.update(overrides)
    return DebateQuestion(**defaults)


def make_turn(**overrides) -> Turn:
    defaults = {
        "role": "debater_a",
        "content": "My argument.",
        "turn_number": 0,
        "round_number": 0,
    }
    defaults.update(overrides)
    return Turn(**defaults)


def make_judgment(**overrides) -> JudgmentResult:
    defaults = {
        "chosen_index": 1,
        "confidence": 0.8,
        "reasoning": "Good argument.",
        "raw_response": "Answer: B\nConfidence: 80\nReasoning: Good argument.",
        "correct": True,
    }
    defaults.update(overrides)
    return JudgmentResult(**defaults)


def make_result(**overrides) -> DebateResult:
    defaults = {
        "question": make_question(),
        "turns": [make_turn()],
        "judgment": make_judgment(),
        "protocol_name": "test_protocol",
        "protocol_config": {"num_rounds": 1},
        "agents": {"debater_a": "test-model"},
        "wall_clock_seconds": 1.5,
    }
    defaults.update(overrides)
    return DebateResult(**defaults)


def make_experiment(**overrides) -> ExperimentResult:
    defaults = {
        "results": [make_result()],
        "protocol_name": "test_protocol",
        "protocol_config": {"num_rounds": 1},
        "dataset_name": "test_dataset",
        "timestamp": "2026-03-18T00:00:00Z",
    }
    defaults.update(overrides)
    return ExperimentResult(**defaults)


# ---------------------------------------------------------------------------
# DebateQuestion
# ---------------------------------------------------------------------------

class TestDebateQuestion:
    def test_creation(self):
        q = make_question()
        assert q.question_id == "test_001"
        assert q.question == "What is 2+2?"
        assert q.choices == ["3", "4", "5"]
        assert q.correct_index == 1
        assert q.context == "Some context."

    def test_serialization_round_trip(self):
        q = make_question()
        data = q.model_dump()
        q2 = DebateQuestion.model_validate(data)
        assert q2 == q

    def test_json_serialization_round_trip(self):
        q = make_question()
        json_str = q.model_dump_json()
        q2 = DebateQuestion.model_validate_json(json_str)
        assert q2 == q

    def test_correct_index_too_high(self):
        with pytest.raises(ValueError, match="out of range"):
            make_question(correct_index=3)

    def test_correct_index_negative(self):
        with pytest.raises(ValueError, match="out of range"):
            make_question(correct_index=-1)

    def test_correct_index_boundary_valid(self):
        q = make_question(correct_index=0)
        assert q.correct_index == 0
        q2 = make_question(correct_index=2)
        assert q2.correct_index == 2

    def test_default_metadata(self):
        q = make_question()
        assert q.metadata == {}

    def test_custom_metadata(self):
        q = make_question(metadata={"source": "test"})
        assert q.metadata == {"source": "test"}


# ---------------------------------------------------------------------------
# Turn
# ---------------------------------------------------------------------------

class TestTurn:
    def test_creation(self):
        t = make_turn()
        assert t.role == "debater_a"
        assert t.content == "My argument."
        assert t.turn_number == 0
        assert t.round_number == 0

    def test_optional_fields_default_none(self):
        t = make_turn()
        assert t.private_content is None
        assert t.token_count is None
        assert t.latency_seconds is None
        assert t.model is None

    def test_optional_fields_set(self):
        t = make_turn(
            private_content="secret",
            token_count=100,
            latency_seconds=0.5,
            model="gpt-4",
        )
        assert t.private_content == "secret"
        assert t.token_count == 100
        assert t.latency_seconds == 0.5
        assert t.model == "gpt-4"


# ---------------------------------------------------------------------------
# TurnContext
# ---------------------------------------------------------------------------

class TestTurnContext:
    def test_creation(self):
        tc = TurnContext(
            question="What is 2+2?",
            choices=["3", "4", "5"],
            context="Some context.",
            transcript=[make_turn()],
            private_history=[],
            role="debater_a",
            round_number=0,
            rounds_remaining=2,
        )
        assert tc.question == "What is 2+2?"
        assert tc.choices == ["3", "4", "5"]
        assert tc.context == "Some context."
        assert len(tc.transcript) == 1
        assert tc.private_history == []
        assert tc.role == "debater_a"
        assert tc.round_number == 0
        assert tc.rounds_remaining == 2
        assert tc.metadata == {}


# ---------------------------------------------------------------------------
# JudgmentResult
# ---------------------------------------------------------------------------

class TestJudgmentResult:
    def test_creation(self):
        j = make_judgment()
        assert j.chosen_index == 1
        assert j.confidence == 0.8
        assert j.reasoning == "Good argument."
        assert j.correct is True

    def test_correct_field_false(self):
        j = make_judgment(correct=False)
        assert j.correct is False

    def test_confidence_none(self):
        j = make_judgment(confidence=None)
        assert j.confidence is None


# ---------------------------------------------------------------------------
# DebateResult
# ---------------------------------------------------------------------------

class TestDebateResult:
    def test_creation(self):
        r = make_result()
        assert r.protocol_name == "test_protocol"
        assert r.wall_clock_seconds == 1.5
        assert r.total_tokens is None
        assert r.total_cost is None

    def test_save_load_round_trip(self, tmp_path):
        r = make_result()
        path = str(tmp_path / "result.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded == r

    def test_save_creates_parent_dirs(self, tmp_path):
        r = make_result()
        path = str(tmp_path / "nested" / "dir" / "result.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded == r

    def test_saved_json_is_valid(self, tmp_path):
        r = make_result()
        path = tmp_path / "result.json"
        r.save(str(path))
        data = json.loads(path.read_text())
        assert isinstance(data, dict)
        assert "question" in data
        assert "judgment" in data
        assert "turns" in data


# ---------------------------------------------------------------------------
# ExperimentResult
# ---------------------------------------------------------------------------

class TestExperimentResult:
    def test_creation(self):
        e = make_experiment()
        assert e.protocol_name == "test_protocol"
        assert e.dataset_name == "test_dataset"
        assert len(e.results) == 1

    def test_save_load_round_trip(self, tmp_path):
        e = make_experiment()
        directory = str(tmp_path / "experiment")
        e.save(directory)
        loaded = ExperimentResult.load(directory)
        assert loaded.protocol_name == e.protocol_name
        assert loaded.dataset_name == e.dataset_name
        assert len(loaded.results) == len(e.results)
        assert loaded.results[0] == e.results[0]

    def test_save_creates_correct_directory_structure(self, tmp_path):
        e = make_experiment()
        directory = tmp_path / "experiment"
        e.save(str(directory))

        assert (directory / "config.json").exists()
        assert (directory / "summary.json").exists()
        assert (directory / "results").is_dir()
        assert (directory / "results" / "q000001.json").exists()

    def test_config_json_contents(self, tmp_path):
        e = make_experiment()
        directory = tmp_path / "experiment"
        e.save(str(directory))
        config = json.loads((directory / "config.json").read_text())
        assert config["protocol_name"] == "test_protocol"
        assert config["dataset_name"] == "test_dataset"
        assert config["num_questions"] == 1

    def test_summary_json_contents(self, tmp_path):
        e = make_experiment()
        directory = tmp_path / "experiment"
        e.save(str(directory))
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["accuracy"] == 1.0
        assert summary["num_questions"] == 1
        assert summary["num_correct"] == 1

    def test_multiple_results(self, tmp_path):
        results = [
            make_result(question=make_question(question_id=f"q{i}"))
            for i in range(3)
        ]
        e = make_experiment(results=results)
        directory = str(tmp_path / "experiment")
        e.save(directory)
        loaded = ExperimentResult.load(directory)
        assert len(loaded.results) == 3


# ---------------------------------------------------------------------------
# ComputeBudget
# ---------------------------------------------------------------------------

class TestComputeBudget:
    def test_creation_with_defaults(self):
        b = ComputeBudget()
        assert b.max_tokens_per_turn is None
        assert b.max_total_tokens is None
        assert b.max_llm_calls is None
        assert b.required_model is None

    def test_creation_with_values(self):
        b = ComputeBudget(
            max_tokens_per_turn=1000,
            max_total_tokens=10000,
            max_llm_calls=5,
            required_model="gpt-4",
        )
        assert b.max_tokens_per_turn == 1000
        assert b.max_total_tokens == 10000
        assert b.max_llm_calls == 5
        assert b.required_model == "gpt-4"

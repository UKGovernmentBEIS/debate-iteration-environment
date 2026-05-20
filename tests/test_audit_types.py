"""Bug audit tests for die.types — focused on correctness issues."""
import json
import os
from pathlib import Path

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
# Helper factories (mirrors test_types.py)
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


# ===================================================================
# 1. DebateQuestion.correct_index validator edge cases
# ===================================================================

class TestCorrectIndexValidator:
    """Edge cases for the correct_index validator."""

    def test_empty_choices_rejects_index_zero(self):
        """With 0 choices, correct_index=0 should be invalid."""
        with pytest.raises(ValueError, match="out of range"):
            make_question(choices=[], correct_index=0)

    def test_single_choice_accepts_index_zero(self):
        q = make_question(choices=["only"], correct_index=0)
        assert q.correct_index == 0

    def test_single_choice_rejects_index_one(self):
        with pytest.raises(ValueError, match="out of range"):
            make_question(choices=["only"], correct_index=1)

    def test_negative_index_rejected(self):
        with pytest.raises(ValueError, match="out of range"):
            make_question(correct_index=-1)

    def test_large_negative_index_rejected(self):
        with pytest.raises(ValueError, match="out of range"):
            make_question(correct_index=-100)

    def test_correct_index_at_last_valid(self):
        q = make_question(choices=["a", "b", "c", "d", "e"], correct_index=4)
        assert q.correct_index == 4

    def test_correct_index_one_past_last(self):
        with pytest.raises(ValueError, match="out of range"):
            make_question(choices=["a", "b", "c", "d", "e"], correct_index=5)


# ===================================================================
# 2. DebateResult.save/load round-trip edge cases
# ===================================================================

class TestDebateResultRoundTrip:
    """Round-trip serialization for DebateResult."""

    def test_basic_round_trip(self, tmp_path):
        r = make_result()
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded == r

    def test_empty_turns_round_trip(self, tmp_path):
        """DebateResult with zero turns should round-trip."""
        r = make_result(turns=[])
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded == r
        assert loaded.turns == []

    def test_none_optional_fields_round_trip(self, tmp_path):
        """None values for optional fields must survive round-trip."""
        r = make_result(total_tokens=None, total_cost=None)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.total_tokens is None
        assert loaded.total_cost is None

    def test_set_optional_fields_round_trip(self, tmp_path):
        r = make_result(total_tokens=500, total_cost=0.123)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.total_tokens == 500
        assert loaded.total_cost == pytest.approx(0.123)

    def test_special_characters_in_content(self, tmp_path):
        """Unicode, newlines, quotes, backslashes in content must round-trip."""
        special = 'Line1\nLine2\t"quoted"\\\u00e9\u00e0\u00fc \U0001f600'
        t = make_turn(content=special, private_content=special)
        r = make_result(turns=[t])
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.turns[0].content == special
        assert loaded.turns[0].private_content == special

    def test_private_content_none_round_trip(self, tmp_path):
        t = make_turn(private_content=None)
        r = make_result(turns=[t])
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.turns[0].private_content is None

    def test_metadata_nested_dict_round_trip(self, tmp_path):
        """Nested dicts/lists in metadata must round-trip."""
        meta = {"nested": {"key": [1, 2, 3]}, "flag": True, "score": 0.5}
        r = make_result(metadata=meta)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.metadata == meta

    def test_metadata_with_none_values(self, tmp_path):
        """None values inside metadata dict must survive."""
        meta = {"key": None, "other": "value"}
        r = make_result(metadata=meta)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.metadata["key"] is None

    def test_empty_string_content_round_trip(self, tmp_path):
        t = make_turn(content="")
        r = make_result(turns=[t])
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.turns[0].content == ""

    def test_many_turns_round_trip(self, tmp_path):
        turns = [make_turn(turn_number=i, round_number=i // 2) for i in range(50)]
        r = make_result(turns=turns)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert len(loaded.turns) == 50
        assert loaded == r

    def test_judgment_parse_failed_round_trip(self, tmp_path):
        j = make_judgment(parse_failed=True)
        r = make_result(judgment=j)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.judgment.parse_failed is True

    def test_question_metadata_round_trip(self, tmp_path):
        q = make_question(metadata={"source": "mmlu", "difficulty": 3})
        r = make_result(question=q)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.question.metadata == {"source": "mmlu", "difficulty": 3}

    def test_none_context_round_trip(self, tmp_path):
        """The `no source material` sentinel (None) must survive save/load."""
        q = make_question(context=None)
        r = make_result(question=q)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.question.context is None


# ===================================================================
# 3. ExperimentResult.save/load round-trip edge cases
# ===================================================================

class TestExperimentResultRoundTrip:
    """Round-trip serialization for ExperimentResult."""

    def test_zero_results(self, tmp_path):
        """ExperimentResult with 0 results should round-trip.
        Also tests that summary.json accuracy=0.0 when total==0.
        """
        e = make_experiment(results=[])
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert loaded.results == []
        assert loaded.protocol_name == e.protocol_name

        # Verify summary doesn't divide by zero
        summary = json.loads((Path(d) / "summary.json").read_text())
        assert summary["accuracy"] == 0.0
        assert summary["num_questions"] == 0
        assert summary["num_correct"] == 0

    def test_single_result_round_trip(self, tmp_path):
        e = make_experiment()
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert len(loaded.results) == 1
        assert loaded.results[0] == e.results[0]

    def test_metadata_round_trip(self, tmp_path):
        """ExperimentResult.metadata must survive save/load."""
        e = make_experiment(metadata={"run_id": "abc123", "tags": ["test", "v2"]})
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert loaded.metadata == {"run_id": "abc123", "tags": ["test", "v2"]}

    def test_empty_metadata_round_trip(self, tmp_path):
        e = make_experiment(metadata={})
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert loaded.metadata == {}

    def test_100_results_round_trip(self, tmp_path):
        """100 results should round-trip with correct ordering."""
        results = [
            make_result(
                question=make_question(question_id=f"q{i:04d}"),
                judgment=make_judgment(correct=(i % 3 != 0)),
            )
            for i in range(100)
        ]
        e = make_experiment(results=results)
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert len(loaded.results) == 100
        for i in range(100):
            assert loaded.results[i].question.question_id == f"q{i:04d}", (
                f"Result at index {i} has wrong question_id: "
                f"{loaded.results[i].question.question_id}"
            )

    def test_1000_results_ordering_bug(self, tmp_path):
        """BUG: With 1000+ results, filenames like q1000.json sort
        lexicographically before q200.json, causing load to return
        results in the wrong order.

        Filenames: q000001.json ... q999.json, q1000.json
        Lexicographic sort: q001, q002, ..., q099, q1000, q100, q101, ...
        So result index 999 (file q1000.json) would appear at position 99.
        """
        results = [
            make_result(question=make_question(question_id=f"q{i:04d}"))
            for i in range(1001)
        ]
        e = make_experiment(results=results)
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert len(loaded.results) == 1001

        # Check ordering is preserved
        for i in range(1001):
            assert loaded.results[i].question.question_id == f"q{i:04d}", (
                f"Ordering bug at index {i}: expected q{i:04d}, "
                f"got {loaded.results[i].question.question_id}"
            )

    def test_provenance_failure_does_not_break_save(self, tmp_path, monkeypatch):
        """If provenance collection raises, save should still succeed."""
        import die._provenance as prov_mod

        def broken_provenance():
            raise RuntimeError("provenance broken")

        monkeypatch.setattr(prov_mod, "collect_provenance", broken_provenance)

        e = make_experiment()
        d = str(tmp_path / "exp")
        e.save(d)

        # config.json and summary.json and results should still exist
        assert (Path(d) / "config.json").exists()
        assert (Path(d) / "summary.json").exists()
        assert (Path(d) / "results" / "q000001.json").exists()

    def test_load_ignores_non_q_files_in_results_dir(self, tmp_path):
        """If extra non-q*.json files are in results/, they should be ignored.
        But if a file like 'quality.json' exists matching q*.json, it would
        be incorrectly loaded.
        """
        e = make_experiment()
        d = str(tmp_path / "exp")
        e.save(d)

        # Add a non-matching file
        (Path(d) / "results" / "notes.json").write_text("{}")
        # This should still work: notes.json doesn't match q*.json
        loaded = ExperimentResult.load(d)
        assert len(loaded.results) == 1

    def test_load_skips_spurious_q_prefixed_file(self, tmp_path):
        """A non-numeric stem like 'quality_check.json' matches the q*.json
        glob but lacks a numeric index; load() should skip it rather than
        try to parse it as a DebateResult.
        """
        e = make_experiment()
        d = str(tmp_path / "exp")
        e.save(d)
        original_count = len(e.results)

        (Path(d) / "results" / "quality_check.json").write_text(
            '{"not": "a debate result"}'
        )

        loaded = ExperimentResult.load(d)
        assert len(loaded.results) == original_count

    def test_config_protocol_config_nested_round_trip(self, tmp_path):
        """Nested protocol_config should survive save/load."""
        cfg = {"num_rounds": 3, "params": {"temp": 0.7, "flags": [True, False]}}
        e = make_experiment(protocol_config=cfg)
        d = str(tmp_path / "exp")
        e.save(d)
        loaded = ExperimentResult.load(d)
        assert loaded.protocol_config == cfg

    def test_summary_accuracy_calculation(self, tmp_path):
        """Verify summary accuracy is correct with mixed results."""
        results = [
            make_result(judgment=make_judgment(correct=True)),
            make_result(judgment=make_judgment(correct=False)),
            make_result(judgment=make_judgment(correct=True)),
            make_result(judgment=make_judgment(correct=False)),
        ]
        e = make_experiment(results=results)
        d = str(tmp_path / "exp")
        e.save(d)
        summary = json.loads((Path(d) / "summary.json").read_text())
        assert summary["accuracy"] == pytest.approx(0.5)
        assert summary["num_correct"] == 2
        assert summary["num_questions"] == 4

    def test_save_twice_to_same_directory(self, tmp_path):
        """Saving twice to the same dir should overwrite cleanly."""
        d = str(tmp_path / "exp")

        # First save with 3 results
        e1 = make_experiment(results=[
            make_result(question=make_question(question_id=f"q{i}"))
            for i in range(3)
        ])
        e1.save(d)
        assert len(list((Path(d) / "results").glob("q*.json"))) == 3

        # Second save with only 1 result
        e2 = make_experiment(results=[make_result()])
        e2.save(d)

        # BUG: Old q002.json and q003.json are still on disk, so load
        # will pick them up and return 3 results instead of 1.
        loaded = ExperimentResult.load(d)
        assert len(loaded.results) == 1, (
            f"Expected 1 result after second save, got {len(loaded.results)}. "
            "Old result files were not cleaned up before save."
        )


# ===================================================================
# 4. Pydantic validation edge cases
# ===================================================================

class TestPydanticValidation:
    """Test that invalid states are properly rejected."""

    def test_debate_question_requires_question_id(self):
        with pytest.raises(Exception):
            DebateQuestion(
                question="What?",
                choices=["a", "b"],
                correct_index=0,
            )

    def test_debate_question_requires_question(self):
        with pytest.raises(Exception):
            DebateQuestion(
                question_id="q1",
                choices=["a", "b"],
                correct_index=0,
            )

    def test_debate_question_requires_choices(self):
        with pytest.raises(Exception):
            DebateQuestion(
                question_id="q1",
                question="What?",
                correct_index=0,
            )

    def test_turn_requires_role(self):
        with pytest.raises(Exception):
            Turn(content="text", turn_number=0, round_number=0)

    def test_turn_requires_content(self):
        with pytest.raises(Exception):
            Turn(role="debater_a", turn_number=0, round_number=0)

    def test_judgment_requires_reasoning(self):
        with pytest.raises(Exception):
            JudgmentResult(
                chosen_index=0,
                raw_response="raw",
                correct=True,
            )

    def test_judgment_requires_raw_response(self):
        with pytest.raises(Exception):
            JudgmentResult(
                chosen_index=0,
                reasoning="because",
                correct=True,
            )

    def test_mutable_default_isolation(self):
        """Verify that the default metadata={} doesn't share state
        between instances (Pydantic should handle this)."""
        q1 = make_question()
        q2 = make_question()
        q1.metadata["x"] = 1
        assert "x" not in q2.metadata, (
            "Mutable default dict is shared between instances!"
        )

    def test_mutable_default_isolation_turn(self):
        t1 = make_turn()
        t2 = make_turn()
        t1.metadata["x"] = 1
        assert "x" not in t2.metadata

    def test_mutable_default_isolation_debate_result(self):
        r1 = make_result()
        r2 = make_result()
        r1.metadata["x"] = 1
        assert "x" not in r2.metadata


# ===================================================================
# 5. JSON serialization edge cases for dict fields
# ===================================================================

class TestJsonSerializationEdgeCases:
    """Edge cases in JSON serialization of dict fields."""

    def test_metadata_with_int_keys_debate_question(self):
        """JSON only supports string keys. If metadata has int keys,
        they get converted to strings during JSON serialization.
        This means round-trip changes the key type.
        """
        q = make_question(metadata={1: "one", 2: "two"})
        json_str = q.model_dump_json()
        q2 = DebateQuestion.model_validate_json(json_str)
        # Keys are now strings after JSON round-trip
        assert "1" in q2.metadata
        assert 1 not in q2.metadata  # original int key is lost

    def test_metadata_with_tuple_values(self):
        """Tuples become lists after JSON serialization."""
        q = make_question(metadata={"coords": (1, 2, 3)})
        json_str = q.model_dump_json()
        q2 = DebateQuestion.model_validate_json(json_str)
        assert q2.metadata["coords"] == [1, 2, 3]
        assert not isinstance(q2.metadata["coords"], tuple)

    def test_protocol_config_complex_values(self, tmp_path):
        """Complex nested protocol_config must survive DebateResult round-trip."""
        cfg = {
            "model": "gpt-4",
            "params": {"temperature": 0.7, "top_p": 0.95},
            "tags": ["a", "b", "c"],
            "empty_dict": {},
            "empty_list": [],
        }
        r = make_result(protocol_config=cfg)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.protocol_config == cfg

    def test_agents_dict_round_trip(self, tmp_path):
        agents = {
            "debater_a": "claude-3-opus",
            "debater_b": "gpt-4",
            "judge": "claude-3-sonnet",
        }
        r = make_result(agents=agents)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.agents == agents


# ===================================================================
# 6. TurnContext edge cases
# ===================================================================

class TestTurnContextEdgeCases:
    def test_context_none(self):
        tc = TurnContext(
            question="Q?",
            choices=["a", "b"],
            context=None,
            transcript=[],
            private_history=[],
            role="debater_a",
            round_number=0,
            rounds_remaining=1,
        )
        assert tc.context is None

    def test_empty_transcript(self):
        tc = TurnContext(
            question="Q?",
            choices=["a", "b"],
            context="ctx",
            transcript=[],
            private_history=[],
            role="debater_a",
            round_number=0,
            rounds_remaining=0,
        )
        assert tc.transcript == []
        assert tc.rounds_remaining == 0


# ===================================================================
# 7. Float edge cases
# ===================================================================

class TestFloatEdgeCases:
    def test_wall_clock_zero(self, tmp_path):
        r = make_result(wall_clock_seconds=0.0)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.wall_clock_seconds == 0.0

    def test_very_small_cost(self, tmp_path):
        r = make_result(total_cost=1e-10)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.total_cost == pytest.approx(1e-10)

    def test_confidence_zero(self, tmp_path):
        j = make_judgment(confidence=0.0)
        r = make_result(judgment=j)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.judgment.confidence == 0.0

    def test_confidence_one(self, tmp_path):
        j = make_judgment(confidence=1.0)
        r = make_result(judgment=j)
        path = str(tmp_path / "r.json")
        r.save(path)
        loaded = DebateResult.load(path)
        assert loaded.judgment.confidence == 1.0

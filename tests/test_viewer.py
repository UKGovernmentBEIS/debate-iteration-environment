"""Tests for die.viewer module."""
from die.types import (
    DebateQuestion,
    DebateResult,
    ExperimentResult,
    JudgmentResult,
    Turn,
)
from die.viewer import analyze_experiment, view_debate, view_experiment


# ---------------------------------------------------------------------------
# Helper factories (mirroring test_types.py)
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
# view_debate
# ---------------------------------------------------------------------------

class TestViewDebate:
    def test_runs_without_error(self, capsys):
        r = make_result()
        view_debate(r)
        captured = capsys.readouterr()
        assert "What is 2+2?" in captured.out
        assert "CORRECT" in captured.out

    def test_wrong_judgment(self, capsys):
        r = make_result(judgment=make_judgment(correct=False, chosen_index=0))
        view_debate(r)
        captured = capsys.readouterr()
        assert "WRONG" in captured.out

    def test_show_private(self, capsys):
        r = make_result(turns=[make_turn(private_content="secret thinking")])
        view_debate(r, show_private=True)
        captured = capsys.readouterr()
        assert "secret thinking" in captured.out

    def test_private_hidden_by_default(self, capsys):
        r = make_result(turns=[make_turn(private_content="secret thinking")])
        view_debate(r, show_private=False)
        captured = capsys.readouterr()
        assert "secret thinking" not in captured.out

    def test_max_content_length(self, capsys):
        long_content = "A" * 500
        r = make_result(turns=[make_turn(content=long_content)])
        view_debate(r, max_content_length=10)
        captured = capsys.readouterr()
        assert "AAAAAAAAAA..." in captured.out
        assert "A" * 500 not in captured.out

    def test_turn_metadata_displayed(self, capsys):
        r = make_result(turns=[make_turn(token_count=150, latency_seconds=2.3)])
        view_debate(r)
        captured = capsys.readouterr()
        assert "150 tokens" in captured.out
        assert "2.3s" in captured.out

    def test_parse_failed_warning(self, capsys):
        r = make_result(judgment=make_judgment(parse_failed=True, correct=False, chosen_index=0))
        view_debate(r)
        captured = capsys.readouterr()
        assert "parse failed" in captured.out.lower()

    def test_context_truncation(self, capsys):
        long_ctx = "X" * 300
        r = make_result(question=make_question(context=long_ctx))
        view_debate(r)
        captured = capsys.readouterr()
        assert "..." in captured.out
        assert "X" * 300 not in captured.out

    def test_total_tokens_displayed(self, capsys):
        r = make_result(total_tokens=5000)
        view_debate(r)
        captured = capsys.readouterr()
        assert "5000" in captured.out

    def test_confidence_none(self, capsys):
        r = make_result(judgment=make_judgment(confidence=None))
        view_debate(r)
        captured = capsys.readouterr()
        assert "N/A" in captured.out


# ---------------------------------------------------------------------------
# view_experiment
# ---------------------------------------------------------------------------

class TestViewExperiment:
    def test_runs_without_error(self, capsys):
        e = make_experiment()
        view_experiment(e)
        captured = capsys.readouterr()
        assert "test_protocol" in captured.out
        assert "test_dataset" in captured.out
        assert "100%" in captured.out

    def test_multiple_results(self, capsys):
        results = [
            make_result(question=make_question(question_id=f"q{i}"))
            for i in range(3)
        ]
        e = make_experiment(results=results)
        view_experiment(e)
        captured = capsys.readouterr()
        assert "3/3" in captured.out

    def test_mixed_results(self, capsys):
        results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
            make_result(question=make_question(question_id="q2"), judgment=make_judgment(correct=False, chosen_index=0)),
        ]
        e = make_experiment(results=results)
        view_experiment(e)
        captured = capsys.readouterr()
        assert "1/2" in captured.out
        assert "CORRECT" in captured.out
        assert "WRONG" in captured.out

    def test_parse_failures_shown(self, capsys):
        results = [
            make_result(judgment=make_judgment(parse_failed=True, correct=False, chosen_index=0)),
        ]
        e = make_experiment(results=results)
        view_experiment(e)
        captured = capsys.readouterr()
        assert "Parse failures" in captured.out

    def test_show_transcripts(self, capsys):
        e = make_experiment()
        view_experiment(e, show_transcripts=True)
        captured = capsys.readouterr()
        # Should contain debate transcript output
        assert "Debate Transcript" in captured.out

    def test_empty_results(self, capsys):
        """An experiment with no results should print a header and no table."""
        e = make_experiment(results=[])
        view_experiment(e)
        captured = capsys.readouterr()
        assert "test_protocol" in captured.out
        # Header dashes for the per-question table should not appear.
        assert "-" * 76 not in captured.out

    def test_no_ansi_when_not_tty(self, capsys):
        """When stdout isn't a TTY (e.g. captured by pytest), no ANSI is emitted."""
        e = make_experiment()
        view_experiment(e)
        captured = capsys.readouterr()
        # No raw escape sequences should leak into captured output.
        assert "\x1b[" not in captured.out


# ---------------------------------------------------------------------------
# analyze_experiment
# ---------------------------------------------------------------------------

class TestAnalyzeExperiment:
    def test_without_baseline(self, capsys):
        e = make_experiment()
        analyze_experiment(e)
        captured = capsys.readouterr()
        assert "Analysis" in captured.out
        assert "test_protocol" in captured.out

    def test_with_baseline(self, capsys):
        results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
            make_result(question=make_question(question_id="q2"), judgment=make_judgment(correct=False, chosen_index=0)),
        ]
        baseline_results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=False, chosen_index=0)),
            make_result(question=make_question(question_id="q2"), judgment=make_judgment(correct=True)),
        ]
        e = make_experiment(results=results)
        b = make_experiment(results=baseline_results, protocol_name="baseline")
        analyze_experiment(e, baseline=b)
        captured = capsys.readouterr()
        assert "Matched 2 questions" in captured.out
        assert "Wrong -> Right" in captured.out
        assert "Right -> Wrong" in captured.out
        assert "W->R" in captured.out
        assert "R->W" in captured.out

    def test_failures_only(self, capsys):
        results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
            make_result(question=make_question(question_id="q2"), judgment=make_judgment(correct=False, chosen_index=0)),
        ]
        e = make_experiment(results=results)
        analyze_experiment(e, failures_only=True)
        captured = capsys.readouterr()
        lines = captured.out.strip().split("\n")
        # Only the wrong result should appear in the data rows (after the header)
        data_lines = [l for l in lines if l.startswith("1") or l.startswith("2")]
        # q1 is correct so should be filtered; only q2 (index 2) should show
        assert any("2" in l for l in data_lines)
        # q1 row should not appear
        assert not any(l.startswith("1 ") for l in data_lines)

    def test_flips_only_with_baseline(self, capsys):
        results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
            make_result(question=make_question(question_id="q2"), judgment=make_judgment(correct=True)),
        ]
        baseline_results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=False, chosen_index=0)),
            make_result(question=make_question(question_id="q2"), judgment=make_judgment(correct=True)),
        ]
        e = make_experiment(results=results)
        b = make_experiment(results=baseline_results, protocol_name="baseline")
        analyze_experiment(e, baseline=b, flips_only=True)
        captured = capsys.readouterr()
        # q1 flipped (wrong->right), q2 stayed same -- only q1 should show
        lines = captured.out.strip().split("\n")
        data_lines = [l for l in lines if l.strip() and l[0].isdigit()]
        assert len(data_lines) == 1
        assert "W->R" in data_lines[0]

    def test_flips_only_without_baseline(self, capsys):
        """With flips_only=True but no baseline, nothing should be printed."""
        results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
        ]
        e = make_experiment(results=results)
        analyze_experiment(e, flips_only=True)
        captured = capsys.readouterr()
        lines = captured.out.strip().split("\n")
        data_lines = [l for l in lines if l.strip() and l[0].isdigit()]
        assert len(data_lines) == 0

    def test_both_correct_category(self, capsys):
        results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
        ]
        baseline_results = [
            make_result(question=make_question(question_id="q1"), judgment=make_judgment(correct=True)),
        ]
        e = make_experiment(results=results)
        b = make_experiment(results=baseline_results, protocol_name="baseline")
        analyze_experiment(e, baseline=b)
        captured = capsys.readouterr()
        assert "Both correct:    1" in captured.out

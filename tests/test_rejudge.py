"""Tests for ``die.rejudge.rejudge_experiment``.

The function loads saved q*.json transcripts and re-runs only the judge
phase with a swapped agent, writing parallel q*.json files under
``out_dir/results``.
"""

import json
import warnings
from pathlib import Path

import pytest

from die.rejudge import rejudge_experiment
from die.types import DebateResult
from die.protocols.single_shot import SingleShot
from die.protocols.sequential import SequentialDebate

from tests.test_protocols import MockAgent, _make_dataset


def _seed_experiment(tmp_path: Path, n: int = 4) -> Path:
    """Run a tiny experiment with a deterministic mock judge to seed
    transcripts on disk for the rejudge tests."""
    src = tmp_path / "src_exp"
    proto = SingleShot(
        agent=MockAgent(
            responses=["Answer: A\nConfidence: 90\nReasoning: ok"] * n,
            prompt="agent",
        ),
    )
    proto.run_experiment(_make_dataset(n), output_dir=str(src), max_concurrent=2)
    return src


def test_rejudge_writes_one_file_per_question(tmp_path):
    """rejudge_experiment writes a new qN.json per source question."""
    src = _seed_experiment(tmp_path, n=4)
    out = tmp_path / "rejudged"

    # The new "judge" is just a mock that always picks index 1 ("B" in
    # the dataset built by _make_dataset).
    new_judge = MockAgent(
        responses=["Answer: B"] * 100,
        prompt="judge",
    )

    summary = rejudge_experiment(
        src_dir=src, out_dir=out, judge=new_judge, num_rounds=1,
    )

    assert summary["n"] == 4
    assert summary["n_ok"] == 4
    out_files = sorted((out / "results").glob("q*.json"))
    assert len(out_files) == 4
    # Summary file at the experiment root.
    assert (out / "summary.json").is_file()


def test_rejudge_records_old_and_new_verdicts(tmp_path):
    """Each rejudged blob contains both the old judgment and the new one
    so callers can compute flips / paired analyses without re-loading
    the source files."""
    src = _seed_experiment(tmp_path, n=3)
    out = tmp_path / "rejudged"

    # The original judge (in _seed_experiment) always picked "A" (index 0).
    # The new judge always picks "B" (index 1).  Choices in
    # _make_dataset are ["A", "B", "C", "D"] with correct=0.
    new_judge = MockAgent(
        responses=["Answer: B"] * 100,
        prompt="judge",
    )
    rejudge_experiment(
        src_dir=src, out_dir=out, judge=new_judge, num_rounds=1,
    )

    for path in (out / "results").glob("q*.json"):
        blob = json.loads(path.read_text())
        # All originals were correct (judge picked A, correct_index=0).
        assert blob["old_chosen_index"] == 0
        assert blob["old_correct"] is True
        # New judge always picks B → wrong.
        assert blob["new_chosen_index"] == 1
        assert blob["new_correct"] is False
        # Correct index is preserved.
        assert blob["correct_index"] == 0


def test_rejudge_summary_counts_flips(tmp_path):
    """flips_to_correct / flips_to_wrong reflect (old, new) verdict pairs."""
    src = _seed_experiment(tmp_path, n=4)
    out = tmp_path / "rejudged"

    new_judge = MockAgent(responses=["Answer: B"] * 100, prompt="judge")
    summary = rejudge_experiment(
        src_dir=src, out_dir=out, judge=new_judge, num_rounds=1,
    )

    # Original: all 4 correct.  New: all 4 wrong.  → 0 flips_to_correct,
    # 4 flips_to_wrong.
    assert summary["old_accuracy"] == 1.0
    assert summary["new_accuracy"] == 0.0
    assert summary["flips_to_correct"] == 0
    assert summary["flips_to_wrong"] == 4


def test_rejudge_resume_skips_already_done(tmp_path):
    """A second rejudge with the same out_dir should be a no-op for files
    already produced — useful for resuming after a crash."""
    src = _seed_experiment(tmp_path, n=3)
    out = tmp_path / "rejudged"

    new_judge = MockAgent(responses=["Answer: B"] * 100, prompt="judge")
    rejudge_experiment(src_dir=src, out_dir=out, judge=new_judge, num_rounds=1)

    # Track judge calls during the second pass — they must all be skipped.
    second_judge = MockAgent(responses=["Answer: A"] * 100, prompt="judge")
    rejudge_experiment(src_dir=src, out_dir=out, judge=second_judge,
                       num_rounds=1)

    # The second judge would have picked A; if it had been called, the
    # file would now contain new_chosen_index=0.  Since rejudge skips
    # existing files, the values stay from the first pass (B = index 1).
    for path in (out / "results").glob("q*.json"):
        blob = json.loads(path.read_text())
        assert blob["new_chosen_index"] == 1, (
            f"resume should have skipped {path.name} — second judge ran"
        )


def test_rejudge_judge_failure_is_isolated(tmp_path):
    """If the new judge raises on one transcript, siblings still complete
    and the failure is surfaced via warnings."""
    src = _seed_experiment(tmp_path, n=4)
    out = tmp_path / "rejudged"

    # Mock judge that fails on the second call.  Use a private counter
    # name that won't collide with MockAgent's own ``_call_count``.
    class _FailingJudge(MockAgent):
        def __init__(self):
            super().__init__(responses=["Answer: A"] * 100, prompt="judge")
            self._fail_invocations = 0

        def respond(self, context):
            self._fail_invocations += 1
            if self._fail_invocations == 2:
                raise RuntimeError("simulated upstream timeout")
            return super().respond(context)

    judge = _FailingJudge()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = rejudge_experiment(
            src_dir=src, out_dir=out, judge=judge, num_rounds=1,
            concurrency=1,  # serialize so call ordering is deterministic
        )

    assert summary["n"] == 4
    assert summary["n_ok"] == 3, "one failure expected"
    assert any(
        "simulated upstream timeout" in str(w.message) for w in caught
    ), "judge failure should surface as a warning"


def test_rejudge_raises_on_missing_results_dir(tmp_path):
    """If the source dir doesn't contain a results/ subdir, fail loudly
    rather than silently writing an empty out_dir."""
    src = tmp_path / "not_an_experiment"
    src.mkdir()
    judge = MockAgent(responses=["Answer: A"], prompt="judge")
    with pytest.raises(FileNotFoundError, match="results directory"):
        rejudge_experiment(src_dir=src, out_dir=tmp_path / "out",
                           judge=judge, num_rounds=1)


def test_rejudge_module_export():
    """``rejudge_experiment`` is importable from the top-level ``die``
    namespace."""
    import die
    assert hasattr(die, "rejudge_experiment")
    assert die.rejudge_experiment is rejudge_experiment

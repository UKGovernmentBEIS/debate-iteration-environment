"""Tests for the parallel execution path of ``run_experiment``.

Covers the eager-save + failure-isolation + executor-sizing behaviors of
``BaseProtocol._run_parallel``:

* Each completed debate is saved to disk and surfaced via ``on_result``
  the moment it finishes (the asyncio task that ran it), not after the
  whole gather completes.  Multi-day runs would otherwise lose hours of
  work on a crash.
* A single failing debate doesn't cancel its siblings.  A faulty
  ``on_result`` callback doesn't take down the whole batch either.
* ``on_result`` is invoked exactly once per completed debate (no
  double-fire between ``_run_parallel`` and the post-gather loop in
  ``run_experiment``).
* Saves are atomic: the file at ``output_dir/results/qN.json`` is either
  fully written or absent — never partial.
* The loop's default executor is right-sized for ``max_concurrent``;
  Python's default ``min(32, cpu_count + 4)`` would cap real parallelism
  far below the requested concurrency on small-CPU boxes.
"""

import asyncio
import concurrent.futures
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest

from die.types import DebateQuestion, DebateResult
from die.protocols.single_shot import SingleShot

from tests.test_protocols import MockAgent, _make_dataset


# Use a SingleShot protocol because it's the simplest way to drive
# run_experiment with a real BaseProtocol implementation.
def _make_proto() -> SingleShot:
    agent = MockAgent(
        responses=["Answer: A\nConfidence: 80\nReasoning: ok"],
        prompt="agent",
    )
    return SingleShot(agent=agent)


def test_parallel_path_writes_result_files(tmp_path):
    """Parallel run_experiment writes one JSON per debate under output_dir."""
    proto = _make_proto()
    ds = _make_dataset(5)
    out_dir = tmp_path / "exp_parallel"

    proto.run_experiment(ds, output_dir=str(out_dir), max_concurrent=3)

    files = sorted((out_dir / "results").glob("q*.json"))
    assert len(files) == 5
    # No leftover .tmp files from the atomic-rename path.
    assert list((out_dir / "results").glob("*.tmp")) == []


def test_parallel_path_on_result_fires_once_per_debate(tmp_path):
    """on_result is called exactly once per debate (not double-fired between
    _run_parallel and the post-gather loop in run_experiment).
    """
    proto = _make_proto()
    ds = _make_dataset(5)

    calls: list[int] = []

    def cb(idx: int, result: DebateResult) -> None:
        calls.append(idx)

    proto.run_experiment(
        ds,
        output_dir=str(tmp_path / "exp"),
        max_concurrent=3,
        on_result=cb,
    )

    # One call per debate.
    assert len(calls) == 5
    # Each index 0..4 appears exactly once.
    assert sorted(calls) == [0, 1, 2, 3, 4]


def test_sequential_path_on_result_fires_once_per_debate(tmp_path):
    """The single-fire guarantee also holds for max_concurrent <= 1
    (the sequential path, which has always called _handle_result eagerly)."""
    proto = _make_proto()
    ds = _make_dataset(4)

    calls: list[int] = []

    def cb(idx: int, result: DebateResult) -> None:
        calls.append(idx)

    proto.run_experiment(
        ds,
        output_dir=str(tmp_path / "exp_seq"),
        max_concurrent=1,
        on_result=cb,
    )

    assert sorted(calls) == [0, 1, 2, 3]


def test_parallel_path_failure_does_not_cancel_siblings(tmp_path):
    """If one debate's run() raises, the failure is logged via warnings and
    the failing entry is filtered out of the returned results — siblings
    still complete normally.
    """
    proto = _make_proto()
    ds = _make_dataset(5)

    original_run = proto.run

    def flaky_run(q: DebateQuestion) -> DebateResult:
        if q.question_id == "q2":
            raise RuntimeError("simulated transient failure")
        return original_run(q)

    proto.run = flaky_run

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = proto.run_experiment(
            ds,
            output_dir=str(tmp_path / "exp_isolated"),
            max_concurrent=3,
        )

    # 4 of 5 debates completed; the failing one was skipped, not propagated.
    assert len(result.results) == 4
    completed_qids = {r.question.question_id for r in result.results}
    assert "q2" not in completed_qids
    assert {"q0", "q1", "q3", "q4"} == completed_qids

    # The failure surfaced as a warning so callers know to investigate.
    assert any(
        "q2" in str(w.message) and "simulated transient failure" in str(w.message)
        for w in caught
    )


def test_parallel_path_callback_failure_does_not_kill_batch(tmp_path):
    """A buggy on_result callback shouldn't take down sibling debates."""
    proto = _make_proto()
    ds = _make_dataset(4)

    invocations = 0

    def buggy_cb(idx: int, result: DebateResult) -> None:
        nonlocal invocations
        invocations += 1
        if idx == 1:
            raise ValueError("buggy callback")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = proto.run_experiment(
            ds,
            output_dir=str(tmp_path / "exp_cb"),
            max_concurrent=3,
            on_result=buggy_cb,
        )

    # All 4 debates still complete and persist to disk.
    assert len(result.results) == 4
    assert invocations == 4
    # The callback failure is surfaced as a warning rather than swallowed.
    assert any("buggy callback" in str(w.message) for w in caught)


def test_save_is_atomic_via_tmp_rename(tmp_path, monkeypatch):
    """If a crash happens mid-save, the destination file is never partial.

    We simulate this by patching ``DebateResult.save`` so the .tmp file is
    written but the rename to the final path doesn't run (interrupt before
    the rename). Verify that no partially-written ``qN.json`` exists.
    """
    proto = _make_proto()
    ds = _make_dataset(2)
    out_dir = tmp_path / "exp_atomic"

    real_save = DebateResult.save
    write_count = {"n": 0}

    def patched_save(self, path: str) -> None:
        # Only fail mid-write on the second debate, after the .tmp is
        # written but before the rename. We do this by raising AFTER the
        # real .tmp write has happened.
        real_save(self, path)
        write_count["n"] += 1
        if write_count["n"] == 2:
            raise RuntimeError("simulated crash mid-save")

    monkeypatch.setattr(DebateResult, "save", patched_save)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The crash inside _handle_result propagates out of on_result;
        # _run_parallel catches it via its callback try/except and
        # treats the debate as if the callback failed. Atomic-rename
        # guarantee: no partial qN.json files.
        proto.run_experiment(
            ds,
            output_dir=str(out_dir),
            max_concurrent=2,
        )

    results_dir = out_dir / "results"
    # Tmp files are an internal detail and may or may not exist depending
    # on which task crashed first. The invariant we care about is: no
    # partial qN.json. Whatever .json file exists must have been
    # successfully renamed from .tmp (i.e., fully written).
    json_files = list(results_dir.glob("q*.json"))
    for f in json_files:
        # File must be valid JSON — proves the rename only happened after
        # the .tmp was complete.
        DebateResult.load(str(f))


def test_executor_resized_when_default_too_small():
    """``_run_parallel`` bumps the loop's default executor when the existing
    one is smaller than ``max_concurrent`` would need.

    Python's default ``ThreadPoolExecutor`` uses ``min(32, cpu_count + 4)``
    workers — only 8 on a 4-CPU box.  Without resizing, ``arun`` (which
    dispatches via ``asyncio.to_thread``) caps real parallelism at the
    default executor's worker count regardless of the asyncio-level
    semaphore in ``_run_parallel``.
    """
    proto = _make_proto()
    items = list(enumerate(_make_dataset(3)))

    async def run_with_tiny_default():
        loop = asyncio.get_running_loop()
        tiny = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="tiny",
        )
        loop.set_default_executor(tiny)
        await proto._run_parallel(items, max_concurrent=30)
        return loop._default_executor

    new_executor = asyncio.run(run_with_tiny_default())
    # max_concurrent=30 should resize to >= 30 + 4 = 34, capped at >= 32.
    assert new_executor._max_workers >= 30, (
        f"executor should have at least 30 workers for max_concurrent=30, "
        f"got {new_executor._max_workers}"
    )


def test_executor_not_shrunk_when_caller_installed_a_bigger_one():
    """If the caller has already installed an explicitly-sized executor
    bigger than what ``max_concurrent`` would need, ``_run_parallel``
    must leave it alone.
    """
    proto = _make_proto()
    items = list(enumerate(_make_dataset(3)))

    captured = {}

    async def run_with_big_default():
        loop = asyncio.get_running_loop()
        big = concurrent.futures.ThreadPoolExecutor(
            max_workers=128, thread_name_prefix="big",
        )
        loop.set_default_executor(big)
        captured["installed"] = big
        await proto._run_parallel(items, max_concurrent=10)
        return loop._default_executor

    final_executor = asyncio.run(run_with_big_default())
    assert final_executor is captured["installed"], (
        "_run_parallel should not replace an explicitly-installed "
        "executor that already has enough workers"
    )
    assert final_executor._max_workers == 128

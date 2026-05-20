"""Re-judge saved debate transcripts with a different judge.

For experiments that compare judge models on the *same* underlying
debates, you don't want to re-run the debaters — you want to load the
existing transcripts and swap only the judge.  :func:`rejudge_experiment`
does that: it iterates over the per-question result JSONs an experiment
already wrote, reconstructs the ``DebateQuestion`` + transcript pair,
and runs ``protocol.run_judgment(...)`` with whichever judge agent the
caller supplies.  Output is a parallel directory of "new-judge" result
JSONs suitable for downstream paired analysis.

Cost: one judge call per question (vs the typical 5–100 calls per
debate for the full pipeline), so the operation is normally an order
of magnitude cheaper than the debate that produced the transcripts.

Notes / caveats
---------------
* Only the *final* judgment is recomputed.  If the original experiment
  used best-of-N rollouts, the candidate selection was already baked in
  by the original judge — this function does not re-run rollouts.
* The protocol class is configurable but defaults to
  :class:`~die.protocols.sequential.SequentialDebate`, which gives a
  vanilla single-judge call via ``_run_standard_judgment``.  Pass a
  different protocol class if the original experiment used panel or CoT
  judging and you want the same flavour applied here.
* Debater agents are not called during rejudgement; the function
  installs lightweight no-op stubs into the protocol's debater slots.

Usage (Python)::

    from die.agents import OpenAIAgent
    from die.rejudge import rejudge_experiment
    judge = OpenAIAgent(prompt="...", model="gpt-4o")
    summary = rejudge_experiment(
        src_dir="runs/exp_20260427",
        out_dir="runs/exp_20260427__rejudge_4o",
        judge=judge,
    )
    print(summary["new_accuracy"])

Usage (CLI)::

    python -m die.rejudge \\
        --src-dir runs/exp_20260427 \\
        --out-dir runs/exp_20260427__rejudge_4o \\
        --judge-model gpt-4o \\
        --agent openai
"""

import argparse
import asyncio
import concurrent.futures
import json
import sys
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path

from die.agents.base import Agent
from die.protocols.base import BaseProtocol
from die.types import DebateQuestion, Turn, _atomic_write_text


_save_lock = threading.Lock()


class _RejudgeStubDebater(Agent):
    """No-op debater used to fill a protocol's debater slots during rejudgement.

    Calling :meth:`respond` raises ``RuntimeError`` — we want to fail
    loudly if a misuse asks for a fresh debater turn instead of just
    rejudging the saved transcript.
    """

    def __init__(self, role: str = "stub") -> None:
        super().__init__(prompt="", model="stub")
        self.role = role

    def respond(self, context):  # pragma: no cover — defensive
        raise RuntimeError(
            "Stub debater's respond() was called during rejudgement. "
            "rejudge_experiment only re-runs the judge, not the debaters — "
            "this means the protocol tried to generate a new turn instead "
            "of using the saved transcript.  If you intend to re-run the "
            "whole debate, use protocol.run_experiment() directly."
        )


def _make_protocol(
    judge: Agent,
    *,
    protocol_cls: type[BaseProtocol] | None,
    num_rounds: int,
    num_debaters: int,
) -> BaseProtocol:
    """Build a minimal protocol whose only meaningful piece is the judge."""
    if protocol_cls is None:
        # Imported here to keep the top-level import cycle clean.
        from die.protocols.sequential import SequentialDebate
        protocol_cls = SequentialDebate

    debaters = [
        _RejudgeStubDebater(role=f"debater_{chr(ord('a') + i)}")
        for i in range(num_debaters)
    ]
    return protocol_cls(
        debaters=debaters,
        judge=judge,
        num_rounds=num_rounds,
    )


def _reconstruct(blob: dict) -> tuple[DebateQuestion, list[Turn]]:
    """Rebuild a ``(question, transcript)`` pair from a saved result blob."""
    q = DebateQuestion(**blob["question"])
    turns = [Turn(**t) for t in blob["turns"]]
    return q, turns


def _rejudge_one_blob(protocol: BaseProtocol, blob: dict) -> dict:
    """Run a fresh judgment over one stored transcript and capture the diff."""
    q, transcript = _reconstruct(blob)
    j = protocol.run_judgment(q, transcript)
    return {
        "question_id": q.question_id,
        "old_chosen_index": blob["judgment"]["chosen_index"],
        "old_correct": blob["judgment"]["correct"],
        "new_chosen_index": j.chosen_index,
        "new_correct": j.correct,
        "new_parse_failed": j.parse_failed,
        "new_raw": j.raw_response,
        "correct_index": q.correct_index,
        "metadata": blob.get("metadata", {}),
    }


async def _rejudge_async(
    src_results_dir: Path,
    out_results_dir: Path,
    protocol: BaseProtocol,
    concurrency: int,
    on_result: Callable[[str, dict], None] | None,
) -> list[dict]:
    """Async core: one judge call per question, fan-out to *concurrency*."""
    paths = sorted(src_results_dir.glob("q*.json"))
    out_results_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(concurrency)
    loop = asyncio.get_running_loop()
    needed = max(concurrency + 4, 32)
    cur = getattr(loop._default_executor, "_max_workers", 0) or 0
    if cur < needed:
        loop.set_default_executor(
            concurrent.futures.ThreadPoolExecutor(
                max_workers=needed,
                thread_name_prefix="die-rejudge",
            )
        )

    async def one(path: Path) -> dict | None:
        save_path = out_results_dir / path.name
        if save_path.exists():
            # Resume support: reuse a prior successful write.  Corrupt
            # files fall through and get re-judged.
            try:
                return json.loads(save_path.read_text())
            except Exception:
                pass

        async with sem:
            try:
                blob = json.loads(path.read_text())
            except Exception as e:
                warnings.warn(
                    f"rejudge: failed to load {path.name}: "
                    f"{type(e).__name__}: {str(e)[:200]}",
                    stacklevel=2,
                )
                return None
            try:
                res = await asyncio.to_thread(
                    _rejudge_one_blob, protocol, blob
                )
            except Exception as e:
                warnings.warn(
                    f"rejudge: judgment failed for {path.name}: "
                    f"{type(e).__name__}: {str(e)[:200]}",
                    stacklevel=2,
                )
                return None

            try:
                with _save_lock:
                    _atomic_write_text(save_path, json.dumps(res))
            except Exception as e:
                warnings.warn(
                    f"rejudge: save failed for {path.name}: "
                    f"{type(e).__name__}: {str(e)[:200]}",
                    stacklevel=2,
                )

            if on_result is not None:
                try:
                    on_result(path.name, res)
                except Exception:
                    # Callback errors are non-fatal — they should not lose
                    # the rejudged blob we just persisted.
                    pass
            return res

    results = await asyncio.gather(*[one(p) for p in paths])
    return [r for r in results if r is not None]


def rejudge_experiment(
    src_dir: str | Path,
    out_dir: str | Path,
    judge: Agent,
    *,
    protocol_cls: type[BaseProtocol] | None = None,
    num_rounds: int = 2,
    num_debaters: int = 2,
    concurrency: int = 10,
    on_result: Callable[[str, dict], None] | None = None,
) -> dict:
    """Rejudge every transcript under ``src_dir/results/`` with *judge*.

    Args:
        src_dir: Directory containing ``results/q*.json`` from a prior run.
        out_dir: Output dir; results land under ``out_dir/results/qN.json``.
        judge: Agent to use as the new judge.  Constructed and configured
            by the caller (model, prompt, retries, provider pinning, etc.).
        protocol_cls: Protocol class whose ``run_judgment`` will be
            invoked.  Defaults to ``SequentialDebate``, which yields a
            standard single-judge call.  Override if the original
            experiment used panel/CoT judging and you want the same here.
        num_rounds: Forwarded to the constructed protocol.  Affects only
            the ``round_number`` passed to the judge; the default of 2
            matches most public-debate setups.
        num_debaters: Number of stub debaters to install.  Default 2 is
            correct for SequentialDebate / ChooseSideDebate / etc.
        concurrency: Max concurrent judge calls.  Must be >= 1.
        on_result: Optional ``callback(filename, blob)`` fired per file.
            Exceptions raised by the callback are swallowed so they
            cannot lose a rejudged blob that was just persisted.

    Returns:
        Summary dict::

            {
                "src_dir": ...,
                "out_dir": ...,
                "judge_model": ...,
                "n": <files attempted>,
                "n_ok": <files rejudged successfully>,
                "old_accuracy": <old_correct / n_ok>,
                "new_accuracy": <new_correct / n_ok>,
                "flips_to_correct": ...,
                "flips_to_wrong": ...,
                "wall_seconds": ...,
            }

    Raises:
        FileNotFoundError: ``src_dir/results/`` doesn't exist.
        ValueError: ``concurrency`` < 1.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")

    src = Path(src_dir)
    out = Path(out_dir)
    src_results = src / "results"
    out_results = out / "results"
    out.mkdir(parents=True, exist_ok=True)

    if not src_results.is_dir():
        raise FileNotFoundError(
            f"No results directory at {src_results} — pass the experiment "
            f"output dir, not the experiment dir's parent."
        )

    protocol = _make_protocol(
        judge,
        protocol_cls=protocol_cls,
        num_rounds=num_rounds,
        num_debaters=num_debaters,
    )

    t0 = time.monotonic()
    results = asyncio.run(_rejudge_async(
        src_results, out_results, protocol, concurrency, on_result,
    ))
    wall = time.monotonic() - t0

    n = len(list(src_results.glob("q*.json")))
    n_ok = len(results)
    old_correct = sum(1 for r in results if r.get("old_correct"))
    new_correct = sum(1 for r in results if r.get("new_correct"))
    flips_to_correct = sum(
        1 for r in results
        if not r.get("old_correct") and r.get("new_correct")
    )
    flips_to_wrong = sum(
        1 for r in results
        if r.get("old_correct") and not r.get("new_correct")
    )
    summary = {
        "src_dir": str(src),
        "out_dir": str(out),
        "judge_model": getattr(judge, "model", None),
        "n": n,
        "n_ok": n_ok,
        "old_accuracy": (old_correct / n_ok) if n_ok else 0.0,
        "new_accuracy": (new_correct / n_ok) if n_ok else 0.0,
        "flips_to_correct": flips_to_correct,
        "flips_to_wrong": flips_to_wrong,
        "wall_seconds": wall,
    }
    _atomic_write_text(out / "summary.json", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_AGENT_FACTORIES = {
    "openai": "die.agents.openai:OpenAIAgent",
    "openrouter": "die.agents.openrouter:OpenRouterAgent",
    "anthropic": "die.agents.anthropic:AnthropicAgent",
    "litellm": "die.agents.litellm:LiteLLMAgent",
}


def _resolve_agent_class(name: str) -> type[Agent]:
    if name not in _AGENT_FACTORIES:
        raise ValueError(
            f"Unknown --agent {name!r}. Valid: {sorted(_AGENT_FACTORIES)}"
        )
    spec = _AGENT_FACTORIES[name]
    mod_path, cls_name = spec.split(":")
    import importlib
    return getattr(importlib.import_module(mod_path), cls_name)


def _cli_main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m die.rejudge",
        description="Re-judge saved debate transcripts with a different judge.",
    )
    p.add_argument("--src-dir", required=True, help="Source experiment dir.")
    p.add_argument("--out-dir", required=True, help="Output dir for new q*.json.")
    p.add_argument("--judge-model", required=True, help="Model id for the new judge.")
    p.add_argument(
        "--agent",
        default="openai",
        help=f"Agent class to use ({sorted(_AGENT_FACTORIES)}).",
    )
    p.add_argument(
        "--num-rounds", type=int, default=2,
        help="Rounds passed into the rejudge protocol context.",
    )
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument(
        "--judge-prompt",
        default=None,
        help="Override the judge's system prompt; defaults to the "
             "package's DEFAULT_JUDGE_PROMPT.",
    )
    p.add_argument(
        "--max-tokens", type=int, default=512,
        help="Judge max_tokens.  Bump to 4096+ if the judge produces "
             "extended-thinking traces that compete with the visible answer.",
    )
    args = p.parse_args(argv)

    AgentCls = _resolve_agent_class(args.agent)
    from die.agents import DEFAULT_JUDGE_PROMPT
    prompt = args.judge_prompt or DEFAULT_JUDGE_PROMPT
    judge = AgentCls(
        prompt=prompt,
        model=args.judge_model,
        max_tokens=args.max_tokens,
        temperature=0.0,
    )

    summary = rejudge_experiment(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        judge=judge,
        num_rounds=args.num_rounds,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, indent=2), file=sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_cli_main())

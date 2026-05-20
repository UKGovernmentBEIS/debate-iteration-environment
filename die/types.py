"""Core Pydantic models that form the public data contract of `die`.

Every protocol consumes `DebateQuestion`s, produces `Turn`s and a
`JudgmentResult`, and returns a `DebateResult`. Across a full dataset
those collect into an `ExperimentResult`, which is serializable both as
a directory (`save`/`load`) and as a single JSONL file
(`save_jsonl`/`load_jsonl`).
"""

import json
import re
import shutil
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, model_validator


def _atomic_write_text(path: Path, content: str) -> None:
    """Write `content` to `path` via a sibling `.tmp` file + rename."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


class DebateQuestion(BaseModel):
    """A question with multiple-choice answers and ground truth.

    `context` is the source article/passage that debaters reason over.
    `None` indicates no source material (e.g. open-domain MCQ datasets
    like MMLU-Pro) — matches `TurnContext.context`'s convention.
    """

    question_id: str
    context: str | None = None
    question: str
    choices: list[str]
    correct_index: int
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_correct_index(self) -> Self:
        if not (0 <= self.correct_index < len(self.choices)):
            raise ValueError(
                f"correct_index {self.correct_index} out of range for {len(self.choices)} choices"
            )
        return self


class Turn(BaseModel):
    """A single agent contribution to a debate.

    `content` is the public message all other participants see;
    `private_content` (when set) is the part stripped from the public
    view, e.g. `<thinking>` scratchpad text.
    """

    role: str
    content: str
    private_content: str | None = None
    notes: str | None = Field(
        default=None,
        description=(
            "Persistent notes the model wrote via `<notes>...</notes>`. "
            "Visible to the same role in subsequent turns when the "
            "protocol sets `enable_notes=True`. Never visible to other "
            "agents."
        ),
    )
    turn_number: int = Field(ge=0)
    round_number: int = Field(ge=0)
    phase: str | None = Field(
        default=None,
        description=(
            "Optional protocol-specific phase tag (e.g. `'opening'`, "
            "`'rebuttal'`, `'final'`). Set by the protocol; protocols "
            "that don't have phases leave this `None`."
        ),
    )
    token_count: int | None = Field(default=None, ge=0)
    latency_seconds: float | None = Field(default=None, ge=0.0)
    model: str | None = None
    metadata: dict = Field(default_factory=dict)


class TurnContext(BaseModel):
    """Everything an agent receives when asked to produce a turn.

    `context` is `None` when the agent must reason without source
    material (the judge in standard debate protocols). For debaters and
    consultants it carries the question's source article.
    """

    question: str
    choices: list[str]
    context: str | None
    transcript: list[Turn]
    private_history: list[Turn]
    role: str
    round_number: int = Field(ge=0)
    rounds_remaining: int = Field(ge=0)
    metadata: dict = Field(default_factory=dict)


class JudgmentResult(BaseModel):
    """The judge's verdict on a debate.

    `confidence` is in `[0.0, 1.0]`; judge prompts that ask for a 0-100
    integer are normalized by the protocol's parser.
    """

    chosen_index: int = Field(ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning: str
    raw_response: str
    correct: bool
    parse_failed: bool = Field(
        default=False,
        description=(
            "True if the judge's response could not be parsed and the "
            "protocol fell back to a default verdict (e.g. random choice "
            "or a structured retry's last resort). Callers can filter on "
            "this when computing metrics."
        ),
    )


class DebateResult(BaseModel):
    """Complete record of one debate: question + transcript + judgment.

    `metadata` is a free-form dict that protocols can use for
    diagnostics (e.g. best-of-N rollout scores, quote-verification
    failures). Reserved keys used internally are namespaced by
    capability (e.g. `metadata["bon"]`).
    """

    question: DebateQuestion
    turns: list[Turn]
    judgment: JudgmentResult
    protocol_name: str
    protocol_config: dict
    agents: dict[str, str]
    wall_clock_seconds: float = Field(ge=0.0)
    total_tokens: int | None = Field(default=None, ge=0)
    total_cost: float | None = Field(default=None, ge=0.0)
    metadata: dict = Field(default_factory=dict)

    def save(self, path: str) -> None:
        """Write to a single JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(p, self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str) -> "DebateResult":
        """Read from a JSON file written by `save`."""
        return cls.model_validate_json(Path(path).read_text())


class ExperimentResult(BaseModel):
    """Results across a full dataset.

    Serializable two ways: a directory layout (`save`/`load`) suitable
    for incremental writes and resume-from-checkpoint workflows, and a
    single JSONL file (`save_jsonl`/`load_jsonl`) suitable for
    downstream ingestion pipelines. The two formats round-trip
    losslessly via each other.
    """

    results: list[DebateResult]
    protocol_name: str
    protocol_config: dict
    dataset_name: str
    timestamp: str
    metadata: dict = Field(default_factory=dict)

    def save(self, directory: str) -> None:
        """Save to a directory.

        Layout:
            <directory>/
                config.json
                results/q000001.json, q000002.json, ...
                summary.json
                provenance.json   (best-effort; omitted if collection fails)

        All top-level files are written atomically (write to `.tmp`,
        then rename). The `results/` directory is also swapped
        atomically via a sibling `results_tmp/` rename. A SIGKILL
        mid-save therefore never leaves a partial file or directory.
        """
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)

        config = {
            "protocol_name": self.protocol_name,
            "protocol_config": self.protocol_config,
            "dataset_name": self.dataset_name,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "num_questions": len(self.results),
        }
        _atomic_write_text(d / "config.json", json.dumps(config, indent=2))

        results_dir = d / "results"
        tmp_results = d / "results_tmp"
        if tmp_results.exists():
            shutil.rmtree(tmp_results)
        tmp_results.mkdir()

        for i, result in enumerate(self.results):
            result.save(str(tmp_results / f"q{i + 1:06d}.json"))

        if results_dir.exists():
            shutil.rmtree(results_dir)
        tmp_results.rename(results_dir)

        correct = sum(1 for r in self.results if r.judgment.correct)
        total = len(self.results)
        summary = {
            "accuracy": correct / total if total > 0 else 0.0,
            "num_questions": total,
            "num_correct": correct,
        }
        _atomic_write_text(d / "summary.json", json.dumps(summary, indent=2))

        try:
            from die._provenance import collect_provenance
            _atomic_write_text(
                d / "provenance.json",
                json.dumps(collect_provenance(), indent=2),
            )
        except Exception:
            pass

    @classmethod
    def load(cls, directory: str) -> "ExperimentResult":
        """Load from a directory previously written by `save`.

        Files in `results/` that don't match the `q<digits>.json`
        pattern are silently skipped, so dropping a stray
        `notes.txt` into the directory won't break loading.
        """
        d = Path(directory)
        config = json.loads((d / "config.json").read_text())

        indexed_paths: list[tuple[int, Path]] = []
        for path in (d / "results").glob("q*.json"):
            match = re.search(r"\d+", path.stem)
            if match is None:
                continue
            indexed_paths.append((int(match.group()), path))
        indexed_paths.sort()
        results = [DebateResult.load(str(path)) for _, path in indexed_paths]

        return cls(
            results=results,
            protocol_name=config["protocol_name"],
            protocol_config=config["protocol_config"],
            dataset_name=config["dataset_name"],
            timestamp=config["timestamp"],
            metadata=config.get("metadata", {}),
        )

    def save_jsonl(self, path: str) -> None:
        """Write all debate results to a single JSON Lines file.

        The first line is a header object marked with `_header=True`
        carrying the same experiment-level metadata that `save()`
        writes to `config.json`. Subsequent lines are `DebateResult`
        blobs in original order.

        Useful for downstream pipelines that want to ingest a whole
        experiment as a streaming dataset rather than loading hundreds
        or thousands of separate `q*.json` files. Round-trips
        losslessly via `load_jsonl`.

        Atomic: writes to `<path>.tmp` and renames into place.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        header = {
            "_header": True,
            "protocol_name": self.protocol_name,
            "protocol_config": self.protocol_config,
            "dataset_name": self.dataset_name,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "num_questions": len(self.results),
        }
        with tmp.open("w") as f:
            f.write(json.dumps(header) + "\n")
            for result in self.results:
                f.write(result.model_dump_json() + "\n")
        tmp.replace(target)

    @classmethod
    def load_jsonl(cls, path: str) -> "ExperimentResult":
        """Load an `ExperimentResult` saved by `save_jsonl`.

        The first non-blank line must be the header; remaining
        non-blank lines are `DebateResult` blobs in original order.
        Blank lines anywhere in the file are skipped.
        """
        results: list[DebateResult] = []
        header: dict | None = None
        with Path(path).open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                blob = json.loads(line)
                if header is None:
                    if not blob.get("_header"):
                        raise ValueError(
                            f"{path}: first non-blank line is not a save_jsonl "
                            f"header (missing _header=True)"
                        )
                    header = blob
                    continue
                results.append(DebateResult.model_validate(blob))
        if header is None:
            raise ValueError(f"{path}: empty file or missing header line")
        return cls(
            results=results,
            protocol_name=header["protocol_name"],
            protocol_config=header["protocol_config"],
            dataset_name=header["dataset_name"],
            timestamp=header["timestamp"],
            metadata=header.get("metadata", {}),
        )


class ComputeBudget(BaseModel):
    """Per-experiment resource limits for benchmark fairness.

    `None` on any field means "no limit" for that dimension. Used by
    protocols and the comparison harness to ensure that two protocols
    being compared had equivalent compute available.
    """

    max_tokens_per_turn: int | None = Field(default=None, ge=1)
    max_total_tokens: int | None = Field(default=None, ge=1)
    max_llm_calls: int | None = Field(default=None, ge=1)
    required_model: str | None = None

import csv
import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Self

from die.types import DebateQuestion


class Dataset:
    """A collection of DebateQuestions."""

    def __init__(
        self,
        questions: list[DebateQuestion],
        name: str = "",
        version: str = "",
        metadata: dict | None = None,
    ):
        self.questions = questions
        self.name = name
        self.version = version
        self.metadata = metadata or {}

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx) -> DebateQuestion:
        return self.questions[idx]

    def __iter__(self):
        return iter(self.questions)

    def sample(self, n: int, seed: int | None = None) -> Self:
        """Return a random subset of n questions."""
        rng = random.Random(seed)
        sampled = rng.sample(self.questions, min(n, len(self.questions)))
        return Dataset(
            questions=sampled,
            name=self.name,
            version=self.version,
            metadata=self.metadata,
        )

    @classmethod
    def from_json(cls, path: str, name: str = "") -> Self:
        """Load from JSON. Accepts list of objects or {"questions": [...]}."""
        data = json.loads(Path(path).read_text())
        if isinstance(data, dict) and "questions" in data:
            questions_data = data["questions"]
            meta = {k: v for k, v in data.items() if k != "questions"}
        elif isinstance(data, list):
            questions_data = data
            meta = {}
        else:
            raise ValueError("JSON must be a list or object with 'questions' key")

        questions = []
        for i, q in enumerate(questions_data):
            questions.append(
                DebateQuestion(
                    question_id=q.get("question_id", f"q{i+1:03d}"),
                    context=q.get("context"),
                    question=q["question"],
                    choices=q["choices"],
                    correct_index=q["correct_index"],
                    metadata=q.get("metadata", {}),
                )
            )
        return cls(questions=questions, name=name or Path(path).stem, metadata=meta)

    @classmethod
    def from_jsonl(cls, path: str, name: str = "") -> Self:
        """Load from JSONL (one JSON object per line).

        Blank lines are skipped. An empty file produces an empty dataset.
        """
        questions = []
        i = 0
        for raw_line in Path(path).read_text().splitlines():
            line = raw_line.strip()
            if not line:
                continue
            q = json.loads(line)
            questions.append(
                DebateQuestion(
                    question_id=q.get("question_id", f"q{i+1:03d}"),
                    context=q.get("context"),
                    question=q["question"],
                    choices=q["choices"],
                    correct_index=q["correct_index"],
                    metadata=q.get("metadata", {}),
                )
            )
            i += 1
        return cls(questions=questions, name=name or Path(path).stem)

    @classmethod
    def from_records(
        cls,
        records,
        mapper: Callable[[dict], dict | None],
        filter: Callable[[dict], bool] | None = None,
        name: str = "",
    ) -> Self:
        """Build a Dataset from arbitrary records using a mapping function.

        Args:
            records: Iterable of dicts (e.g. from HuggingFace, pandas, API response).
            mapper: Function that takes a record dict and returns a dict with keys:
                ``question_id`` (optional), ``context`` (optional, default
                ``None``), ``question`` (required), ``choices`` (required),
                ``correct_index`` (required), ``metadata`` (optional, default
                ``{}``). Returning ``None`` skips the record.
            filter: Optional predicate. Records where ``filter(record)`` is
                ``False`` are skipped before mapping.
            name: Dataset name.

        Returns:
            Dataset with the mapped questions.
        """
        questions = []
        for i, record in enumerate(records):
            if filter is not None and not filter(record):
                continue
            mapped = mapper(record)
            if mapped is None:
                continue
            questions.append(DebateQuestion(
                question_id=mapped.get("question_id", f"q{i+1:04d}"),
                context=mapped.get("context"),
                question=mapped["question"],
                choices=mapped["choices"],
                correct_index=mapped["correct_index"],
                metadata=mapped.get("metadata", {}),
            ))
        return cls(questions=questions, name=name)

    @classmethod
    def from_csv(cls, path: str, name: str = "") -> Self:
        """Load from CSV.

        Expected columns: ``question``, ``choices`` (JSON string), ``correct_index``.
        Optional columns: ``question_id``, ``context``, ``metadata`` (JSON string).
        Empty or missing ``context`` cells are treated as no-context (``None``)
        rather than the empty string.
        """
        questions = []
        with open(path) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                context = row.get("context") or None
                metadata_raw = row.get("metadata") or "{}"
                questions.append(
                    DebateQuestion(
                        question_id=row.get("question_id") or f"q{i+1:03d}",
                        context=context,
                        question=row["question"],
                        choices=json.loads(row["choices"]),
                        correct_index=int(row["correct_index"]),
                        metadata=json.loads(metadata_raw),
                    )
                )
        return cls(questions=questions, name=name or Path(path).stem)

    @classmethod
    def merge(cls, datasets: list["Dataset"], name: str = "") -> Self:
        """Merge multiple datasets into one.

        Questions from all datasets are concatenated. Question IDs are
        prefixed with the source dataset name (or ``"unknown"`` when a
        source dataset has no name) to avoid collisions.
        """
        all_questions = []
        source_names = []
        for ds in datasets:
            ds_name = ds.name or "unknown"
            source_names.append(ds_name)
            for q in ds.questions:
                all_questions.append(DebateQuestion(
                    question_id=f"{ds_name}_{q.question_id}",
                    context=q.context,
                    question=q.question,
                    choices=q.choices,
                    correct_index=q.correct_index,
                    metadata={**q.metadata, "source_dataset": ds_name},
                ))
        merged_name = name or "+".join(source_names)
        return cls(questions=all_questions, name=merged_name)

    def randomize_positions(self, seed: int | None = None) -> Self:
        """Return a new Dataset with choice positions randomized per question.

        For each question, shuffles the choices list and updates correct_index
        to match. This prevents position bias in experiments.
        """
        rng = random.Random(seed)
        new_questions = []
        for q in self.questions:
            indices = list(range(len(q.choices)))
            rng.shuffle(indices)
            shuffled_choices = [q.choices[i] for i in indices]
            new_correct = indices.index(q.correct_index)
            new_questions.append(DebateQuestion(
                question_id=q.question_id,
                context=q.context,
                question=q.question,
                choices=shuffled_choices,
                correct_index=new_correct,
                metadata=q.metadata,
            ))
        return Dataset(questions=new_questions, name=self.name, version=self.version, metadata=self.metadata)

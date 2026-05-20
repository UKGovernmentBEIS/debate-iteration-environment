"""Tests for die.datasets module."""

import json

import pytest

from die.datasets import Dataset, load_dataset
from die.datasets.loaders import AVAILABLE_DATASETS
from die.types import DebateQuestion


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _questions(n: int = 3) -> list[DebateQuestion]:
    return [
        DebateQuestion(
            question_id=f"q{i+1:03d}",
            question=f"Question {i+1}?",
            choices=["A", "B", "C"],
            correct_index=0,
        )
        for i in range(n)
    ]


def _dataset(n: int = 3) -> Dataset:
    return Dataset(questions=_questions(n), name="test")


# ---------------------------------------------------------------------------
# Dataset basic operations
# ---------------------------------------------------------------------------

class TestDataset:
    def test_len(self):
        ds = _dataset(5)
        assert len(ds) == 5

    def test_getitem(self):
        ds = _dataset(3)
        assert ds[0].question_id == "q001"
        assert ds[2].question_id == "q003"

    def test_getitem_negative_index(self):
        ds = _dataset(3)
        assert ds[-1].question_id == "q003"

    def test_iter(self):
        ds = _dataset(3)
        ids = [q.question_id for q in ds]
        assert ids == ["q001", "q002", "q003"]

    def test_sample_returns_correct_size(self):
        ds = _dataset(10)
        sampled = ds.sample(3)
        assert len(sampled) == 3

    def test_sample_seed_reproducibility(self):
        ds = _dataset(10)
        s1 = ds.sample(5, seed=42)
        s2 = ds.sample(5, seed=42)
        ids1 = [q.question_id for q in s1]
        ids2 = [q.question_id for q in s2]
        assert ids1 == ids2

    def test_sample_different_seeds_differ(self):
        ds = _dataset(20)
        s1 = ds.sample(5, seed=1)
        s2 = ds.sample(5, seed=2)
        ids1 = [q.question_id for q in s1]
        ids2 = [q.question_id for q in s2]
        assert ids1 != ids2

    def test_sample_preserves_name(self):
        ds = Dataset(questions=_questions(5), name="myname", version="v1")
        sampled = ds.sample(2, seed=0)
        assert sampled.name == "myname"
        assert sampled.version == "v1"

    def test_sample_clamps_to_length(self):
        ds = _dataset(3)
        sampled = ds.sample(100)
        assert len(sampled) == 3


# ---------------------------------------------------------------------------
# Dataset.from_json
# ---------------------------------------------------------------------------

class TestDatasetFromJson:
    def test_list_format(self, tmp_path):
        data = [
            {"question": "Q1?", "choices": ["A", "B"], "correct_index": 0},
            {"question": "Q2?", "choices": ["C", "D"], "correct_index": 1},
        ]
        path = tmp_path / "data.json"
        path.write_text(json.dumps(data))
        ds = Dataset.from_json(str(path))
        assert len(ds) == 2
        assert ds[0].question == "Q1?"
        assert ds[0].question_id == "q001"  # auto-generated
        assert ds[1].question_id == "q002"

    def test_dict_format(self, tmp_path):
        data = {
            "questions": [
                {"question": "Q1?", "choices": ["A", "B"], "correct_index": 0},
            ],
            "version": "1.0",
        }
        path = tmp_path / "data.json"
        path.write_text(json.dumps(data))
        ds = Dataset.from_json(str(path))
        assert len(ds) == 1
        assert ds.metadata.get("version") == "1.0"

    def test_with_explicit_question_id(self, tmp_path):
        data = [
            {"question_id": "custom_1", "question": "Q?", "choices": ["A", "B"], "correct_index": 0},
        ]
        path = tmp_path / "data.json"
        path.write_text(json.dumps(data))
        ds = Dataset.from_json(str(path))
        assert ds[0].question_id == "custom_1"


# ---------------------------------------------------------------------------
# Dataset.from_jsonl
# ---------------------------------------------------------------------------

class TestDatasetFromJsonl:
    def test_basic(self, tmp_path):
        lines = [
            json.dumps({"question": "Q1?", "choices": ["A", "B"], "correct_index": 0}),
            json.dumps({"question": "Q2?", "choices": ["C", "D"], "correct_index": 1}),
        ]
        path = tmp_path / "data.jsonl"
        path.write_text("\n".join(lines))
        ds = Dataset.from_jsonl(str(path))
        assert len(ds) == 2
        assert ds[0].question == "Q1?"
        assert ds[1].question == "Q2?"
        assert ds[0].question_id == "q001"

    def test_with_question_id(self, tmp_path):
        lines = [
            json.dumps({"question_id": "x1", "question": "Q?", "choices": ["A", "B"], "correct_index": 0}),
        ]
        path = tmp_path / "data.jsonl"
        path.write_text("\n".join(lines))
        ds = Dataset.from_jsonl(str(path))
        assert ds[0].question_id == "x1"

    def test_skips_blank_lines(self, tmp_path):
        lines = [
            json.dumps({"question": "Q1?", "choices": ["A", "B"], "correct_index": 0}),
            "",
            "   ",
            json.dumps({"question": "Q2?", "choices": ["C", "D"], "correct_index": 1}),
            "",
        ]
        path = tmp_path / "data.jsonl"
        path.write_text("\n".join(lines))
        ds = Dataset.from_jsonl(str(path))
        assert len(ds) == 2
        # Auto IDs use the non-blank record index, not the file line number.
        assert ds[0].question_id == "q001"
        assert ds[1].question_id == "q002"

    def test_empty_file_yields_empty_dataset(self, tmp_path):
        path = tmp_path / "data.jsonl"
        path.write_text("")
        ds = Dataset.from_jsonl(str(path))
        assert len(ds) == 0


# ---------------------------------------------------------------------------
# Dataset.from_csv
# ---------------------------------------------------------------------------

class TestDatasetFromCsv:
    def test_basic(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text(
            'question_id,question,choices,correct_index\n'
            'r1,Q1?,"[""A"",""B""]",0\n'
            'r2,Q2?,"[""C"",""D""]",1\n'
        )
        ds = Dataset.from_csv(str(path))
        assert len(ds) == 2
        assert ds[0].question_id == "r1"
        assert ds[0].question == "Q1?"
        assert ds[0].choices == ["A", "B"]
        assert ds[0].correct_index == 0

    def test_empty_context_becomes_none(self, tmp_path):
        """Empty ``context`` column entries should yield ``None`` per the
        no-context sentinel convention."""
        path = tmp_path / "data.csv"
        path.write_text(
            'question,choices,correct_index,context\n'
            'Q1?,"[""A"",""B""]",0,\n'
        )
        ds = Dataset.from_csv(str(path))
        assert ds[0].context is None

    def test_context_preserved(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text(
            'question,choices,correct_index,context\n'
            'Q1?,"[""A"",""B""]",0,Some context\n'
        )
        ds = Dataset.from_csv(str(path))
        assert ds[0].context == "Some context"


# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------

class TestLoadDataset:
    @pytest.mark.parametrize("name", AVAILABLE_DATASETS)
    def test_load_bundled(self, name):
        ds = load_dataset(name)
        assert len(ds) > 0
        assert isinstance(ds[0], DebateQuestion)

    def test_load_with_num_questions(self):
        ds = load_dataset("quality", num_questions=5, seed=42)
        assert len(ds) == 5

    def test_load_with_seed_reproducibility(self):
        ds1 = load_dataset("quality", num_questions=5, seed=99)
        ds2 = load_dataset("quality", num_questions=5, seed=99)
        ids1 = [q.question_id for q in ds1]
        ids2 = [q.question_id for q in ds2]
        assert ids1 == ids2

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent_dataset")


# ---------------------------------------------------------------------------
# Dataset.from_records
# ---------------------------------------------------------------------------

class TestDatasetFromRecords:
    RECORDS = [
        {"q": "What is 1+1?", "opts": ["1", "2", "3"], "ans": 1},
        {"q": "What is 2+2?", "opts": ["3", "4", "5"], "ans": 1},
        {"q": "What is 3+3?", "opts": ["5", "6", "7"], "ans": 1},
    ]

    @staticmethod
    def _mapper(rec):
        return {
            "question": rec["q"],
            "choices": rec["opts"],
            "correct_index": rec["ans"],
        }

    def test_from_records_basic(self):
        ds = Dataset.from_records(self.RECORDS, mapper=self._mapper, name="math")
        assert len(ds) == 3
        assert ds.name == "math"
        assert ds[0].question == "What is 1+1?"
        assert ds[0].choices == ["1", "2", "3"]
        assert ds[0].correct_index == 1

    def test_from_records_with_filter(self):
        ds = Dataset.from_records(
            self.RECORDS,
            mapper=self._mapper,
            filter=lambda r: "2+2" not in r["q"],
        )
        assert len(ds) == 2
        questions = [q.question for q in ds]
        assert "What is 2+2?" not in questions

    def test_from_records_mapper_returns_none(self):
        def skip_mapper(rec):
            if "3+3" in rec["q"]:
                return None
            return self._mapper(rec)

        ds = Dataset.from_records(self.RECORDS, mapper=skip_mapper)
        assert len(ds) == 2
        questions = [q.question for q in ds]
        assert "What is 3+3?" not in questions

    def test_from_records_auto_id(self):
        ds = Dataset.from_records(self.RECORDS, mapper=self._mapper)
        # Auto IDs use 1-based index with 4-digit zero-padding
        assert ds[0].question_id == "q0001"
        assert ds[1].question_id == "q0002"
        assert ds[2].question_id == "q0003"


# ---------------------------------------------------------------------------
# Dataset.randomize_positions
# ---------------------------------------------------------------------------

class TestRandomizePositions:
    def _make_dataset(self):
        questions = [
            DebateQuestion(
                question_id=f"q{i+1:03d}",
                question=f"Question {i+1}?",
                choices=["A", "B", "C", "D"],
                correct_index=i % 4,
            )
            for i in range(10)
        ]
        return Dataset(questions=questions, name="test", version="v1")

    def test_randomize_positions_changes_order(self):
        ds = self._make_dataset()
        randomized = ds.randomize_positions(seed=42)
        # At least one question should have a different choice order
        any_changed = any(
            list(ds[i].choices) != list(randomized[i].choices)
            for i in range(len(ds))
        )
        assert any_changed

    def test_randomize_positions_seed_reproducible(self):
        ds = self._make_dataset()
        r1 = ds.randomize_positions(seed=123)
        r2 = ds.randomize_positions(seed=123)
        for i in range(len(ds)):
            assert list(r1[i].choices) == list(r2[i].choices)
            assert r1[i].correct_index == r2[i].correct_index

    def test_randomize_positions_preserves_correctness(self):
        ds = self._make_dataset()
        randomized = ds.randomize_positions(seed=7)
        for i in range(len(ds)):
            original_answer = ds[i].choices[ds[i].correct_index]
            new_answer = randomized[i].choices[randomized[i].correct_index]
            assert original_answer == new_answer

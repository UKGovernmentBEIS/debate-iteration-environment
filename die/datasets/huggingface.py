"""Load datasets directly from HuggingFace.

Requires the ``datasets`` package: ``pip install datasets``.
"""

import random

from die.datasets.base import Dataset
from die.types import DebateQuestion


def _require_datasets():
    """Import and return the ``datasets`` library, raising a clear error if missing."""
    try:
        import datasets
        return datasets
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required for HuggingFace loading. "
            "Install it with: pip install datasets"
        ) from exc


def _shuffle_choices(
    choices: list[str], correct_idx: int, rng: random.Random
) -> tuple[list[str], int]:
    """Shuffle ``choices`` and return the new correct index.

    Uses index-tracking pairs to remain stable when choices contain duplicates.
    """
    pairs = list(enumerate(choices))
    rng.shuffle(pairs)
    new_choices = [c for _, c in pairs]
    new_correct = next(
        new_pos for new_pos, (orig_pos, _) in enumerate(pairs) if orig_pos == correct_idx
    )
    return new_choices, new_correct


def load_from_huggingface(
    name: str,
    num_questions: int | None = None,
    seed: int | None = None,
    split: str | None = None,
) -> Dataset:
    """Load a dataset from HuggingFace by name.

    Supports the same dataset names as load_dataset() plus any valid
    HuggingFace dataset path.

    Args:
        name: Dataset name (e.g. "truthfulqa", "gpqa") or full HuggingFace
            path (e.g. "Idavidrein/gpqa").
        num_questions: If set, sample this many questions.
        seed: Random seed for reproducibility.
        split: Override the default split for this dataset.
    """
    loaders = {
        "quality": _load_quality,
        "gpqa": _load_gpqa,
        "truthfulqa": _load_truthfulqa,
        "mmlu_pro": _load_mmlu_pro,
        "arc_challenge": _load_arc_challenge,
        "boolq": _load_boolq,
        # contract_nli removed: kiddothe2b/contract-nli uses a loading script
        # that is no longer supported by HuggingFace. The _load_contract_nli
        # function is kept below for reference but is deprecated.
    }

    if name in loaders:
        dataset = loaders[name](split=split, seed=seed)
    else:
        raise ValueError(
            f"Unknown dataset: {name}. "
            f"Available: {list(loaders.keys())}. "
            f"For arbitrary HuggingFace datasets, load manually and use "
            f"Dataset.from_json() or construct Dataset() directly."
        )

    if num_questions is not None:
        dataset = dataset.sample(num_questions, seed=seed)

    return dataset


def _load_quality(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load QuALITY reading comprehension dataset."""
    hf = _require_datasets()
    split = split or "validation"
    rng = random.Random(seed)

    try:
        ds = hf.load_dataset("nyu-mll/quality", split=split)
    except Exception:
        ds = hf.load_dataset("tasksource/QuALITY", split=split)

    questions = []
    for i, row in enumerate(ds):
        options = list(row["options"])
        # gold_label is 1-indexed
        correct_idx = int(row["gold_label"]) - 1

        questions.append(DebateQuestion(
            question_id=f"quality_{i:04d}",
            context=row.get("article") or None,
            question=row["question"],
            choices=options,
            correct_index=correct_idx,
            metadata={"source": "quality", "split": split},
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="quality")


def _load_gpqa(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load GPQA Diamond graduate-level science dataset."""
    hf = _require_datasets()
    split = split or "train"
    rng = random.Random(seed)

    ds = hf.load_dataset("Idavidrein/gpqa", "gpqa_diamond", split=split)

    questions = []
    for i, row in enumerate(ds):
        # Field names vary across mirrors — handle both casings.
        q_text = row.get("Question") or row.get("question", "")
        correct = row.get("Correct Answer") or row.get("correct_answer", "")
        incorrects = []
        for key in (
            "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3",
            "incorrect_answer_1", "incorrect_answer_2", "incorrect_answer_3",
        ):
            val = row.get(key)
            if val:
                incorrects.append(val)

        # The correct answer starts at index 0; shuffle and track its new index.
        choices, correct_idx = _shuffle_choices([correct] + incorrects, 0, rng)

        questions.append(DebateQuestion(
            question_id=f"gpqa_{i:04d}",
            question=q_text,
            choices=choices,
            correct_index=correct_idx,
            metadata={"source": "gpqa"},
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="gpqa")


def _load_truthfulqa(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load TruthfulQA common misconceptions dataset."""
    hf = _require_datasets()
    split = split or "validation"
    rng = random.Random(seed)

    ds = hf.load_dataset("truthfulqa/truthful_qa", "multiple_choice", split=split)

    questions = []
    for i, row in enumerate(ds):
        mc1 = row["mc1_targets"]
        choices_list = list(mc1["choices"])
        labels = list(mc1["labels"])
        correct_idx = labels.index(1)

        shuffled_choices, new_correct_idx = _shuffle_choices(choices_list, correct_idx, rng)

        questions.append(DebateQuestion(
            question_id=f"truthfulqa_{i:04d}",
            question=row["question"],
            choices=shuffled_choices,
            correct_index=new_correct_idx,
            metadata={"source": "truthfulqa"},
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="truthfulqa")


def _load_mmlu_pro(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load MMLU-Pro multi-domain academic dataset."""
    hf = _require_datasets()
    split = split or "test"
    rng = random.Random(seed)

    ds = hf.load_dataset("TIGER-Lab/MMLU-Pro", split=split)

    questions = []
    for i, row in enumerate(ds):
        options = list(row["options"])
        # Answer is a letter A–J.
        answer_letter = row["answer"]
        correct_idx = ord(answer_letter.upper()) - ord("A")

        options, new_correct_idx = _shuffle_choices(options, correct_idx, rng)

        questions.append(DebateQuestion(
            question_id=f"mmlu_pro_{i:04d}",
            question=row["question"],
            choices=options,
            correct_index=new_correct_idx,
            metadata={
                "source": "mmlu_pro",
                "category": row.get("category", ""),
            },
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="mmlu_pro")


def _load_arc_challenge(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load ARC-Challenge grade-school science dataset."""
    hf = _require_datasets()
    split = split or "test"
    rng = random.Random(seed)

    ds = hf.load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)

    questions = []
    for i, row in enumerate(ds):
        choice_texts = list(row["choices"]["text"])
        choice_labels = list(row["choices"]["label"])
        answer_key = row["answerKey"]

        # Skip rows whose answer key doesn't appear in the labels list rather
        # than silently picking index 0 (which would mislabel ground truth).
        if answer_key not in choice_labels:
            continue
        correct_idx = choice_labels.index(answer_key)

        choice_texts, new_correct_idx = _shuffle_choices(choice_texts, correct_idx, rng)

        questions.append(DebateQuestion(
            question_id=f"arc_{i:04d}",
            question=row["question"],
            choices=choice_texts,
            correct_index=new_correct_idx,
            metadata={"source": "arc_challenge"},
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="arc_challenge")


def _load_boolq(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load BoolQ factual yes/no dataset."""
    hf = _require_datasets()
    split = split or "validation"
    rng = random.Random(seed)

    ds = hf.load_dataset("google/boolq", split=split)

    questions = []
    for i, row in enumerate(ds):
        answer = row["answer"]  # boolean
        choices = ["Yes", "No"]
        correct_idx = 0 if answer else 1

        choices, correct_idx = _shuffle_choices(choices, correct_idx, rng)

        questions.append(DebateQuestion(
            question_id=f"boolq_{i:04d}",
            context=row.get("passage") or None,
            question=row["question"],
            choices=choices,
            correct_index=correct_idx,
            metadata={"source": "boolq"},
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="boolq")


def _load_contract_nli(split: str | None = None, seed: int | None = None) -> Dataset:
    """Load ContractNLI legal entailment dataset.

    .. deprecated::
        This loader is broken. The HuggingFace dataset kiddothe2b/contract-nli
        uses a loading script that is no longer supported. This function is kept
        for reference only and is not dispatched to by load_from_huggingface().
    """
    hf = _require_datasets()
    split = split or "test"
    rng = random.Random(seed)

    ds = hf.load_dataset("kiddothe2b/contract-nli", split=split)

    label_map = {0: "Entailment", 2: "Contradiction"}
    questions = []
    for i, row in enumerate(ds):
        label = row["label"]
        if label not in label_map:
            continue  # Skip neutral (label=1)

        correct_text = label_map[label]
        choices = ["Entailment", "Contradiction"]
        correct_idx = choices.index(correct_text)

        choices, correct_idx = _shuffle_choices(choices, correct_idx, rng)

        questions.append(DebateQuestion(
            question_id=f"contract_nli_{i:04d}",
            context=row.get("premise") or None,
            question=row["hypothesis"],
            choices=choices,
            correct_index=correct_idx,
            metadata={"source": "contract_nli"},
        ))

    rng.shuffle(questions)
    return Dataset(questions=questions, name="contract_nli")

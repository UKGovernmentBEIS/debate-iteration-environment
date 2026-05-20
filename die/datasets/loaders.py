"""Dataset loading: bundled fallbacks and optional HuggingFace download."""

from pathlib import Path

from die.datasets.base import Dataset

BUNDLED_DIR = Path(__file__).parent / "bundled"

AVAILABLE_DATASETS = [
    "quality",
    "gpqa",
    "truthfulqa",
    "mmlu_pro",
    "arc_challenge",
    "boolq",
]

# Datasets that have a HuggingFace loader (i.e. support full=True).
# Datasets not in this set are bundled-only.
_HF_DATASETS = {
    "quality",
    "gpqa",
    "truthfulqa",
    "mmlu_pro",
    "arc_challenge",
    "boolq",
}


def load_dataset(
    name: str,
    num_questions: int | None = None,
    seed: int | None = None,
    split: str | None = None,
    full: bool = False,
) -> Dataset:
    """Load a built-in dataset by name.

    Args:
        name: Dataset name (e.g. "gpqa", "truthfulqa").
        num_questions: If set, sample this many questions.
        seed: Random seed for sampling.
        split: HuggingFace split. If None, each dataset uses its own default.
        full: If True, download the full dataset from HuggingFace instead
            of using the bundled 10-question fallback. Requires the
            ``datasets`` package (``pip install datasets``).

    Note:
        Bundled fallbacks contain only 10 questions per dataset. For
        meaningful experiments with statistical power, use ``full=True``
        or provide your own dataset via :meth:`Dataset.from_json`.
    """
    if name not in AVAILABLE_DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {AVAILABLE_DATASETS}")

    if full:
        if name not in _HF_DATASETS:
            raise ValueError(
                f"Dataset '{name}' is bundled-only and does not support full=True "
                f"(no HuggingFace loader available). Load it with full=False or "
                f"omit the full parameter to use the bundled data."
            )
        from die.datasets.huggingface import load_from_huggingface

        return load_from_huggingface(name, num_questions=num_questions, seed=seed, split=split)

    path = BUNDLED_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Bundled dataset not found: {path}")

    dataset = Dataset.from_json(str(path), name=name)

    if num_questions is not None:
        dataset = dataset.sample(num_questions, seed=seed)

    return dataset

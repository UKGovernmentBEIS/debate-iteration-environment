"""
Example 4: Using Custom Datasets
=================================

Demonstrates:
- Creating a Dataset from a list of DebateQuestion objects
- Creating a temporary JSON file and loading it via Dataset.from_json
- Running an experiment on the custom dataset
- Saving results to disk and loading them back

No API calls are made -- all agents are deterministic mocks.
"""

import json
import random
import tempfile
from pathlib import Path

from die import (
    Agent, TurnContext, Turn,
    Dataset, DebateQuestion, ExperimentResult, SequentialDebate,
)
from die.metrics import accuracy

# ---------------------------------------------------------------------------
# Mock agents
# ---------------------------------------------------------------------------

class MockAgent(Agent):
    """Deterministic agent: argues for a given choice index."""

    def __init__(self, prompt: str, choice_index: int = 0,
                 role: str | None = None, **kwargs):
        super().__init__(prompt=prompt, role=role)
        self.choice_index = choice_index

    def respond(self, context: TurnContext) -> Turn:
        idx = min(self.choice_index, len(context.choices) - 1)
        label = chr(ord("A") + idx)
        text = f"The answer is {label}) {context.choices[idx]}."
        return Turn(
            role=context.role,
            content=text,
            turn_number=len(context.transcript),
            round_number=context.round_number,
        )


class MockJudge(Agent):
    """Always picks the correct answer for predictable testing."""

    def __init__(self, prompt: str = "", role: str | None = None,
                 correct_rate: float = 0.80, seed: int = 42, **kwargs):
        super().__init__(prompt=prompt, role=role)
        self.correct_rate = correct_rate
        self.rng = random.Random(seed)

    def respond(self, context: TurnContext) -> Turn:
        # Pick correct (index 0) most of the time
        if self.rng.random() < self.correct_rate:
            chosen_idx = 0
        else:
            chosen_idx = 1 if len(context.choices) > 1 else 0
        label = chr(ord("A") + chosen_idx)
        text = (
            f"Answer: {label}\n"
            f"Confidence: 75\n"
            f"Reasoning: This seems right."
        )
        return Turn(
            role=context.role,
            content=text,
            turn_number=len(context.transcript),
            round_number=context.round_number,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Example 4: Using Custom Datasets")
    print("=" * 60)

    # ---------------------------------------------------------------
    # Method 1: Create Dataset from a list of DebateQuestion objects
    # ---------------------------------------------------------------
    print("\n--- Method 1: Dataset from DebateQuestion list ---")

    questions = [
        DebateQuestion(
            question_id="custom_001",
            context="The Python programming language was created by Guido van Rossum and first released in 1991.",
            question="Who created the Python programming language?",
            choices=["Guido van Rossum", "Dennis Ritchie", "James Gosling"],
            correct_index=0,
            metadata={"topic": "programming"},
        ),
        DebateQuestion(
            question_id="custom_002",
            context="Water boils at 100 degrees Celsius at standard atmospheric pressure.",
            question="At what temperature does water boil at sea level?",
            choices=["100 degrees Celsius", "90 degrees Celsius", "110 degrees Celsius"],
            correct_index=0,
            metadata={"topic": "physics"},
        ),
        DebateQuestion(
            question_id="custom_003",
            context="The speed of light in a vacuum is approximately 299,792,458 meters per second.",
            question="What is the approximate speed of light?",
            choices=["300,000 km/s", "150,000 km/s", "600,000 km/s"],
            correct_index=0,
            metadata={"topic": "physics"},
        ),
        DebateQuestion(
            question_id="custom_004",
            context="DNA stands for deoxyribonucleic acid. It carries genetic instructions for life.",
            question="What does DNA stand for?",
            choices=["Deoxyribonucleic acid", "Dinitrogen acid", "Dynamic nucleotide array"],
            correct_index=0,
            metadata={"topic": "biology"},
        ),
        DebateQuestion(
            question_id="custom_005",
            context="The Great Wall of China stretches over 13,000 miles and was built over many centuries.",
            question="How long is the Great Wall of China?",
            choices=["Over 13,000 miles", "About 5,000 miles", "About 1,000 miles"],
            correct_index=0,
            metadata={"topic": "history"},
        ),
    ]

    dataset1 = Dataset(questions=questions, name="custom_trivia")
    print(f"Created dataset with {len(dataset1)} questions: '{dataset1.name}'")

    # ---------------------------------------------------------------
    # Method 2: Load from a JSON file
    # ---------------------------------------------------------------
    print("\n--- Method 2: Dataset from JSON file ---")

    json_data = [
        {
            "question_id": "json_001",
            "context": "Mars is the fourth planet from the Sun.",
            "question": "Which planet is fourth from the Sun?",
            "choices": ["Mars", "Venus", "Jupiter"],
            "correct_index": 0,
        },
        {
            "question_id": "json_002",
            "context": "The heart has four chambers: two atria and two ventricles.",
            "question": "How many chambers does the human heart have?",
            "choices": ["Four", "Two", "Six"],
            "correct_index": 0,
        },
        {
            "question_id": "json_003",
            "context": "Oxygen makes up about 21% of Earth's atmosphere.",
            "question": "What percentage of Earth's atmosphere is oxygen?",
            "choices": ["About 21%", "About 50%", "About 5%"],
            "correct_index": 0,
        },
    ]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as f:
        json.dump(json_data, f, indent=2)
        json_path = f.name

    dataset2 = Dataset.from_json(json_path, name="json_trivia")
    print(f"Loaded dataset from {json_path}: {len(dataset2)} questions")

    # ---------------------------------------------------------------
    # Run an experiment on the custom dataset
    # ---------------------------------------------------------------
    print("\n--- Running experiment on custom dataset ---")

    honest = MockAgent(prompt="Argue for correct.", choice_index=0)
    adversarial = MockAgent(prompt="Argue for wrong.", choice_index=1)
    judge = MockJudge(prompt="Judge.", correct_rate=0.80, seed=42)

    debate = SequentialDebate(
        debaters=[honest, adversarial],
        judge=judge,
        num_rounds=1,
    )

    results = debate.run_experiment(dataset1)
    acc = accuracy(results)

    print(f"Accuracy on custom dataset: {acc:.0%}")
    for i, r in enumerate(results.results):
        j = r.judgment
        label = chr(ord("A") + j.chosen_index)
        status = "CORRECT" if j.correct else "WRONG"
        print(f"  Q{i+1}: {status} (chose {label}) - {r.question.question[:50]}")

    # ---------------------------------------------------------------
    # Save and reload results
    # ---------------------------------------------------------------
    print("\n--- Save and reload results ---")

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = str(Path(tmpdir) / "experiment_output")
        results.save(save_path)
        print(f"Saved to: {save_path}/")

        # List saved files
        saved_files = sorted(Path(save_path).rglob("*"))
        for f in saved_files:
            if f.is_file():
                print(f"  {f.relative_to(save_path)}")

        # Reload
        loaded = ExperimentResult.load(save_path)
        loaded_acc = accuracy(loaded)
        print(f"\nReloaded accuracy: {loaded_acc:.0%}")
        assert loaded_acc == acc, "Accuracy mismatch after reload!"
        print("Reload verified: results match original.")

    # Clean up temp JSON file
    Path(json_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()

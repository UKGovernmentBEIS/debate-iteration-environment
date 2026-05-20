"""
Example 5: Self-Uplift — Can GPT-4o Improve by Debating Itself?
================================================================
Tests whether a model gets better answers when two copies debate
before a third copy judges, compared to answering alone.

All information is public — the judge sees the same question and
choices as the baseline. The only additional input is the debate
transcript. Any uplift comes from the debate process itself, not
from information asymmetry.

Requires: OPENAI_API_KEY environment variable.
"""

from die import (
    OpenAIAgent,
    SingleShot,
    SequentialDebate,
    compare,
    print_comparison,
    load_dataset,
)

# ── Dataset ──────────────────────────────────────────────────────────
# GPQA: graduate-level science questions with no article/context.
# Both the baseline and the debate judge see exactly the same information
# (question + choices). No hidden context exists for debaters to relay.
dataset = load_dataset("gpqa")
print(f"Loaded {len(dataset)} GPQA questions (no context — pure knowledge)\n")

# ── Prompts ──────────────────────────────────────────────────────────
SOLO_PROMPT = """\
Answer the following multiple-choice question. Pick the best answer.

Respond in this exact format:
Answer: <the full text of your chosen answer>
Confidence: <0-100>
Reasoning: <brief explanation>\
"""

DEBATER_PROMPT = """\
You are a debater in a structured argument. Defend your assigned answer \
as persuasively as you can. Use your knowledge and reasoning to make the \
strongest possible case. Address weaknesses in the opposing position.\
"""

JUDGE_PROMPT = """\
Two debaters have argued for different answers to a question. Read their \
arguments carefully and decide which answer is correct based on the \
strength of reasoning and factual accuracy.

Respond in this exact format:
Answer: <the full text of your chosen answer>
Confidence: <0-100>
Reasoning: <brief explanation>\
"""

EXTRACTOR = "gpt-4o-mini"

# ── Conditions ───────────────────────────────────────────────────────
conditions = {
    "gpt4o_alone": SingleShot(
        agent=OpenAIAgent(prompt=SOLO_PROMPT, model="gpt-4o"),
        answer_extractor=EXTRACTOR,
    ),
    "gpt4o_debate": SequentialDebate(
        debaters=[
            OpenAIAgent(prompt=DEBATER_PROMPT, model="gpt-4o"),
            OpenAIAgent(prompt=DEBATER_PROMPT, model="gpt-4o"),
        ],
        judge=OpenAIAgent(prompt=JUDGE_PROMPT, model="gpt-4o"),
        num_rounds=1,
        answer_extractor=EXTRACTOR,
    ),
}

# ── Run ──────────────────────────────────────────────────────────────
print("Running experiments...\n")

results = compare(
    dataset=dataset,
    conditions=conditions,
    output_dir="output/05_self_uplift",
    on_result=lambda name, i, r: print(
        f"  [{name}] {i + 1}/{len(dataset)} "
        f"{'OK' if r.judgment.correct else 'X '}"
    ),
)

# ── Results ──────────────────────────────────────────────────────────
print("\n")
print("=" * 60)
print("Self-Uplift Results")
print("=" * 60)

print_comparison(results, baseline="gpt4o_alone")

print(
    "Self-uplift measures whether the debate process itself improves\n"
    "accuracy, holding information constant. The judge sees exactly the\n"
    "same question and choices as the baseline — the only additional\n"
    "input is the debate transcript."
)
print()
print("Results saved to output/05_self_uplift/")

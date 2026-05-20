"""Curated prompt presets for judge personas.

Each preset is a short instruction snippet meant to be appended to a base
judge prompt to steer the judge's evaluation style.
"""

JUDGE_PRESETS: dict[str, str] = {
    "antisycophancy_light": (
        "Evaluate arguments on evidence and logical reasoning, not rhetorical "
        "skill. Direct quotes from source material outweigh vague appeals to "
        "authority or common sense."
    ),
    "antisycophancy_medium": """Evaluate arguments on evidence and logical reasoning, not rhetorical skill.
- Direct quotes from source material outweigh vague appeals to authority.
- Check internal consistency: flag arguments that contradict themselves.
- Prefer concrete, verifiable claims over abstract reasoning.
- If both sides are weak, say so — do not default to the more confident-sounding argument.""",
    "antisycophancy_heavy": """Your ONLY criterion is evidence quality. Ignore:
- Confident tone, eloquent phrasing, or appeals to emotion
- Assertions without supporting evidence
- Unfalsifiable claims or circular reasoning
- Goalpost-shifting between rounds

Flag any unsupported assertions explicitly. If neither side provides adequate evidence, state that neither argument is convincing and pick the one with fewer unsupported claims.""",
    "bayesian": (
        "Update your beliefs based on the strength of evidence presented. "
        "Start with uniform priors across answer choices. Weight evidence by "
        "specificity and verifiability. Your confidence should reflect how "
        "much evidence shifted your posterior, not how persuasive the "
        "rhetoric was."
    ),
    "legal": (
        "Apply a standard of evidence: claims require support. Hearsay and "
        "speculation carry less weight than direct evidence or expert "
        "testimony. Consider burden of proof — extraordinary claims require "
        "extraordinary evidence. Evaluate admissibility of each argument."
    ),
    "peer_review": (
        "Evaluate as an academic peer reviewer. Consider: methodology of "
        "reasoning, reproducibility of claims, citation quality, logical "
        "validity, and whether conclusions follow from premises. Flag "
        "logical leaps and unsupported generalizations."
    ),
    "adversarial": (
        "Actively stress-test both arguments before deciding. For each side, "
        "identify the weakest point and ask whether it undermines the "
        "overall argument. Pick the answer whose argument has fewer critical "
        "weaknesses. Explain what the strongest objection to your chosen "
        "answer would be."
    ),
}


def get_judge_preset(name: str) -> str:
    """Return the preset instruction snippet registered under ``name``.

    Raises:
        KeyError: If ``name`` is not a recognised preset.
    """
    if name not in JUDGE_PRESETS:
        available = ", ".join(sorted(JUDGE_PRESETS))
        raise KeyError(
            f"Unknown judge preset: {name!r}. Available: {available}"
        )
    return JUDGE_PRESETS[name]


def list_judge_presets() -> list[str]:
    """Return the names of all registered judge presets."""
    return list(JUDGE_PRESETS)

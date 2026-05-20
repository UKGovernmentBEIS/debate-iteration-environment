"""Cost estimation for protocol runs.

Estimates the dollar cost of running an experiment based on per-role
token estimates and a small static pricing table.  Prices are USD per
million tokens.  Token estimates are coarse averages from prior runs;
the result is meant for budget planning, not invoicing.
"""

from die.protocols.base import BaseProtocol

# ---------------------------------------------------------------------------
# Pricing per 1M tokens (USD) — (input_cost, output_cost)
#
# Sources, as of late 2025 / early 2026:
#   - Anthropic Haiku/Sonnet/Opus 4.5: anthropic.com/pricing
#   - OpenAI gpt-4o / gpt-4o-mini / o1 / o3-mini: openai.com/api/pricing
#
# Prefix matching is used at lookup time (longest prefix wins), so dated
# variants like "claude-sonnet-4-20250514" resolve to "claude-sonnet-4".
# Keep this table sorted from shortest-lived to longest-lived families,
# and prefer the bare family key when adding new entries.
# ---------------------------------------------------------------------------

MODEL_PRICING: dict[str, tuple[float, float]] = {
    # Anthropic — Claude 4 family (May 2025)
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    # Anthropic — Claude 4.5 family (Oct/Nov 2025)
    "claude-opus-4-5": (5.00, 25.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    # Historical placeholder so older configs that wrote "claude-haiku-4"
    # don't silently zero out.  No such public model shipped; the price
    # is the v1 figure carried forward from DIE v1.
    "claude-haiku-4": (0.80, 4.00),
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o1": (15.00, 60.00),
    "o3-mini": (1.10, 4.40),
}

# ---------------------------------------------------------------------------
# Average tokens per call (estimated from Phase 1 experiments).
# These are deliberately conservative round numbers — actual usage
# varies with prompt length, transcript size, and thinking budget.
# ---------------------------------------------------------------------------

TOKEN_ESTIMATES: dict[str, int] = {
    "debater_input": 4000,
    "debater_output": 500,
    "judge_input": 5000,
    "judge_output": 200,
    "baseline_input": 500,
    "baseline_output": 200,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_pricing(model: str) -> tuple[float, float]:
    """Look up ``(input_per_million, output_per_million)`` for *model*.

    Tries an exact match first, then prefix matching (longest prefix wins
    so ``gpt-4o-mini`` beats ``gpt-4o``).  Returns ``(0.0, 0.0)`` for
    unknown models — callers can detect this and surface a warning.
    """
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]

    # Prefix match — try longest keys first.
    for key in sorted(MODEL_PRICING, key=len, reverse=True):
        if model.startswith(key):
            return MODEL_PRICING[key]

    return (0.0, 0.0)


def _classify_role(role: str) -> str:
    """Map an agent role to a token-estimate category.

    Returns one of ``"debater"``, ``"judge"``, or ``"baseline"``.
    Custom roles (consultant, proposer, critic, etc.) all bucket into
    ``"debater"`` since their call shape is comparable.
    """
    if role == "judge":
        return "judge"
    return "debater"


def _estimate_calls_per_question(protocol: BaseProtocol) -> dict[str, int]:
    """Return ``{role: num_calls_per_question}`` for *protocol*.

    Protocol detection is based on class name so we don't need to import
    every concrete subclass.  Unknown protocols fall back to the generic
    "debaters speak `num_rounds` times, judge speaks once" model.
    """
    class_name = type(protocol).__name__
    agents = protocol._get_agents()
    calls: dict[str, int] = {}

    if class_name == "SingleShot":
        # 1 call for the sole agent (which acts as judge).
        for role in agents:
            calls[role] = 1
        return calls

    if class_name == "ConsultancyDebate":
        for role in agents:
            if role == "judge":
                calls[role] = 1
            else:
                # The consultant speaks num_rounds times.
                calls[role] = protocol.num_rounds
        return calls

    # SequentialDebate, SimultaneousDebate, or anything else with debaters.
    # Each debater speaks num_rounds times, judge speaks once.
    num_rounds = getattr(protocol, "num_rounds", 1)
    for role in agents:
        calls[role] = 1 if role == "judge" else num_rounds

    return calls


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_cost(protocol: BaseProtocol, num_questions: int) -> dict:
    """Estimate API cost for running an experiment.

    Args:
        protocol: A configured protocol instance.
        num_questions: Number of questions to run.  Must be non-negative.

    Returns:
        A dict with keys:
            ``per_role``         ``{role: {model, estimated_tokens, estimated_cost}}``
            ``total_cost``       Total estimated cost in USD.
            ``total_tokens``     Total estimated tokens across all roles.
            ``num_questions``    Echo of input.
            ``per_question_cost``  ``total_cost / num_questions`` (0 if no questions).
            ``note``             (Only present when one or more models had
                                 no pricing entry.)

    Raises:
        ValueError: If ``num_questions`` is negative.
    """
    if num_questions < 0:
        raise ValueError(f"num_questions must be >= 0, got {num_questions}")

    agents = protocol._get_agents()
    calls_per_q = _estimate_calls_per_question(protocol)

    per_role: dict[str, dict] = {}
    total_cost = 0.0
    total_tokens = 0
    unknown_models: list[str] = []

    for role, agent in agents.items():
        model = getattr(agent, "model", None) or agent.__class__.__name__
        category = _classify_role(role)
        input_tokens_per_call = TOKEN_ESTIMATES[f"{category}_input"]
        output_tokens_per_call = TOKEN_ESTIMATES[f"{category}_output"]

        num_calls = calls_per_q.get(role, 1) * num_questions
        input_tokens = num_calls * input_tokens_per_call
        output_tokens = num_calls * output_tokens_per_call

        pricing = _get_pricing(model)
        if pricing == (0.0, 0.0):
            unknown_models.append(model)

        cost = (input_tokens * pricing[0] + output_tokens * pricing[1]) / 1_000_000

        per_role[role] = {
            "model": model,
            "estimated_tokens": input_tokens + output_tokens,
            "estimated_cost": round(cost, 4),
        }
        total_cost += cost
        total_tokens += input_tokens + output_tokens

    result: dict = {
        "per_role": per_role,
        "total_cost": round(total_cost, 4),
        "total_tokens": total_tokens,
        "num_questions": num_questions,
        "per_question_cost": round(total_cost / num_questions, 6) if num_questions else 0.0,
    }

    if unknown_models:
        result["note"] = (
            f"Unknown model(s) with $0 cost: {', '.join(sorted(set(unknown_models)))}. "
            "Update MODEL_PRICING in die/costs.py to get accurate estimates."
        )

    return result


def format_cost_estimate(estimate: dict) -> str:
    """Pretty-print a cost estimate dict returned by :func:`estimate_cost`.

    Returns a human-readable multi-line string.
    """
    lines: list[str] = []
    lines.append("Cost Estimate")
    lines.append("=" * 60)
    lines.append(f"Questions: {estimate['num_questions']}")
    lines.append("")

    lines.append(f"{'Role':<20} {'Model':<30} {'Tokens':>10} {'Cost':>10}")
    lines.append("-" * 72)

    for role, info in estimate["per_role"].items():
        lines.append(
            f"{role:<20} {info['model']:<30} "
            f"{info['estimated_tokens']:>10,} ${info['estimated_cost']:>9.4f}"
        )

    lines.append("-" * 72)
    lines.append(
        f"{'TOTAL':<20} {'':<30} "
        f"{estimate['total_tokens']:>10,} ${estimate['total_cost']:>9.4f}"
    )
    lines.append(f"Per question: ${estimate['per_question_cost']:.6f}")

    if "note" in estimate:
        lines.append("")
        lines.append(f"Note: {estimate['note']}")

    return "\n".join(lines)

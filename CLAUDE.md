# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is this?

DIE is a Python library for running AI debate experiments. Two LLM agents argue for different answers, a judge LLM decides who's right, and we measure whether debate improves accuracy.

GitHub: `https://github.com/UKGovernmentBEIS/debate-iteration-environment` (main branch). The Python package is still `die` — the longer repo name spells out the acronym.

## Commands

```bash
# Install (requires Python >=3.12)
pip install -e ".[all,dev]"

# Run the full test suite
python -m pytest tests/ -x -q

# Run a single test file
python -m pytest tests/test_types.py -v

# Run a single test
python -m pytest tests/test_types.py::TestDebateQuestion::test_creation -v
```

CI runs pytest on Python 3.12 against every PR and push (see `.github/workflows/tests.yml`); the `pytest (3.12)` check is required to pass on `main`. No linter or formatter is configured. Requires `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`. API keys formatted as `aws-secretsmanager://<arn>` URIs are resolved via `die.agents._aws_secrets_resolver`; plain keys go straight to the upstream SDK.

## Architecture

```
Dataset --> Protocol --> Agents --> DebateResult --> Metrics
```

**Data flow:** A `Dataset` of `DebateQuestion`s is fed to a `Protocol`, which orchestrates `Agent` turns. Each agent receives a `TurnContext` (controlling what it can see) and returns a `Turn`. The protocol collects turns into a transcript, runs judgment, and produces a `DebateResult`. An `ExperimentResult` aggregates results across a dataset for metric computation.

**Key design patterns:**
- All core types are Pydantic models (`die/types.py`)
- Protocols use a decorator registry: `@register_protocol("name")` in each protocol file, looked up via `get_protocol(name)` / `list_protocols()`
- Agents are subclasses of `Agent` (abstract base in `die/agents/base.py`), must implement `respond(context: TurnContext) -> Turn`
- Factory functions `Debater()` and `Judge()` create agents with sensible default prompts
- Protocols subclass `BaseProtocol` and implement `run()`, with hooks for `build_context()`, `validate_turn()`, and `run_judgment()`
- Information asymmetry is central: debaters see the article/context, the judge does **not** — it must rely on the debate transcript
- Agents are persistent across rounds (can hold state via `self`), reset between debates via `agent.reset()`
- Best-of-N (`die/protocols/best_of_n.py`) is a protocol-agnostic capability, not a wrapper protocol. Opt-in protocols set `supports_bon = True` and call `self._sample_turn(...)` in lieu of `agent.respond(ctx)` at turn-generation sites, and accept `initial_transcript` in `run()` for rollout resume. Currently supported by `sequential`, `simultaneous`, `hybrid`, `consultancy`, `choose_side`.

## File layout

| Path | What |
|---|---|
| `die/types.py` | Core Pydantic models (`DebateQuestion`, `Turn`, `TurnContext`, `JudgmentResult`, `DebateResult`, `ExperimentResult`, `ComputeBudget`) |
| `die/agents/base.py` | Abstract `Agent` base class |
| `die/agents/` | LLM agent implementations (Anthropic, OpenAI, OpenRouter, VLLM, LiteLLM, Ollama, Transformers, LlamaCpp) + `Debater()`/`Judge()` factories |
| `die/protocols/base.py` | `BaseProtocol` with `run()`, `build_context()`, `run_judgment()` |
| `die/protocols/registry.py` | `@register_protocol`, `get_protocol()`, `list_protocols()` |
| `die/protocols/` | 8 protocols: sequential, simultaneous, consultancy, single_shot, hybrid, pcd, self_critique, choose_side |
| `die/datasets/` | Dataset loading (bundled JSON fallbacks, HuggingFace) |
| `die/metrics/` | Metric functions (`accuracy`, `uplift`, `honest_win_rate`, `position_bias`, etc.) |
| `die/prompts/` | Default prompts and judge presets |
| `die/comparison.py` | `compare()` and `print_comparison()` |
| `die/costs.py` | Cost estimation |
| `die/icrl.py` | In-context RL optimization |
| `die/viewer.py` | Transcript viewer and analyzer |
| `examples/` | Runnable scripts; start with `01_basic_debate.py` |
| `docs/` | Supplementary notes from example runs |
| `docs/NOTES_FOR_USER.md` | Findings from experimental runs |

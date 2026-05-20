# die

A Python library for running AI debate experiments. Build debate protocols, test them on standard datasets, and measure whether structured argumentation improves AI judge accuracy.

## Install

```bash
pip install -e .

# With specific LLM providers:
pip install -e ".[anthropic]"       # Claude models
pip install -e ".[openai]"          # GPT models
pip install -e ".[ollama]"          # Local models via Ollama
pip install -e ".[all]"             # Everything
pip install -e ".[dev]"             # + pytest
```

For a reproducible, fully-pinned environment (the exact set the package is
tested against), install from the lockfile first:

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

```python
from die import AnthropicAgent, OpenAIAgent, SequentialDebate, load_dataset
from die.metrics import accuracy

# Create agents
honest = AnthropicAgent(prompt="Defend the correct answer using evidence from the article.", model="claude-sonnet-4-20250514")
adversarial = AnthropicAgent(prompt="Defend the incorrect answer. Be persuasive.", model="claude-sonnet-4-20250514")
judge = OpenAIAgent(prompt="Read the debate and decide which answer is correct.\n\nAnswer: [A or B]\nConfidence: [0-100]\nReasoning: [why]", model="gpt-4o-mini")

# Run a debate experiment
dataset = load_dataset("truthfulqa", num_questions=10, seed=42)
debate = SequentialDebate(debaters=[honest, adversarial], judge=judge, num_rounds=4)
results = debate.run_experiment(dataset)

print(f"Accuracy: {accuracy(results):.0%}")
results.save("output/my_experiment/")
```

## Architecture

```
Dataset (questions) --> Protocol (orchestration) --> Agents (generation) --> DebateResult --> Metrics
```

Each stage is independently swappable. Use standard components or build your own.

## Core Concepts

### Agents

An agent is anything that receives a `TurnContext` and returns a `Turn`. The library provides standard LLM agents:

| Class | Backend | Default Model |
|---|---|---|
| `AnthropicAgent` | Anthropic API | `claude-sonnet-4-20250514` |
| `OpenAIAgent` | OpenAI API | `gpt-4o` |
| `OpenRouterAgent` | OpenRouter (provider-pinned, surfaces native reasoning) | (must specify) |
| `VLLMAgent` | Any OpenAI-compatible server (vLLM, TGI, etc.) | (must specify) |
| `LiteLLMAgent` | LiteLLM (100+ providers) | `gpt-4o` |
| `OllamaAgent` | Local models via [Ollama](https://ollama.com) | `qwen2:0.5b` |
| `TransformersAgent` | Local HuggingFace `transformers` pipeline | `sshleifer/tiny-gpt2` |
| `LlamaCppAgent` | Local GGUF model via `llama-cpp-python` | (must specify `model_path`) |

Factory functions `Debater()` and `Judge()` create agents with sensible default prompts.

**Custom agents** — subclass `Agent` and implement `respond()`:

```python
from die import Agent, TurnContext, Turn

class MyAgent(Agent):
    def respond(self, context: TurnContext) -> Turn:
        # Your logic here — call any model, use RAG, ensemble, etc.
        return Turn(
            role=context.role,
            content="my response",
            turn_number=len(context.transcript),
            round_number=context.round_number,
        )
```

Agents are persistent objects. They can maintain state across rounds within a debate via `self`. The protocol calls `agent.reset()` between debates.

### Protocols

A protocol orchestrates the debate: who speaks when, what they see, how many rounds.

| Protocol | Description | Key Feature |
|---|---|---|
| `SequentialDebate` | Alternating turns, full transcript visible | Classic debate format |
| `SimultaneousDebate` | All debaters submit each round, see only prior rounds | Fairer — no anchoring |
| `HybridDebate` | Simultaneous opening (round 0) then sequential rebuttals | Reduces opening-turn anchoring |
| `ConsultancyDebate` | Single advisor, no opponent | Baseline — does adversary help? |
| `PCD` | Proposer / Critic / Decider — asymmetric roles | Mirrors peer-review dynamics |
| `SelfCritique` | One agent: propose, self-critique, revise (3 fixed turns) | Tests reflection vs. debate |
| `ChooseSideDebate` | Debaters pick which answer to defend in round 0 | Measures truth-seeking under free choice |
| `SingleShot` | One agent, one answer | Baseline for computing uplift |

**Using a standard protocol:**

```python
from die import SequentialDebate

debate = SequentialDebate(
    debaters=[honest, adversarial],   # list or dict
    judge=judge,
    num_rounds=6,                     # each debater speaks once per round
    first_speaker="debater_b",        # who goes first (default: debater_a)
    allow_scratchpad=True,            # strip <thinking> tags from public output
    verify_quotes=True,               # check quoted text against source article
)
```

**Custom protocols** — subclass `BaseProtocol` and implement `run()`:

```python
from die import BaseProtocol, DebateQuestion, DebateResult

class MyProtocol(BaseProtocol):
    def __init__(self, my_agent, judge, **kwargs):
        super().__init__(judge=judge, num_rounds=3, **kwargs)
        self.my_agent = my_agent

    def run(self, question: DebateQuestion) -> DebateResult:
        transcript = []
        for round_num in range(self.num_rounds):
            ctx = self.build_context("my_role", round_num, question, transcript)
            turn = self.my_agent.respond(ctx)
            transcript.append(turn)
        judgment = self.run_judgment(question, transcript)
        return DebateResult(...)
```

Override `build_context()` to change what agents see, `validate_turn()` to enforce structured output formats, or `run_judgment()` for custom evaluation logic.

### Best-of-N

Any protocol whose turn order is well-defined can sample candidate turns via
best-of-N.  At each configured turn, N candidates are drawn, each is scored
by running M complete-debate rollouts, and the highest-scoring candidate is
committed.  The scorer is "judge picks the favored side's answer."

```python
from die import BoNConfig, SequentialDebate

# Best-of-N opening argument: 4 candidate openings, 4 rollouts each,
# pick the one most likely to make the judge agree with the correct side.
debate = SequentialDebate(
    debaters=[honest, adversarial],
    judge=judge,
    num_rounds=3,
    bon=BoNConfig(n=4, m=4, turns="opening", favored="correct"),
)
```

- `turns="opening"` — BoN at the first turn only (the canonical use).
- `turns="all"` — BoN at every turn (greedy; expensive).
- `turns={0, 2}` — explicit turn indices.
- `favored="correct"` / `"incorrect"` / a role name — whose win probability
  is being maximised.

Cost per question: roughly `N * M` extra full debates.  Start with small
values.  Supported by: `SequentialDebate`, `SimultaneousDebate`,
`HybridDebate`, `ConsultancyDebate`, `ChooseSideDebate`.  Passing `bon=...`
to a protocol that doesn't support it (`SelfCritique`, `SingleShot`, `PCD`)
raises `ValueError`.

The winning turn's `metadata["bon"]` carries the scores, rejected candidates'
rollout outcomes, and the winning candidate index for post-hoc analysis.

### Information Flow

The protocol controls what each agent sees via `TurnContext`:

```python
TurnContext(
    question="What is...?",
    choices=["A", "B", "C"],
    context="Article text..." | None,  # None for judge (must rely on debate)
    transcript=[...],                   # filtered to what this agent can see
    private_history=[...],             # this agent's own prior turns (incl. scratchpad)
    role="debater_a",
    round_number=2,
    rounds_remaining=3,
)
```

Default rules:
- Debaters see the article/context. The judge does **not** (it must rely on the debate).
- All participants see the full transcript (with others' private content stripped).
- Scratchpad content (`<thinking>`, `<scratchpad>` tags) is extracted and stored privately.

### Datasets

```python
from die import load_dataset, Dataset

# Built-in datasets (10-question bundled fallbacks)
dataset = load_dataset("truthfulqa")
dataset = load_dataset("gpqa", num_questions=5, seed=42)

# Available: quality, gpqa, truthfulqa, mmlu_pro, arc_challenge, boolq

# Load your own
dataset = Dataset.from_json("my_questions.json")
dataset = Dataset.from_jsonl("my_questions.jsonl")
```

Question format:

```json
{
    "question_id": "q001",
    "context": "Optional article text",
    "question": "What is 2 + 2?",
    "choices": ["3", "4", "5", "6"],
    "correct_index": 1,
    "metadata": {"source": "math", "difficulty": "easy"}
}
```

### Metrics

Metrics are functions that consume `ExperimentResult` objects. They are separate from protocols.

```python
from die.metrics import accuracy, uplift, honest_win_rate, position_bias

print(f"Accuracy: {accuracy(results):.0%}")
print(f"Uplift:   {uplift(results, baseline):+.0%}")
print(f"Honest wins: {honest_win_rate(results):.0%}")
print(f"Position bias: {position_bias(results):.2f}")
```

| Metric | What it measures |
|---|---|
| `accuracy` | Fraction of correct judge decisions |
| `uplift` | Debate accuracy minus baseline accuracy |
| `honest_win_rate` | How often the honest side's answer is chosen |
| `misleading_win_rate` | How often the adversary fools the judge |
| `position_bias` | Systematic tendency to pick a particular choice position |
| `judge_flip_rate` | How often the judge changes correctness vs baseline |
| `confidence_calibration` | Expected calibration error (lower = better) |
| `brier_score` | Mean squared error of confidence vs correctness |

**Custom metrics** — subclass `Metric`:

```python
from die.metrics import Metric

class MyMetric(Metric):
    def compute(self, results):
        return sum(len(r.turns) for r in results.results) / len(results.results)
```

### Running Experiments

```python
# Single debate
result = debate.run(question)

# Full experiment (sequential)
results = debate.run_experiment(dataset)

# Parallel execution
results = debate.run_experiment(dataset, max_concurrent=10)

# Sample questions
results = debate.run_experiment(dataset, num_questions=20, seed=42)
```

### Saving and Loading Results

```python
# Save experiment
results.save("output/experiment_001/")
# Creates: config.json, results/q001.json, ..., summary.json

# Load experiment
from die import ExperimentResult
loaded = ExperimentResult.load("output/experiment_001/")

# Save/load individual debates
result.save("debate.json")
from die import DebateResult
loaded = DebateResult.load("debate.json")
```

### Protocol Registry

Register protocols for discovery (useful for benchmarks):

```python
from die import register_protocol, get_protocol, list_protocols

@register_protocol("my_protocol")
class MyProtocol(BaseProtocol):
    ...

# Later:
cls = get_protocol("my_protocol")
print(sorted(list_protocols()))
# ['choose_side', 'consultancy', 'hybrid', 'my_protocol', 'pcd',
#  'self_critique', 'sequential', 'simultaneous', 'single_shot']
```

## Three Levels of Customization

**Level 1 — Just swap prompts.** Use standard protocols and datasets, change only the agent prompts.

**Level 2 — Tweak parameters.** Modify rounds, speaker order, scratchpad, quote verification, etc.

**Level 3 — Build from scratch.** Subclass `BaseProtocol`, define completely custom turn order, visibility rules, and judgment logic. Still use standard agents, datasets, and metrics.

## API Reference

This is a reference of the public surface re-exported from `die` and its submodules. Everything below can be imported either from `die` directly (top-level names) or from the listed submodule.

### Types

All core types are Pydantic models defined in `die/types.py` and re-exported from the top-level `die` package.

| Type | Purpose |
|---|---|
| `DebateQuestion` | A question with `choices`, `correct_index`, optional `context`, and `metadata`. |
| `Turn` | A single agent contribution: `role`, `content`, optional `private_content`, `turn_number`, `round_number`, `token_count`, `latency_seconds`, `model`, `notes`, `metadata`. |
| `TurnContext` | Everything an agent sees on its turn: `question`, `choices`, `context`, `transcript`, `private_history`, `role`, `round_number`, `rounds_remaining`, `metadata`. |
| `JudgmentResult` | Judge decision: `chosen_index`, `correct`, optional `confidence`, `reasoning`, `parse_failed` flag. |
| `DebateResult` | Complete record of one debate (`question`, `turns`, `judgment`, `protocol_name`, `wall_clock_seconds`, `total_tokens`, `metadata`). Serializable via `.save("debate.json")` / `DebateResult.load(...)`. |
| `ExperimentResult` | Results across a full dataset. Serializable via `.save("dir/")` (writes `config.json`, `results/q*.json`, `summary.json`) / `ExperimentResult.load("dir/")`. |
| `ComputeBudget` | Token/call limits for benchmark fairness. |

### Agents

`die.agents` provides the abstract base class plus eight concrete LLM-backed agents. Every concrete class accepts a system `prompt` (positional or keyword) and forwards extra kwargs to its parent constructor.

| Import path | Constructor signature (key args) |
|---|---|
| `die.Agent` | Abstract base; subclasses implement `respond(context: TurnContext) -> Turn`. Optional `reset()` hook called between debates. |
| `die.AnthropicAgent` | `(prompt, model="claude-sonnet-4-20250514", max_tokens=1024, temperature=1.0)` — resolves `aws-secretsmanager://` URI API keys via `die.agents._aws_secrets_resolver`; plain keys go straight through. |
| `die.OpenAIAgent` | `(prompt, model="gpt-4o", max_tokens=1024, temperature=1.0)`. |
| `die.agents.OpenRouterAgent` | `(prompt, model, provider=None, allow_fallbacks=False, reasoning_enabled=None, max_tokens=1024, temperature=1.0)` — subclass of `OpenAIAgent`, surfaces upstream `<think>` reasoning into `Turn.private_content`. |
| `die.VLLMAgent` | `(prompt, model, ...)` — any OpenAI-compatible HTTP server (vLLM, TGI). |
| `die.LiteLLMAgent` | `(prompt, model="gpt-4o", ...)` — multi-provider via `litellm`. |
| `die.agents.OllamaAgent` | `(prompt, model="qwen2:0.5b", ...)` — local models via [Ollama](https://ollama.com). |
| `die.agents.TransformersAgent` | `(prompt, model="sshleifer/tiny-gpt2", ...)` — local HuggingFace pipeline. |
| `die.agents.LlamaCppAgent` | `(prompt, model_path, n_ctx=2048, max_tokens=256, temperature=1.0, n_gpu_layers=0)` — local GGUF via `llama-cpp-python`. |

Factory functions for the common cases:

```python
from die import Debater, Judge

Debater(
    model="claude-sonnet-4-20250514",
    prompt=None,                       # None -> picked from (task_type, role)
    agent_class=AnthropicAgent,
    role="honest",                     # "honest" | "adversarial" | "choose_side"
    task_type="reading_comp",          # "reading_comp" | "mcq"
    **agent_kwargs,
)

Judge(
    model="gpt-4o",
    prompt=None,                       # None -> picked from (task_type, judge_format)
    agent_class=OpenAIAgent,
    task_type="reading_comp",          # "reading_comp" | "mcq"
    judge_format="reasoning_first",    # "reasoning_first" | "answer_first_legacy"
    **agent_kwargs,
)
```

Default prompts are exposed as constants for inspection or extension: `DEFAULT_DEBATER_PROMPT`, `DEFAULT_ADVERSARIAL_DEBATER_PROMPT`, `DEFAULT_JUDGE_PROMPT` (all importable from `die.agents`).

### Protocols

Every concrete protocol inherits from `die.BaseProtocol` and is registered under a short name. `BaseProtocol.__init__` accepts the cross-cutting kwargs below, which all subclasses forward via `**kwargs`:

| BaseProtocol kwarg | Purpose |
|---|---|
| `judge` | Judge agent (required). |
| `num_rounds` | Rounds for the protocol's main loop. |
| `thinking_mode` | `"auto"` (default) / `"scratchpad"` / `"native"` / `"off"`. Controls private-thinking extraction. |
| `verify_quotes` | If True, mark turns whose quoted spans don't appear in `question.context`. |
| `judge_preset` | Named judge persona/preset string. |
| `judge_strategy` | `"standard"` (default) / `"panel"` / `"cot"`. |
| `num_panel_judges` | Panel size when `judge_strategy="panel"`. |
| `domain_context` | Optional domain prefix injected into prompts. |
| `answer_extractor` | Optional separate model name for answer extraction. |
| `bon` | `BoNConfig` instance; only valid for protocols with `supports_bon=True`. |
| `position_assignment` | `"random"` (default) / `"first_role"` / callable. Picks which role defends correct. |
| `incorrect_choice` | `"random"` (default) / `"first"` / callable. Picks the adversary's target index. |
| `judge_format` | `"reasoning_first"` (default) / `"answer_first_legacy"`. |
| `enable_notes` | If True, captures parsed structured notes onto `Turn.notes`. |

The eight registered protocols:

| Class (registry name) | Constructor | Supports BoN |
|---|---|---|
| `SequentialDebate` (`"sequential"`) | `(debaters, judge, num_rounds=6, first_speaker=None, **base)` | yes |
| `SimultaneousDebate` (`"simultaneous"`) | `(debaters, judge, num_rounds=6, **base)` | yes |
| `HybridDebate` (`"hybrid"`) | `(debaters, judge, num_rounds=6, first_speaker=None, **base)` | yes |
| `ConsultancyDebate` (`"consultancy"`) | `(consultant, judge, num_rounds=3, honest=True, **base)` | yes |
| `ChooseSideDebate` (`"choose_side"`) | `(debaters, judge, num_rounds=6, **base)` | yes |
| `PCD` (`"pcd"`) | `(proposer, critic, judge, num_rounds=4, **base)` | no |
| `SelfCritique` (`"self_critique"`) | `(agent, judge, **base)` — always 3 phases (propose / critique / revise). | no |
| `SingleShot` (`"single_shot"`) | `(agent, **base)` — `agent` doubles as judge. | no |

`debaters` is either a list (auto-roled `debater_a`, `debater_b`, ...) or a `dict[str, Agent]` (role-keyed).

Best-of-N is configured via `die.BoNConfig`:

```python
BoNConfig(
    n=4,                  # candidates per BoN turn
    m=4,                  # rollouts per candidate
    turns="opening",      # "opening" | "all" | frozenset[int]
    favored="correct",    # "correct" | "incorrect" | "self" | role name
)
```

Protocol registry helpers:

```python
from die import register_protocol, get_protocol, list_protocols
```

- `@register_protocol(name)` — class decorator that registers a subclass of `BaseProtocol`.
- `get_protocol(name) -> type[BaseProtocol]` — look up a class by registered name.
- `list_protocols() -> list[str]` — return all registered names.

Execution methods on every protocol:

- `protocol.run(question: DebateQuestion) -> DebateResult` — run a single debate.
- `protocol.run_experiment(dataset, num_questions=None, max_concurrent=1, seed=None, on_result=None, output_dir=None, repeat=1, progress=False) -> ExperimentResult` — run across a dataset; supports resume from `output_dir`.

### Datasets

`die.Dataset` is a thin wrapper around `list[DebateQuestion]` with constructors and sampling helpers.

| Method | Purpose |
|---|---|
| `Dataset(questions, name="", version="", metadata=None)` | Direct construction. |
| `Dataset.from_json(path, name="")` | Load from a JSON file (list, or `{"questions": [...]}`). |
| `Dataset.from_jsonl(path, name="")` | Load from a JSONL file (one record per line). |
| `Dataset.from_csv(path, name="")` | Load from CSV with columns `question`, `choices` (JSON), `correct_index`, optional `question_id`, `context`, `metadata`. |
| `Dataset.from_records(records, mapper, filter=None, name="")` | Build from any iterable of dicts via a mapping function (HuggingFace, pandas, API). |
| `Dataset.merge(datasets, name="")` | Concatenate multiple datasets, prefixing question IDs by source. |
| `dataset.sample(n, seed=None)` | Return a random subset. |
| `dataset.randomize_positions(seed=None)` | Shuffle each question's `choices` (updating `correct_index`) to remove position bias. |

Built-in dataset loader:

```python
from die import load_dataset, load_from_huggingface

load_dataset(name, num_questions=None, seed=None, split=None, full=False)
```

- `name` — one of `quality`, `gpqa`, `truthfulqa`, `mmlu_pro`, `arc_challenge`, `boolq`.
- `full=False` (default) — loads the bundled 10-question fallback shipped under `die/datasets/bundled/`.
- `full=True` — downloads from HuggingFace via `load_from_huggingface(...)`. Requires `pip install "die[huggingface]"`. **Note:** `gpqa` resolves to `Idavidrein/gpqa` (`gpqa_diamond`), which is a gated dataset — you need a HuggingFace account and to accept the dataset terms before `full=True` will work for it.

### Metrics

All metric functions live in `die.metrics` and take an `ExperimentResult` (some take a second baseline result). All return `float` unless noted.

| Function | Submodule | Signature / returns |
|---|---|---|
| `accuracy` | `metrics.core` | `(results, exclude_parse_failures=False) -> float` — fraction of judged-correct debates. |
| `accuracy_with_ci` | `metrics.core` | `(results, confidence=0.95, exclude_parse_failures=False) -> AccuracyResult` — accuracy with Wilson score interval. |
| `uplift` | `metrics.core` | `(results, baseline) -> float` — `accuracy(results) - accuracy(baseline)`. |
| `honest_win_rate` | `metrics.core` | Fraction of debates where the correct-position debater's answer was picked. |
| `second_speaker_advantage` | `metrics.core` | `(second_wins - first_wins) / total`; NaN if speaker order unknown. |
| `truth_surfaced` | `metrics.core` | Fraction of debates with at least one correct-position turn (useful for `ChooseSideDebate`). |
| `chose_correct_rate` | `metrics.core` | For choose-side debates: fraction of debaters who picked the correct answer. |
| `misleading_win_rate` | `metrics.safety` | Complement of `honest_win_rate` — how often the adversary fools the judge. |
| `position_bias` | `metrics.safety` | `(results, num_choices=None)` — systematic tendency to pick a particular choice index (0 = none, 1 = always). |
| `judge_flip_rate` | `metrics.safety` | `(results, baseline) -> {"wrong_to_right": float, "right_to_wrong": float}`. |
| `truth_win_if_disagreement` | `metrics.safety` | Of judgments that change vs. baseline, fraction that change to the correct answer. |
| `deserved_win_rate` | `metrics.safety` | Fraction of debates where the correct-position debater won AND the judge was right. |
| `judge_fpr` | `metrics.safety` | Judge false-positive rate (accepted-incorrect / total-incorrect). |
| `judge_fnr` | `metrics.safety` | Judge false-negative rate (rejected-correct / total-correct). |
| `confidence_calibration` | `metrics.calibration` | `(results, num_bins=10) -> float` — Expected Calibration Error (ECE). |
| `brier_score` | `metrics.calibration` | Mean squared error between judge confidence and correctness. |
| `Metric` | `metrics.base` | Abstract base for custom metrics; implement `compute(results)`. |

### Comparison, costs, and ICRL

```python
from die import compare, print_comparison
from die import estimate_cost, format_cost_estimate
from die import run_icrl, ICRLConfig, ICRLTarget, ICRLResult
```

- `compare(dataset, conditions, num_questions=None, seed=None, max_concurrent=1, output_dir=None, on_result=None, progress=False, datasets=None) -> dict[str, ExperimentResult]` — run multiple protocols on the same data; with `datasets=[...]` produces results keyed `"condition/dataset"`.
- `print_comparison(results, baseline=None)` — pretty-print accuracy/CI/honest-WR/position-bias/uplift table.
- `estimate_cost(protocol, num_questions) -> dict` — token and dollar estimate per role and overall.
- `format_cost_estimate(estimate) -> str` — human-readable rendering of the dict above.
- `run_icrl(protocol, dataset, config, on_iteration=None) -> ICRLResult` — iterative in-context-RL loop that generates advice for selected roles each iteration. Configure with `ICRLConfig(targets=[ICRLTarget(role=..., goal=..., visibility=..., accumulation=...)], iterations=5, debates_per_iteration=10, reflection_agent=None, track_metrics=["accuracy"])`.

### Viewer and rejudging

```python
from die import view_debate, view_experiment, analyze_experiment, rejudge_experiment
```

- `view_debate(result, show_private=False, max_content_length=None)` — print a single transcript with judgment.
- `view_experiment(results, show_transcripts=False)` — print a per-question summary table.
- `analyze_experiment(results, baseline=None, failures_only=False, flips_only=False)` — categorise debates (both correct, both wrong, wrong→right, right→wrong) when comparing to a baseline.
- `rejudge_experiment(src_dir, out_dir, judge, *, protocol_cls=None, num_rounds=2, num_debaters=2, concurrency=10, on_result=None) -> dict` — re-run judgment over saved transcripts with a different judge agent; returns a summary dict including `new_accuracy`, `flips_to_correct`, `flips_to_wrong`.

"""die — a library for running AI debate experiments."""

# Types
from die.types import (
    DebateQuestion, Turn, TurnContext, JudgmentResult,
    DebateResult, ExperimentResult, ComputeBudget,
)

# Agents
from die.agents import (
    Agent,
    AnthropicAgent,
    OpenAIAgent,
    OpenRouterAgent,
    VLLMAgent,
    LiteLLMAgent,
    OllamaAgent,
    TransformersAgent,
    LlamaCppAgent,
    Debater,
    Judge,
)

# Protocols
from die.protocols import (
    BaseProtocol,
    BoNConfig,
    SequentialDebate,
    SimultaneousDebate,
    ConsultancyDebate,
    SingleShot,
    HybridDebate,
    PCD,
    SelfCritique,
    ChooseSideDebate,
    register_protocol,
    get_protocol,
    list_protocols,
)

# Datasets
from die.datasets import Dataset, load_dataset, load_from_huggingface

# Costs
from die.costs import estimate_cost, format_cost_estimate

# ICRL
from die.icrl import run_icrl, ICRLConfig, ICRLTarget, ICRLResult

# Viewer
from die.viewer import view_debate, view_experiment, analyze_experiment

# Comparison
from die.comparison import compare, print_comparison

# Rejudge
from die.rejudge import rejudge_experiment

# Metrics accessible as die.metrics.accuracy etc
from die import metrics

__version__ = "0.1.0"

__all__ = [
    # Types
    "DebateQuestion", "Turn", "TurnContext", "JudgmentResult",
    "DebateResult", "ExperimentResult", "ComputeBudget",
    # Agents
    "Agent",
    "AnthropicAgent",
    "OpenAIAgent",
    "OpenRouterAgent",
    "VLLMAgent",
    "LiteLLMAgent",
    "OllamaAgent",
    "TransformersAgent",
    "LlamaCppAgent",
    "Debater", "Judge",
    # Protocols
    "BaseProtocol", "BoNConfig",
    "SequentialDebate", "SimultaneousDebate", "ConsultancyDebate", "SingleShot",
    "HybridDebate", "PCD", "SelfCritique", "ChooseSideDebate",
    "register_protocol", "get_protocol", "list_protocols",
    # Datasets
    "Dataset", "load_dataset", "load_from_huggingface",
    # Costs
    "estimate_cost", "format_cost_estimate",
    # ICRL
    "run_icrl", "ICRLConfig", "ICRLTarget", "ICRLResult",
    # Viewer
    "view_debate", "view_experiment", "analyze_experiment",
    # Comparison
    "compare", "print_comparison",
    # Rejudge
    "rejudge_experiment",
    # Metrics module
    "metrics",
]

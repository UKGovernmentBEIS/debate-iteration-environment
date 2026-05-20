from abc import ABC, abstractmethod

from die.types import ExperimentResult


class Metric(ABC):
    """Base class for custom metrics."""

    @abstractmethod
    def compute(self, results: ExperimentResult) -> float | dict:
        """Compute the metric over experiment results."""
        ...

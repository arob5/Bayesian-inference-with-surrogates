"""The emulator interface: a predictive model of a function f: R^d -> R^q."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeAlias

from uncprop.utils.types import ArrayLike
from uncprop.methods.probability.distribution import Distribution

# predictive distribution of a surrogate at set of inputs
PredDist: TypeAlias = Distribution


class Surrogate(ABC):
    """
    A surrogate model for a function f: R^d -> R^q, represented by its
    predictive distribution. For a set of m inputs x, `predict(x)` returns a
    Distribution over the values of f at those inputs.
    """

    @abstractmethod
    def predict(self, x: ArrayLike, **kwargs) -> PredDist:
        """Return the predictive distribution of f at the inputs x."""
        pass

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Dimension d of the input space."""
        pass

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Number q of outputs."""
        pass

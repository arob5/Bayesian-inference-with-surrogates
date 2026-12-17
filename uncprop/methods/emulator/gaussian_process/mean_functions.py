"""Mean functions for gpjax GPs."""
import typing as tp

from jaxtyping import Num
from gpjax.typing import ScalarFloat, Float, Array
from gpjax.parameters import Parameter, Real
from gpjax.mean_functions import AbstractMeanFunction
import jax.numpy as jnp


class LinearMeanFunction(AbstractMeanFunction):
    """
    Note that the batch output dimension is defined as the leading dimension,
    but the output of evaluating the mean function puts the batch dimension
    last. This is to align with the batch GP conventions in fitting.py
    """
    def __init__(
        self,
        intercept: tp.Union[ScalarFloat, Float[Array, " O"], Parameter] = 0.0,
        slope: tp.Union[ScalarFloat, Float[Array, " O D"], Parameter] = 0.0
    ):
        if isinstance(intercept, Parameter):
            self.intercept = intercept
        else:
            self.intercept = Real(jnp.array(intercept))

        if isinstance(slope, Parameter):
            self.slope = slope
        else:
            self.slope = Real(jnp.array(slope))

    def __call__(self, x: Num[Array, "N D"]) -> Float[Array, "N O"]:
        return self.intercept.get_value() + jnp.dot(x, self.slope.get_value().T)
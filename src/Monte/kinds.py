import numpy as np
from typing import Any 
from collections.abc import Callable



class Normal:
    """Represent a normal distribution."""

    def __init__(self, mean: float, std: float) -> None:
        """Initialize the distribution with a mean and standard deviation."""
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator) -> float:
        """Draw a random sample from the normal distribution."""
        return rng.normal(self.mean, self.std)


class Uniform:
    """Represent a uniform distribution."""

    def __init__(self, low: float, high: float) -> None:
        """Initialize the distribution with lower and upper bounds."""
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        """Draw a random sample from the uniform distribution."""
        return rng.uniform(self.low, self.high)


class Poisson:
    """Represent a Poisson distribution."""

    def __init__(self, lam: float) -> None:
        """Initialize the distribution with a rate parameter lambda."""
        self.lam = lam

    def sample(self, rng: np.random.Generator) -> int:
        """Draw a random sample from the Poisson distribution."""
        return int(rng.poisson(self.lam))
    
class Constant:
    """Represent a constant value."""

    def __init__(self, value: float) -> None:
        """Initialize the constant with a fixed value."""
        self.value = value

    def sample(self, rng: np.random.Generator) -> float:
        """Return the constant value."""
        return self.value


class Empirical:
    """Represent an empirical distribution based on observed values."""

    def __init__(self, values: list[float]) -> None:
        """Initialize the distribution with a list of observed values."""
        self.values = values

    def sample(self, rng: np.random.Generator) -> float:
        """Randomly select one value from the observations."""
        return float(rng.choice(self.values))
    
class RandomInput:
    """Basic class for representing random variables""" 
    def sample(self, rng: np.random.Generator) -> Any:
        ... # leave unspecified - this is going to be different across different kinds of inputs
    
class Model(RandomInput): # By putting `RandomInput` in () we indicate to python that `Model` must follow its blueprint
                          # This is called "inheritance"; `Model` is now a daugther class of `RandomInput`
                          #   and we can use `RandomInput` when we type hint it. 
    def __init__(self, model: Callable[[np.random.Generator], Any]) -> None:
        self.model = model # store the function as an attribute

    def sample(self, rng: np.random.Generator) -> Any:
        return self.model(rng) # when asking for a random number, return call the provided model function


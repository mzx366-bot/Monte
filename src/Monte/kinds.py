import numpy as np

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
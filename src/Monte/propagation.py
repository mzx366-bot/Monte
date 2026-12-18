import numpy as np
from collections.abc import Callable



def propagate(rng: np.random.Generator, inputs: list[tuple], function: Callable, n_samples: int)-> np.ndarray:
        """ Propagate uncertainties using Monte Carlo sampling.
    Arguments:
        rng: Random number generator.
        inputs: Speciffications of the input distributions.
        function: Function that combines the sampled inputs.
        n_samples: Number of samples to generate.
    Returns:
        Array containing the propagated values"""
        
        results = []

        for item in inputs:
            distribution = item[0]

            if distribution == "constant":
                values = np.full(n_samples, item[1])

            elif distribution == "normal":
                distribution, mu, sigma = item
                values = rng.normal(mu, sigma, n_samples)
            
            elif distribution == "poisson":
                distribution, lam = item
                values = rng.poisson(lam, n_samples)

            elif distribution == "empirical":
                distribution, data = item
                values = rng.choice(data, n_samples)
            
            elif distribution == "uniform":
                distribution, low, high = item
                values = rng.uniform(low, high, n_samples)
                
            else:
                raise ValueError(f"Unknown distribution: {distribution}")
            results.append(values)
        
        propagated_values = function(*results)
        return propagated_values


class Normal:
    def __init__(self, mean: float, std: float) -> None:
        self.mean = mean
        self.std = std

    def sample(self, rng: np.random.Generator) -> float:
        return rng.normal(self.mean, self.std)
    
class Uniform:
    def __init__(self, low: float, high: float) -> None:
        self.low = low
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        return rng.uniform(self.low, self.high)
    
class Poisson:
    def __init__(self, lam: float) -> None:
        self.lam = lam

    def sample(self, rng: np.random.Generator) -> int:
        return int(rng.poisson(self.lam))
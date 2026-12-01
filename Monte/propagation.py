import numpy as np
from collections.abc import Callable



def propagate(rng: np.random.Generator, inputs: list, function: Callable, n_samples: int):
        """ Propagate uncertainties using Monte Carlo sampling.
    Arguments:
        rng: Random number generator.
        inputs: Speciffications of the input distributions.
        function: Function that combines the sampled inputs.
        n_samples: Number of samples to generate.
    Returns:
        Array containing the propagated values"""
        
        rresults = []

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
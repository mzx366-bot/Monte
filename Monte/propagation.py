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
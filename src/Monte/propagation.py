import numpy as np
from collections.abc import Callable
from Monte.kinds import *



def propagate(rng: np.random.Generator, inputs: list[Normal | Poisson | Uniform | Empirical | Constant | Model], function: Callable, n_samples: int)-> np.ndarray:
        """ Propagate uncertainties using Monte Carlo sampling.
    Arguments:
        rng: Random number generator.
        inputs: list of classes.
        function: Function that combines the sampled inputs.
        n_samples: Number of samples to generate.
    Returns:
        Array containing the propagated values"""
        
        results = []
        
        for i in range(n_samples):
            sample_list = []
            for input in inputs:
                sample = input.sample(rng)  # <-- GENERATING RANDOM NUMBERS LOOK THE SAME _REGARDLESS_ OF THE INPUT TYPE!!
                sample_list.append(sample)
                
                propagate_values = function(*results)
                results.append(propagate_values)
        return results
    
    
   

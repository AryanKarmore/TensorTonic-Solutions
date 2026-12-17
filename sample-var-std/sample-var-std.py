import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    variance=np.var(x,ddof=1)
    std_dev=np.std(x,ddof=1)
    return {
        "variance":variance,
        "standard_deviation":std_dev
    }
import numpy as np
def simple_moving_average(values: list, window_size: int) -> list:
    """
    Returns the mean of every complete sliding window.
    """
    # Write code here
    return np.convolve(values,np.ones(window_size)/window_size, mode='valid').tolist()
from collections import Counter
import numpy as np
from scipy import stats

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    mean=np.mean(x)
    mode=stats.mode(x,keepdims=False).mode
    median=np.median(x)
    return {
        "mean":mean,
        "median":median,
        "mode":mode
    }
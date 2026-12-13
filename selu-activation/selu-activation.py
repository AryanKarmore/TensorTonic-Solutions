import math
import numpy as np
def selu(x: list) -> list:
    """
    Returns SELU values. Rounding to four decimal places is optional.
    """
    # Write code here
    x=np.asarray(x)
    return 1.0507*np.where(
        x>0,
        x,
        1.6733*(np.exp(x)-1)
    )
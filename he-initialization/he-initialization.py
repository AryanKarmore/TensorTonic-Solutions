import math

def he_initialization(W: list, fan_in: int) -> list:
    """
    Returns the weights mapped to the He uniform range.
    """
    # Write code here
    L=math.sqrt(6/fan_in)
    return [[round(w*2*L-L,4) for w in row] for row in W]
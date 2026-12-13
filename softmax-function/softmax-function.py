import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    x=np.asarray(x)
    exp_part=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return exp_part/np.sum(exp_part,axis=-1,keepdims=True)
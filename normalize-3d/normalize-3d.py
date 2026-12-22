import numpy as np

def normalize_3d(v: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as v.
    """
    # Write code here
    v=np.asarray(v)
    return v/np.maximum(np.sqrt(np.sum(v**2,axis=-1,keepdims=True)), 1e-12)
import numpy as np

def angle_between_3d(v: list, w: list) -> float:
    """
    Returns the angle as a float.
    """
    # Write code here
    v=np.asarray(v)
    w=np.asarray(w)
    return np.arccos(np.clip(np.dot(v, w)/(np.sqrt(np.sum(v**2))*np.sqrt(np.sum(w**2))), -1, 1))
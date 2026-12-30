import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T = np.asarray(T, dtype=float)
    points = np.asarray(points, dtype=float)

    if points.ndim == 1:
        ones = np.ones(1, dtype=float)
        pts = np.hstack([points, ones])
        pT = T @ pts
        return pT[:-1]
    
    n = points.shape[0]
    ones = np.ones((n, 1), dtype=float)
    pts = np.hstack([points, ones])
    pT = (T @ pts.T).T
    return pT[:, :-1]
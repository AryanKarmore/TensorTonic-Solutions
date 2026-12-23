import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T=np.array(T)
    points=np.array(points)

    single=points.ndim==1
    points=np.atleast_2d(points)

    ones=np.ones((len(points), 1))
    points=np.concatenate((points, ones),axis=1)

    ans=np.dot(points, T.T)

    if single:
        return ans[0, :3]
    return ans[:, :3]
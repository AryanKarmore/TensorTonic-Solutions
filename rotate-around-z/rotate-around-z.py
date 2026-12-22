import numpy as np

def rotate_around_z(points: list, theta: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as points.
    """
    # Write code here
    points=np.atleast_2d(np.asarray(points))
    x_dash=points[:,0]*np.cos(theta)-points[:,1]*np.sin(theta)
    y_dash=points[:,0]*np.sin(theta)+points[:,1]*np.cos(theta)
    return np.column_stack((x_dash,y_dash,points[:, 2])).squeeze()
    
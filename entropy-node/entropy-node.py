import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y=np.asarray(y)
    entropy=0
    for i in np.unique(y):
        p=np.sum(y==i)/len(y)
        entropy=entropy-p*np.log2(p)
    return float(entropy)
import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    # Write code here
    x=np.asarray(x,dtype=np.float64)
    p=np.asarray(p,dtype=np.float64)
    result=0
    for i in range(len(x)):
        result=result+x[i]*p[i]
    return result
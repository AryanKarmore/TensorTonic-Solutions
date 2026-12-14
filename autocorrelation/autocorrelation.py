import numpy as np
def autocorrelation(series: list, max_lag: int) -> list:
    """
    Returns normalized autocorrelation from lag zero through max_lag.
    """
    # Write code here
    x=np.asarray(series)
    mean=np.mean(x)
    x=x-mean
    variance=np.sum(x**2)
    if variance==0:
        return np.array([1.0]+[0.0]*max_lag)
    result=[]
    for k in range(max_lag+1):
        result.append((np.sum(x[:len(x)-k]*x[k:]))/variance)
    return result








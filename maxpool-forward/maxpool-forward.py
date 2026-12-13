import numpy as np
def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    X=np.array(X)
    H=len(X)
    W=len(X[0])
    H_out=(H-pool_size)//stride+1
    W_out=(W-pool_size)//stride+1
    result=[]
    for i in range(H_out):
        rows=[]
        for j in range(W_out):
            window=X[i*stride:i*stride+pool_size,j*stride:j*stride+pool_size]
            rows.append(np.max(window))
        result.append(rows)
    return result
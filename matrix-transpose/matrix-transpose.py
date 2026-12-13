import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    row =len(A)
    colm=len(A[0])
    arr=[[0 for _ in range(row)] for _ in range(colm)]
    for i in range(row):
        for j in range(colm):
           arr[j][i]=A[i][j]
            
            
    return arr
    
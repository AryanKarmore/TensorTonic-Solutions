import numpy as np
def simple_moving_average(values: list, window_size: int) -> list:
    """
    Returns the mean of every complete sliding window.
    """
    # Write code here
    res=[]
    for i in range(len(values)-window_size+1):
        total=0
        for j in range(i,i+window_size):
            total=total+values[j]
        res.append(total/window_size)
    return res

import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    PE=np.zeros((seq_len,d_model))
    for pos in range(seq_len):
        for i in range(d_model):
            angle=pos/(base**(2*(i//2)/d_model))
            if i%2==0:
                PE[pos,i]=np.sin(angle)
            else:
                PE[pos,i]=np.cos(angle)
    return PE


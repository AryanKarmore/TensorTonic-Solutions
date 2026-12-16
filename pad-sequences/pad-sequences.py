import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    N = len(seqs)
    L = 0

    if max_len is None:
        for seq in seqs:
            L = max(L, len(seq))
    else:
        L = max_len

    output = np.full((N,L),pad_value)

    for index, seq in enumerate(seqs):
        copy_len = min(L,len(seq))
        output[index, :copy_len] = seq[:copy_len]

    return output
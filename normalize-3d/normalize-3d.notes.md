It preserves the dimensions needed for broadcasting:

- Single vector `(3,)` → norm shape `(1,)`
- Batch `(N, 3)` → norm shape `(N, 1)`



v=np.asarray(v)

    return v/np.sqrt(np.sum(v**2,axis=-1,keepdims=True))
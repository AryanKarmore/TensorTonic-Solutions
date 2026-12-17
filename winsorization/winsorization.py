import numpy as np
def winsorize(values: list, lower_pct: float, upper_pct: float) -> list:
    """
    Returns values clipped to the interpolated percentile bounds.
    """
    lower=np.percentile(values,lower_pct)
    upper=np.percentile(values,upper_pct)
    return np.clip(values,lower,upper)
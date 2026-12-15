def double_exponential_smoothing(series: list, alpha: float, beta: float) -> list:
    """
    Returns the smoothed level at every time step.
    """
    level = series[0]
    trend = series[1]-series[0]

    result=[level]
    
    for i in range(1,len(series)):
        prev_level=level 
        level=alpha*series[i]+(1-alpha)*(prev_level+trend)
        trend=beta*(level-prev_level)+(1-beta)*trend
        result.append(level)

    return result
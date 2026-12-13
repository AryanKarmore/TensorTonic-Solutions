def differencing(series: list, order: int) -> list:
    """
    Returns the series after the requested differencing order.
    """
    for _ in range(order):
        result=[]
        for i in range(1,len(series)):
            result.append(series[i]-series[i-1])
        series=result
    return result
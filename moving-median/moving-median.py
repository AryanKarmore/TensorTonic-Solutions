def moving_median(values: list, window_size: int) -> list:
    """
    Returns the median of every complete sliding window.
    """
    # Write code here
    result = []

    for i in range(len(values)-window_size+1):
        arr=sorted(values[i:i+window_size])
        mid=window_size// 2

        if window_size%2==1:
            result.append(float(arr[mid]))
        else:
            result.append((arr[mid-1]+arr[mid]) / 2)

    return result
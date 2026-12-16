def linear_interpolation(values: list) -> list:
    """
    Returns a copy with every missing value interpolated.
    """
    result=values.copy()
    n=len(result)

    i=0
    while i<n:
        if result[i] is None:
            left=i - 1
            right=i

            while right < n and result[right] is None:
                right += 1

            if left >= 0 and right < n:
                for j in range(i, right):
                    result[j] = result[left] + (j - left) / (right - left) * (result[right] - result[left])

            i = right
        else:
            i += 1

    return result
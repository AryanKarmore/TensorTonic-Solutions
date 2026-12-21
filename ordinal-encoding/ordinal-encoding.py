def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    store={}
    i=0
    for val in ordering:
        store[val]=i
        i=i+1

    result=[]
    for val in values:
        result.append(store[val])
    return result
   
def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    hits=0

    for i in range(k):
        for j in range(len(relevant)):
            if recommended[i]==relevant[j]:
                hits=hits+1
                break

    precision=hits/k
    recall=hits/len(relevant)

    return [precision,recall]
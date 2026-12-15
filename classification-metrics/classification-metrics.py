def classification_metrics(y_true: list[int], y_pred: list[int], average: str = "micro", pos_label: int = 1) -> dict:

    classes = set(y_true)
    tp = {}
    fp = {}
    fn = {}
    support = {}

    # Calculate TP, FP, FN and support for each class
    for c in classes:
        tp[c] = 0
        fp[c] = 0
        fn[c] = 0
        support[c] = 0

        for i in range(len(y_true)):
            if y_true[i] == c:
                support[c] += 1

            if y_true[i] == c and y_pred[i] == c:
                tp[c] += 1
            elif y_true[i] != c and y_pred[i] == c:
                fp[c] += 1
            elif y_true[i] == c and y_pred[i] != c:
                fn[c] += 1

    # Accuracy
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct += 1

    accuracy = correct / len(y_true)

    # Calculate precision, recall and F1 for each class
    precision = {}
    recall = {}
    f1 = {}

    for c in classes:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] != 0 else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] != 0 else 0.0

        precision[c] = p
        recall[c] = r
        f1[c] = (2 * p * r / (p + r)) if p + r != 0 else 0.0

    # Micro averaging
    if average == "micro":
        total_tp = sum(tp.values())
        total_fp = sum(fp.values())
        total_fn = sum(fn.values())

        p = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
        r = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0

    # Macro averaging
    elif average == "macro":
        p = sum(precision.values()) / len(classes)
        r = sum(recall.values()) / len(classes)
        f = sum(f1.values()) / len(classes)

    # Weighted averaging
    elif average == "weighted":
        total_support = sum(support.values())

        p = 0
        r = 0
        f = 0

        for c in classes:
            weight = support[c] / total_support
            p += precision[c] * weight
            r += recall[c] * weight
            f += f1[c] * weight

    # Binary averaging
    elif average == "binary":
        p = precision.get(pos_label, 0.0)
        r = recall.get(pos_label, 0.0)
        f = f1.get(pos_label, 0.0)

    return {
        "accuracy": accuracy,
        "precision": p,
        "recall": r,
        "f1": f
    }
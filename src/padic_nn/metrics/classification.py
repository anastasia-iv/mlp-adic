"""Small exact-count classification metrics without a sklearn dependency."""


def classification_metrics(predictions, targets, classes=3):
    if not targets or len(predictions) != len(targets):
        raise ValueError("classification vectors must have equal, positive size")
    if any(not 0 <= x < classes for x in [*predictions, *targets]):
        raise ValueError("invalid class index")
    matrix = [[0] * classes for _ in range(classes)]
    for prediction, target in zip(predictions, targets):
        matrix[target][prediction] += 1
    f1s = []
    for label in range(classes):
        tp = matrix[label][label]
        fp = sum(matrix[i][label] for i in range(classes)) - tp
        fn = sum(matrix[label]) - tp
        f1s.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
    return {"accuracy": sum(a == b for a, b in zip(predictions, targets))/len(targets),
            "macro_f1": sum(f1s)/classes, "confusion_matrix": matrix}

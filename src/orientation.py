import numpy as np

RIGHT_CLASSES = range(1, 9)
LEFT_CLASSES = range(9, 17)
FRONT_CLASSES = [1, 2, 3, 9, 10, 11]
BACK_CLASSES = [5, 6, 7, 8, 13, 14, 15, 16]


def group_center(points, classes, group):
    mask = np.isin(classes, list(group))
    return points[mask].mean(axis=0) if mask.any() else None


def chirality(points, classes):
    points = np.asarray(points, dtype=np.float64)
    classes = np.asarray(classes)
    teeth = classes > 0
    gum = ~teeth
    if not teeth.any() or not gum.any():
        return float("nan")
    up = points[teeth].mean(axis=0) - points[gum].mean(axis=0)
    right = group_center(points, classes, RIGHT_CLASSES)
    left = group_center(points, classes, LEFT_CLASSES)
    front = group_center(points, classes, FRONT_CLASSES)
    back = group_center(points, classes, BACK_CLASSES)
    if any(x is None for x in (right, left, front, back)):
        return float("nan")
    value = np.dot(np.cross(left - right, front - back), up)
    return float(np.sign(value))

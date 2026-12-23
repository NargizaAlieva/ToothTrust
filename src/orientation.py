import numpy as np


def group_center(points, classes, group):
    mask = np.isin(classes, group)
    return points[mask].mean(axis=0) if mask.any() else None


def chirality(points, classes):
    points = np.asarray(points, dtype=np.float64)
    classes = np.asarray(classes)
    teeth = classes > 0
    gum = ~teeth
    if not teeth.any() or not gum.any():
        return float("nan")
    up = points[teeth].mean(axis=0) - points[gum].mean(axis=0)
    right = group_center(points, classes, range(1, 9))
    left = group_center(points, classes, range(9, 17))
    front = group_center(points, classes, [1, 9])
    back = group_center(points, classes, [8, 16])
    if any(x is None for x in (right, left, front, back)):
        return float("nan")
    value = np.dot(np.cross(left - right, front - back), up)
    return float(np.sign(value))

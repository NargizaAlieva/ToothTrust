import numpy as np

NUM_CLASSES = 17
RIGHT_QUADRANT = {"upper": 10, "lower": 40}
LEFT_QUADRANT = {"upper": 20, "lower": 30}


def normalize_jaw(jaw):
    name = str(jaw).strip().lower()
    if name.startswith("u"):
        return "upper"
    if name.startswith("l"):
        return "lower"
    raise ValueError(f"неизвестная челюсть: {jaw!r}")


def fdi_to_class_map(jaw):
    jaw = normalize_jaw(jaw)
    mapping = {0: 0}
    for tooth in range(1, 9):
        mapping[RIGHT_QUADRANT[jaw] + tooth] = tooth
        mapping[LEFT_QUADRANT[jaw] + tooth] = 8 + tooth
    return mapping


def class_to_fdi_map(jaw):
    return {cls: fdi for fdi, cls in fdi_to_class_map(jaw).items()}


def encode_labels(fdi_labels, jaw):
    fdi = np.asarray(fdi_labels, dtype=np.int64)
    lut = np.full(49, -1, dtype=np.int64)
    for key, cls in fdi_to_class_map(jaw).items():
        lut[key] = cls
    in_range = (fdi >= 0) & (fdi <= 48)
    out = np.where(in_range, lut[np.where(in_range, fdi, 0)], -1)
    if (out < 0).any():
        raise ValueError(f"метки не из схемы FDI для челюсти {jaw}: {np.unique(fdi[out < 0]).tolist()}")
    return out


def decode_labels(class_labels, jaw):
    back = class_to_fdi_map(jaw)
    cls = np.asarray(class_labels, dtype=np.int64)
    return np.vectorize(back.__getitem__)(cls)

from pathlib import Path

import numpy as np
import trimesh

from src.safe_pickle import load_pickle

GUM_FACE_LABEL = 17
VARIANTS = ("right_first", "left_first")
DEFAULT_VARIANT = "left_first"


def slot_to_class(slot, variant=DEFAULT_VARIANT):
    if variant == "right_first":
        return 9 - slot if slot <= 8 else slot
    if variant == "left_first":
        return 17 - slot if slot <= 8 else slot - 8
    raise ValueError(f"неизвестный вариант: {variant}")


def face_classes(face_labels, region_mapping, variant=DEFAULT_VARIANT):
    labels = np.asarray(face_labels)
    if len(region_mapping) != 17 or region_mapping[0] != -1:
        raise ValueError(f"неожиданный mapping: {region_mapping}")
    instance_to_class = {}
    for slot, instance in enumerate(region_mapping):
        if slot > 0 and instance >= 0:
            instance_to_class[instance] = slot_to_class(slot, variant)
    unknown = ~np.isin(labels, list(instance_to_class) + [GUM_FACE_LABEL])
    if unknown.any():
        raise ValueError(f"метки граней вне mapping: {np.unique(labels[unknown]).tolist()}")
    classes = np.zeros(len(labels), dtype=np.int64)
    for instance, cls in instance_to_class.items():
        classes[labels == instance] = cls
    return classes


def load_scan(root, record, jaw, variant=DEFAULT_VARIANT):
    root = Path(root)
    case = root / record["case_path"]
    stl = root / record[f"{jaw}_paths"][0]
    mesh = trimesh.load(str(stl), process=False)
    face_labels = load_pickle(case / f"{record['id']}_REGIONS_FACES_{jaw}.pkl")
    if len(mesh.faces) != len(face_labels):
        raise ValueError(f"{record['id']}: граней {len(mesh.faces)}, меток {len(face_labels)}")
    classes = face_classes(face_labels, record[f"{jaw}_region_mapping"], variant)
    return np.asarray(mesh.triangles_center), classes

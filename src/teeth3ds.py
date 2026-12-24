from pathlib import Path
import json
import zlib

import numpy as np
import pandas as pd
import trimesh
from tqdm import tqdm

from src.labels import encode_labels, normalize_jaw

PART_URLS = {
    "data_part_1.zip": "https://osf.io/download/qhprs/",
    "data_part_2.zip": "https://osf.io/download/4pwnr/",
    "data_part_3.zip": "https://osf.io/download/frwdp/",
    "data_part_4.zip": "https://osf.io/download/2arn4/",
    "data_part_5.zip": "https://osf.io/download/xrz5f/",
    "data_part_6.zip": "https://osf.io/download/23hgq/",
    "data_part_7.zip": "https://osf.io/download/u83ad/",
}
SPLIT_URL = "https://files.de-1.osf.io/v1/resources/xctdy/providers/osfstorage/?zip="


def parse_name(name):
    patient, jaw = name.rsplit("_", 1)
    return patient, normalize_jaw(jaw)


def read_split_names(raw_dir):
    raw_dir = Path(raw_dir)
    result = {"training": [], "testing": []}
    for mode in result:
        files = sorted(p for p in raw_dir.rglob(f"{mode}*.txt") if "split" in str(p).lower())
        for file in files:
            result[mode].extend(x.strip() for x in file.read_text().splitlines() if x.strip())
        result[mode] = sorted(set(result[mode]))
    return result


def patient_fold(patient, seed):
    return zlib.crc32(f"{seed}:{patient}".encode()) % 1000 / 1000.0


def assign_splits(names, test_names, val_fraction=0.1, seed=42):
    test_names = set(test_names)
    out = {}
    for name in names:
        patient, _ = parse_name(name)
        if name in test_names:
            out[name] = "test"
        elif patient_fold(patient, seed) < val_fraction:
            out[name] = "validation"
        else:
            out[name] = "train"
    return out


def find_objs(raw_dir):
    return {p.stem: p for p in Path(raw_dir).rglob("*.obj")}


def sample_vertex_labels(mesh, vertex_classes, num_points, seed):
    points, face_index = trimesh.sample.sample_surface(mesh, num_points, seed=seed)
    face_vertices = np.asarray(mesh.faces)[face_index]
    corners = np.asarray(mesh.vertices)[face_vertices]
    nearest = np.linalg.norm(corners - points[:, None, :], axis=2).argmin(axis=1)
    vertex_index = face_vertices[np.arange(len(points)), nearest]
    normals = np.asarray(mesh.face_normals)[face_index]
    return points.astype(np.float32), normals.astype(np.float32), vertex_classes[vertex_index]


def convert_scan(obj_path, jaw, num_points, seed):
    obj_path = Path(obj_path)
    mesh = trimesh.load(str(obj_path), process=False, force="mesh")
    annotation = json.load(open(obj_path.with_suffix(".json"), encoding="utf-8"))
    labels = np.asarray(annotation["labels"])
    if len(labels) != len(mesh.vertices):
        raise ValueError(f"{obj_path.name}: вершин {len(mesh.vertices)}, меток {len(labels)}")
    vertex_classes = encode_labels(labels, jaw)
    return sample_vertex_labels(mesh, vertex_classes, num_points, seed)


def prepare_teeth3ds(raw_dir, out_dir, num_points=16384, val_fraction=0.1, seed=42, limit=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_names = read_split_names(raw_dir)
    objs = find_objs(raw_dir)
    names = [n for n in sorted(set(split_names["training"]) | set(split_names["testing"])) if n in objs]
    if limit:
        names = names[:limit]
    splits = assign_splits(names, split_names["testing"], val_fraction, seed)
    rows, failed = [], []
    for name in tqdm(names):
        patient, jaw = parse_name(name)
        target = out_dir / f"{name}.npz"
        try:
            if target.exists():
                classes = np.load(target)["classes"]
            else:
                points, normals, classes = convert_scan(objs[name], jaw, num_points, seed + zlib.crc32(name.encode()) % 100000)
                np.savez_compressed(target, points=points, normals=normals, classes=classes.astype(np.int8))
        except Exception as error:
            failed.append((name, repr(error)))
            continue
        rows.append({
            "id": patient,
            "jaw": jaw,
            "split": splits[name],
            "n_teeth": int(len(np.unique(classes[classes > 0]))),
            "file": target.name,
        })
    index = pd.DataFrame(rows)
    index.to_csv(out_dir / "index.csv", index=False)
    return index, failed

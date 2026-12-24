from pathlib import Path
import json

import numpy as np
import pandas as pd
import trimesh

from src.poseidon import DEFAULT_VARIANT, face_classes
from src.safe_pickle import load_pickle

JAW_NAMES = {"maxilla": "upper", "mandible": "lower"}


def read_splits(split_file):
    splits = {}
    for line in Path(split_file).read_text().splitlines():
        if ":" not in line:
            continue
        name, ids = line.split(":", 1)
        for scan_id in ids.split(","):
            if scan_id.strip():
                splits[scan_id.strip()] = name
    return splits


def sample_scan(root, record, jaw, variant, num_points, seed):
    root = Path(root)
    case = root / record["case_path"]
    mesh = trimesh.load(str(root / record[f"{jaw}_paths"][0]), process=False)
    face_labels = load_pickle(case / f"{record['id']}_REGIONS_FACES_{jaw}.pkl")
    classes_per_face = face_classes(face_labels, record[f"{jaw}_region_mapping"], variant)
    points, face_index = trimesh.sample.sample_surface(mesh, num_points, seed=seed)
    normals = mesh.face_normals[face_index]
    return points.astype(np.float32), normals.astype(np.float32), classes_per_face[face_index]


def prepare_poseidon(root, out_dir, num_points=16384, variant=DEFAULT_VARIANT, seed=42):
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(root / "data" / "metadata.json", encoding="utf-8"))
    splits = read_splits(root / "data" / "split.txt")
    rows, failed = [], []
    for record in meta:
        for jaw in ("maxilla", "mandible"):
            if not record[f"{jaw}_paths"]:
                continue
            target = out_dir / f"{record['id']}_{jaw}.npz"
            if target.exists():
                classes = np.load(target)["classes"]
            else:
                try:
                    points, normals, classes = sample_scan(root, record, jaw, variant, num_points, seed + int(record["id"]))
                except ValueError as error:
                    failed.append({
                        "id": record["id"],
                        "jaw": jaw,
                        "error": str(error),
                        "region_mapping": [int(x) for x in record[f"{jaw}_region_mapping"]],
                    })
                    continue
                np.savez_compressed(target, points=points, normals=normals, classes=classes.astype(np.int8))
            rows.append({
                "id": record["id"],
                "jaw": JAW_NAMES[jaw],
                "split": splits.get(record["id"], "unknown"),
                "n_teeth": int(len(np.unique(classes[classes > 0]))),
                "file": target.name,
            })
    index = pd.DataFrame(rows)
    index.to_csv(out_dir / "index.csv", index=False)
    index.attrs["failed"] = failed
    (out_dir / "failed.json").write_text(json.dumps(failed, ensure_ascii=False, indent=1))
    return index

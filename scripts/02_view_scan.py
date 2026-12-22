import json
import sys

import numpy as np
import plotly.graph_objects as go
import trimesh


def main(obj_path, json_path=None):
    mesh = trimesh.load(obj_path, process=False)
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    print(f"вершин: {len(v)}, граней: {len(f)}")

    labels = np.zeros(len(v), dtype=int)
    if json_path:
        data = json.load(open(json_path, encoding="utf-8"))
        print("ключи json:", list(data.keys()))
        labels = np.asarray(data.get("labels", labels))
        print("уникальные метки:", np.unique(labels))

    fig = go.Figure(
        go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            intensity=labels, colorscale="Turbo", showscale=True,
        )
    )
    fig.update_layout(scene_aspectmode="data")
    fig.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)


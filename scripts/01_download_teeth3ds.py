import yaml
import torch_geometric
from torch_geometric.datasets import Teeth3DS

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
root = cfg["paths"]["teeth3ds"]

print("torch_geometric", torch_geometric.__version__)
help(Teeth3DS.__init__)

try:
    ds = Teeth3DS(root=root, split="sample")
    print("sample:", ds)
    d = ds[0]
    print(d)
except Exception as e:
    print("Не удалось создать датасет, смотрите help() выше:", repr(e))


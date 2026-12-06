"""Build v14-lite's model.pt from v14's by dropping the BERT part. Run from this folder:
    python make_lite.py
"""
import os

import torch

from model import Model

full = torch.load("../v14_weighted_v3data/model.pt", map_location="cpu")
sd = {k: v for k, v in full.items() if not k.startswith("bert.")}
m = Model()
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
torch.save(sd, "model.pt")
print(f"saved model.pt ({os.path.getsize('model.pt') / 1e6:.0f} MB)")
print("fingerprint:", round(float(sum(v.float().sum() for v in sd.values())), 2))

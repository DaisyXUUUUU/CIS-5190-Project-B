"""Build v15's model.pt from v14's model.pt + the RoBERTa weights trained on Colab. Run from this folder:
    python merge.py
"""
import os

import torch

from model import Model

V14 = "../v14_weighted_v3data/model.pt"
ROB = "../../pretrained/roberta/roberta_v14_full_fp16.pt"
for p in (V14, ROB):
    assert os.path.exists(p), f"missing {p}"
sd = torch.load(V14, map_location="cpu")
sd.update({"roberta." + k: v for k, v in torch.load(ROB, map_location="cpu").items()})
m = Model()
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
torch.save(sd, "model.pt")
print(f"saved model.pt ({os.path.getsize('model.pt') / 1e6:.0f} MB)")
print("fingerprint:", round(float(sum(v.float().sum() for v in sd.values())), 2))

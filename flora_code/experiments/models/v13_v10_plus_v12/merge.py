"""Build v13's model.pt from the v10 and v12 model.pt files already in the repo. Run from this folder:
    python merge.py
"""
import os

import torch

from model import Model

sd = {}
for prefix, path in [("old.", "../v10_electra_bert_minilm_nblr/model.pt"), ("new.", "../v12_v10arch_v3data/model.pt")]:
    assert os.path.exists(path), f"missing {path}"
    for k, v in torch.load(path, map_location="cpu").items():
        sd[prefix + k] = v
m = Model()
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
torch.save(sd, "model.pt")
print(f"saved model.pt ({os.path.getsize('model.pt') / 1e6:.0f} MB)")
print("fingerprint:", round(float(sum(v.float().sum() for v in sd.values())), 2))

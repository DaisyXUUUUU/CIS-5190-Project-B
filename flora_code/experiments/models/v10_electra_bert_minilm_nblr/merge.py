"""Build model.pt for this ensemble from weights already in the repo. Run from this folder:
    python merge.py
Needs:
  ../v9_minilm_nblr_ensemble/model.pt                 (fine-tuned MiniLM as lm.*, plus v7 NB-LR)
  ../../pretrained/colab_results/electra_full_fp16.pt (from Colab / Google Drive 5190_results)
  ../../pretrained/colab_results/bert_full_fp16.pt    (v10 only)
"""
import os

import torch

from model import SCALE, Model

v9 = torch.load("../v9_minilm_nblr_ensemble/model.pt", map_location="cpu")
sd = {}
for k, v in v9.items():
    sd[("minilm." + k[3:]) if k.startswith("lm.") else k] = v
for name in [n for n in SCALE if n != "minilm"]:
    path = f"../../pretrained/colab_results/{name}_full_fp16.pt"
    assert os.path.exists(path), f"missing {path}"
    for k, v in torch.load(path, map_location="cpu").items():
        sd[f"{name}.{k}"] = v
m = Model()
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
torch.save(sd, "model.pt")
print(f"saved model.pt ({os.path.getsize('model.pt') / 1e6:.0f} MB)")
print("fingerprint:", round(float(sum(v.float().sum() for v in sd.values())), 2))

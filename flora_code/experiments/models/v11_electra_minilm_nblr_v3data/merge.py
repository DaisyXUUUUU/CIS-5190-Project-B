"""Build model.pt for v11. Run from this folder:  python merge.py
Needs:
  ../v11lite_minilm_nblr_v3data/model.pt                       (MiniLM as lm.* + v7 NB-LR, both trained on v3 data)
  ../../pretrained/colab_results_v3/electra_v3_full_fp16.pt    (from Colab / Google Drive 5190_results_v3)
"""
import os

import torch

from model import Model

base = torch.load("../v11lite_minilm_nblr_v3data/model.pt", map_location="cpu")
sd = {("minilm." + k[3:]) if k.startswith("lm.") else k: v for k, v in base.items()}
path = "../../pretrained/colab_results_v3/electra_v3_full_fp16.pt"
assert os.path.exists(path), f"missing {path}"
for k, v in torch.load(path, map_location="cpu").items():
    sd["electra." + k] = v
m = Model()
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
torch.save(sd, "model.pt")
print(f"saved model.pt ({os.path.getsize('model.pt') / 1e6:.0f} MB)")
print("fingerprint:", round(float(sum(v.float().sum() for v in sd.values())), 2))

"""Step 3: merge the fine-tuned MiniLM (minilm/minilm_full.pt) and v7 NB-LR (../v7_nblr_style/model.pt) into
model.pt. MiniLM weights are stored in float16 (half the file size, identical predictions); they load back
into float32 parameters. Run from this folder:  python merge.py
"""
import torch

from model import Model

lm = torch.load("minilm/minilm_full.pt", map_location="cpu")
v7 = torch.load("../v7_nblr_style/model.pt", map_location="cpu")
sd = {"lm." + k: v for k, v in lm.items()}
sd.update(v7)
m = Model()
m.load_state_dict(sd, strict=True)
out = {k: (v.half() if k.startswith("lm.") and v.is_floating_point() else v) for k, v in m.state_dict().items()}
torch.save(out, "model.pt")
print("saved model.pt")

"""Build v16's model.pt from the RoBERTa weights trained on Colab + the NB-SVM/stacking part in this folder.
Run from this folder:
    python merge.py
"""
import os

import torch

from model import Model

ROB = "../../pretrained/v16/roberta_final_fp16.pt"
assert os.path.exists(ROB), f"missing {ROB}"
m = Model()
own = m.state_dict()
sd = {k: v for k, v in torch.load(ROB, map_location="cpu").items() if k in own}
sd.update(torch.load("nb_stack_part.pt", map_location="cpu"))
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
torch.save(sd, "model.pt")
print(f"saved model.pt ({os.path.getsize('model.pt') / 1e6:.0f} MB)")

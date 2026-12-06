"""Step 5: assemble the five trained parts into the leaderboard checkpoint and check it.

    python 5_build_model.py [--check path/to/reference/model.pt]      # parts/*.pt -> submission/model.pt

- Transformer weights are stored in fp16 (half the size, same predictions); NB-LR stays fp32.
- The checkpoint is loaded back into submission/model.py with strict=True (every key and shape must match), and a few
  headlines are predicted as a smoke test.
- With --check, every tensor is compared with a reference model.pt (e.g. the one submitted to the leaderboard).
Then evaluate with the course's script (see README):
    python eval_project_b.py --model submission/model.py --preprocess submission/preprocess.py \
        --weights submission/model.pt --csv url_train.csv
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "submission"))
from model import Model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--check", help="reference model.pt to compare with, tensor by tensor")
args = ap.parse_args()

sd = {}
for name in ["minilm", "electra", "bert", "roberta"]:
    part = torch.load(os.path.join(HERE, "parts", f"{name}.pt"), map_location="cpu")
    sd.update({f"{name}.{k}": (v.half() if v.is_floating_point() else v) for k, v in part.items()})
sd.update(torch.load(os.path.join(HERE, "parts", "nblr.pt"), map_location="cpu"))

m = Model()
m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True)
out = os.path.join(HERE, "submission", "model.pt")
torch.save(sd, out)
print(f"saved {out} ({os.path.getsize(out) / 1e6:.0f} MB, {len(sd)} tensors)")
print("smoke test:", m.predict(["trump signs executive order on tariffs", "nfl week preview picks and predictions"]))

if args.check:
    ref = torch.load(args.check, map_location="cpu")
    assert set(ref) == set(sd), f"different keys: {sorted(set(ref) ^ set(sd))[:5]}"
    bad = [k for k in sd if sd[k].dtype != ref[k].dtype or not torch.equal(sd[k], ref[k])]
    print(f"compared with {args.check}: {len(sd) - len(bad)}/{len(sd)} tensors identical" + (f"; differ: {bad[:5]}" if bad else ""))

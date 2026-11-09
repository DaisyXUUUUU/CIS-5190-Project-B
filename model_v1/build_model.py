"""Step 3: combine the two parts into the leaderboard submission (model.py + model.pt).

  python3 build_model.py            # needs linear.npz, roberta_ft/, roberta_holdout.npz

1. Stacking: logistic regression on the holdout, inputs = [RoBERTa score, NB-SVM score];
   its two weights + intercept become A, B, C in model.py. Accuracy is also reported with
   5-fold CV inside the holdout, so the stacking result is not scored on its own training rows.
2. Writes the RoBERTa tokenizer files (vocab.json, merges.txt) into model.py (zlib + base64).
3. Saves model.pt: RoBERTa weights in float16 (half the size), NB-SVM weights in float32.
4. Checks the pure-PyTorch model.py against Hugging Face on the holdout headlines: the
   token ids must be identical and the scores must agree to ~1e-3 (fp16 rounding).
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import re
import sys
import zlib

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def tokenizer_files(ft_dir: str):
    """(vocab.json text, merges.txt text) from a saved tokenizer: either the two files, or
    tokenizer.json (newer `transformers` versions only save that one)."""
    vf, mf = os.path.join(ft_dir, "vocab.json"), os.path.join(ft_dir, "merges.txt")
    if os.path.exists(vf) and os.path.exists(mf):
        return open(vf, encoding="utf-8").read(), open(mf, encoding="utf-8").read()
    bpe = json.load(open(os.path.join(ft_dir, "tokenizer.json"), encoding="utf-8"))["model"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in bpe["merges"]]
    return json.dumps(bpe["vocab"], ensure_ascii=False), "\n".join(merges)


def embed_tokenizer(ft_dir: str) -> None:
    path = os.path.join(HERE, "model.py")
    src = open(path, encoding="utf-8").read()
    for name, text in zip(("_VOCAB_B64", "_MERGES_B64"), tokenizer_files(ft_dir)):
        blob = base64.b64encode(zlib.compress(text.encode("utf-8"), 9)).decode("ascii")
        src, n = re.subn(rf"^{name} = .*$", lambda _: f'{name} = "{blob}"', src, count=1, flags=re.M)
        assert n == 1, f"{name} line not found in model.py"
    open(path, "w", encoding="utf-8").write(src)


def embed_dims(ft_dir: str) -> None:
    """Write the encoder size (base or large) from the checkpoint's config.json into model.py."""
    cfg = json.load(open(os.path.join(ft_dir, "config.json"), encoding="utf-8"))
    dims = (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["intermediate_size"])
    path = os.path.join(HERE, "model.py")
    src = open(path, encoding="utf-8").read()
    src, n = re.subn(r"^HIDDEN, LAYERS, HEADS, INTER = .*$", "HIDDEN, LAYERS, HEADS, INTER = %d, %d, %d, %d" % dims, src, count=1, flags=re.M)
    assert n == 1, "HIDDEN line not found in model.py"
    open(path, "w", encoding="utf-8").write(src)
    print(f"encoder size: hidden {dims[0]}, {dims[1]} layers, {dims[2]} heads, ffn {dims[3]}")


def main():
    ft_dir = os.path.join(HERE, "roberta_ft")
    lin = np.load(os.path.join(HERE, "linear.npz"), allow_pickle=True)
    rob = np.load(os.path.join(HERE, "roberta_holdout.npz"), allow_pickle=True)
    assert (lin["holdout_url"] == rob["holdout_url"]).all(), "holdout rows differ; rerun both training steps"
    y = rob["holdout_y"]
    S = np.column_stack([rob["holdout_score"], lin["holdout_score"]])

    # 1. stacking
    stack = LogisticRegression(C=1.0).fit(S, y)
    a, b = stack.coef_[0]
    c = stack.intercept_[0]
    cv = (cross_val_predict(LogisticRegression(C=1.0), S, y, cv=5) == y).mean()
    print(f"holdout ({len(y)} url_train rows): RoBERTa {((S[:, 0] > 0) == y).mean():.4f}, "
          f"NB-SVM {((S[:, 1] > 0) == y).mean():.4f}, stacked {(stack.predict(S) == y).mean():.4f} "
          f"(5-fold CV within holdout {cv:.4f}); corr {np.corrcoef(S.T)[0, 1]:.3f}")
    print(f"stack weights: A={a:.4f} (RoBERTa), B={b:.4f} (NB-SVM), C={c:.4f}")

    # 2. tokenizer into model.py, then (re)load it
    embed_tokenizer(ft_dir)
    embed_dims(ft_dir)
    import model as M
    importlib.reload(M)

    # 3. weights -> model.pt
    from transformers import AutoTokenizer, RobertaForSequenceClassification
    hf = RobertaForSequenceClassification.from_pretrained(ft_dir).float().eval()
    m = M.get_model()
    sd = {}
    for k, v in hf.state_dict().items():
        key = "rob." + k
        if key in m.state_dict():
            sd[key] = v.half()
    missing = [k for k in m.state_dict() if k.startswith("rob.") and k not in sd]
    assert not missing, f"weights missing from checkpoint: {missing[:5]}"
    sd["nb_weight"] = torch.from_numpy(lin["w"].astype(np.float32))
    sd["nb_bias"] = torch.tensor([float(lin["b"])])
    sd["stack"] = torch.tensor([a, b, c], dtype=torch.float32)
    out = os.path.join(HERE, "model.pt")
    torch.save(sd, out)
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.0f} MB)")

    # 4. parity check against Hugging Face
    m.load_state_dict(torch.load(out, map_location="cpu"))
    m.eval()
    texts = [__import__("preprocess").headline_text(u) for u in rob["holdout_url"]]
    tok = AutoTokenizer.from_pretrained(ft_dir)
    bad = [t for t in texts if tok(t, truncation=True, max_length=M.MAX_LEN)["input_ids"] != [m.tokenizer().bos] + m.tokenizer().ids(t)[: M.MAX_LEN - 2] + [m.tokenizer().eos]]
    print(f"tokenizer: {len(texts) - len(bad)}/{len(texts)} identical to Hugging Face" + (f"; e.g. {bad[:3]}" if bad else ""))
    with torch.no_grad():
        mine = np.concatenate([m.roberta_score(texts[i:i + 64]) for i in range(0, len(texts), 64)])
        enc = tok(texts, truncation=True, max_length=M.MAX_LEN, padding=True, return_tensors="pt")
        lg = hf.half().float()(**enc).logits.double().numpy()  # same fp16-rounded weights
        ref = lg[:, 1] - lg[:, 0]
    print(f"RoBERTa score max |diff| vs Hugging Face: {np.abs(mine - ref).max():.2e}; "
          f"same sign {np.mean((mine > 0) == (ref > 0)):.4f}")
    final = (np.array(m.predict(texts)) == y).mean()
    print(f"model.py predict() on holdout: {final:.4f}")


if __name__ == "__main__":
    main()

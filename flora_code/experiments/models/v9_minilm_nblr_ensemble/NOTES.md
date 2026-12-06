# v9 · MiniLM + NB-LR ensemble (in one Model class)

score = 0.6 × MiniLM score / 4.48 + 0.4 × v7 NB-LR score / 2.62  (> 0 → NBC)

- **MiniLM**: `sentence-transformers/all-MiniLM-L6-v2` (6-layer BERT, 384-d, 22M params), fine-tuned 2 epochs on
  headlines (AdamW, lr 5e-5 body / 1e-3 head, batch 32, 6% warmup + linear decay, class-balanced loss,
  mean pooling). The leaderboard has no `transformers`, so `model.py` implements the BERT encoder and WordPiece
  tokenizer in pure PyTorch (vocab embedded, zlib + base64). Checked against Hugging Face transformers:
  identical token ids, sentence-embedding max abs diff 1.5e-6.
- **NB-LR**: v7 unchanged (hashed word 1-2 + char_wb 2-5 grams + 5 style features).
- Scales 4.48 / 2.62 = each model's score std on the temporal holdouts.
- `model.pt` 53.6 MB (MiniLM part float16; predictions identical to float32 on 3,000 links).
- Inference: 8,000 headlines ≈ 20 s on 2 CPU cores.

| model | holdout A (2025+) | holdout B (2024 H2) | mean |
|---|---|---|---|
| v7 NB-LR + style | 0.837 | 0.818 | 0.828 |
| MiniLM, 2 epochs | 0.861 | 0.848 | 0.855 |
| **v9 ensemble (0.6 / 0.4)** | **0.872** | **0.857** | **0.865** |

MiniLM per epoch on A: 0.852 / 0.867 / 0.860 / 0.861 (overfits after 2). Ensemble weight 0.5-0.7 all ≈ same.

## Rebuild
1. Put `config.json`, `vocab.txt`, `model.safetensors` of all-MiniLM-L6-v2 in `pretrained/minilm/` (repo root).
2. `cd minilm && python build.py ../../../pretrained/minilm .`  → `model.py`, `init_state.pt`
3. `python train.py --check A` (optional, ~13 min) ; `python train.py --epochs 2 --out minilm_full.pt` (~9 min)
4. `cd .. && python merge.py` → `model.pt`

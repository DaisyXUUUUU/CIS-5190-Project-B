# v10-lite · MiniLM + ELECTRA + NB-LR ensemble (v10 without BERT)

  T = (MiniLM/4.48 + ELECTRA/4.574) / 1.96 ;  score = 0.8 T + 0.2 NB-LR/2.62   (> 0 → NBC)

Transformers fine-tuned on Colab T4 (`colab/`): lr grid {2e-5, 3e-5, 5e-5} × 1-3 epochs on both temporal holdouts;
best for both ELECTRA-base and BERT-base = lr 5e-5, 2 epochs; then trained on all 23,021 headlines (fp16 weights).

| model | A | B | mean |
|---|---|---|---|
| MiniLM-L6 | 0.861 | 0.848 | 0.855 |
| BERT-base | 0.868 | 0.843 | 0.855 |
| ELECTRA-base | 0.868 | 0.850 | 0.859 |
| v9 (MiniLM + v7) | 0.872 | 0.857 | 0.865 |
| v10-lite (ELECTRA + MiniLM + v7) | 0.878 | 0.859 | 0.868 |
| **v10 (ELECTRA + BERT + MiniLM + v7)** | **0.881** | **0.859** | **0.870** |

Transformer scores correlate 0.92-0.94 with each other, v7 only 0.85 with MiniLM, so v7 keeps adding value.
int8 dynamic quantization was tried for speed (2.3x faster) but flipped 2-6% of predictions → not used.

- model.pt: 271 MB, not in git (GitHub limit 100 MB). Rebuild with `python merge.py`.
- Inference, 8,000 links, 2 CPU cores: 155 s locally (limit 420 s). Backend speed vs local has ranged 0.5x-2x.

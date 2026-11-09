# model_v1：RoBERTa + NB-SVM（我们自己的方案）

和 model_v0（队友的 BERT 系集成）相互独立。leaderboard 只需要提交 `model.py`、`preprocess.py`、`model.pt` 三个文件。

## 模型
- **RoBERTa-base 微调**：预训练语料里有大量新闻（CC-News），分词方式（byte-level BPE）和 BERT 系不同，以后和 model_v0 融合时能互补。leaderboard 后端没有 `transformers`，所以 `model.py` 用纯 PyTorch 重写了编码器和 BPE 分词器，`build_model.py` 会检查它和 Hugging Face 的结果是否一致。
- **NB-SVM**：二值化的哈希词 1–2 gram 和字符 2–5 gram 特征，先乘朴素贝叶斯对数比，再做 logistic regression。
- **组合**：在 holdout 上拟合一个 logistic regression（stacking），输入是两个模型的分数，大于 0 判为 NBC。

## 数据
`train_full_v3.csv`（64112 条，provided + 三轮爬取）。2021–2022 年的链接权重 0.3，其余为 1（见 `data/README.md`）。
**holdout** = provided 中按 URL 哈希固定选出的 20%（942 条）。它最接近测试集，所以不参与训练，只用来选 epoch 和拟合 stacking 权重。

## 运行顺序
```
python3 train_linear.py  --data <path>/train_full_v3.csv --cv   # 1. NB-SVM（CPU，约 3 分钟）-> linear.npz
python3 train_roberta.py --data <path>/train_full_v3.csv        # 2. RoBERTa（GPU/MPS）-> roberta_ft/
python3 build_model.py                                          # 3. stacking + 打包 -> model.pt，并把分词器写进 model.py
python3 ../eval_project_b.py --model model.py --preprocess preprocess.py --csv ../url_train.csv --weights model.pt
```
`data_split.py` 是训练脚本共用的数据读取、样本权重和 holdout 划分，提交时不需要。

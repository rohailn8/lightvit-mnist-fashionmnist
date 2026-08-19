# LightViT: Vision Transformer from Scratch

A lightweight **Vision Transformer (ViT)** implemented from scratch in PyTorch, trained on **MNIST** and **FashionMNIST** for image classification. Built as part of the *Advanced Topics in Deep Learning* course at FAU Erlangen-Nürnberg.

## 📌 Overview

Vision Transformers ([Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929)) adapt the transformer architecture — originally designed for NLP — to image classification by treating image patches as a sequence of tokens. Unlike CNNs, which capture local information through convolutional kernels, ViTs use self-attention to model global relationships between patches.

This project implements **LightViT**, a compact ViT, entirely from scratch (no `timm` or pretrained ViT libraries).

## 🧠 Architecture

1. **Patch extraction** — split each 28×28 image into a 7×7 grid of patches, flattened to shape `(B, 49, 16)`
2. **Linear embedding** — project each patch to an embedding dimension `d=8`: `(B, 49, 16) → (B, 49, 8)`
3. **Classification token** — a learnable `[CLS]` token prepended to the patch sequence
4. **Positional embeddings** — sinusoidal position encodings (as in [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)), added to the token sequence
5. **Transformer encoder blocks** (×2), each consisting of:
   - LayerNorm → **Multi-Head Self-Attention (MHSA)** → residual connection
   - LayerNorm → MLP (hidden size = 4×d, GELU activation) → residual connection
6. **Classification head** — a linear layer mapping the final `[CLS]` token embedding to class logits

## 🛠️ Tech Stack
- Python, PyTorch, torchvision
- Matplotlib (accuracy visualization)
- Datasets: MNIST, FashionMNIST

## 📂 Project Structure
```
.
├── Assignment2_Transformers.ipynb   # Full notebook: model, training, LR sweep
├── README.md
└── data/                             # MNIST / FashionMNIST (downloaded at runtime)
```

## 🚀 Usage
Open and run the notebook in Jupyter or Google Colab:
```bash
pip install torch torchvision matplotlib
jupyter notebook Assignment2_Transformers.ipynb
```

The notebook will:
1. Build the `LightViT` model
2. Train and test on MNIST
3. Train and test on FashionMNIST
4. Sweep learning rates `{0.01, 0.001, 0.0001}` for both datasets and plot accuracy vs. learning rate

## ⚙️ Training Setup
| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Default learning rate | 0.005 |
| LR sweep | 0.01, 0.001, 0.0001 |
| Epochs | 5 |
| Batch size | 64 |
| Patches | 7×7 |
| Embedding dim (`d`) | 8 |
| Attention heads | 2 |
| Encoder blocks | 2 |

## 📊 Results
Test accuracy is reported for MNIST and FashionMNIST, with a learning-rate comparison plot showing which rate performs best on each dataset.

## 📚 References
- Dosovitskiy et al., *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"* ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929))
- Vaswani et al., *"Attention Is All You Need"* ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762))
- Ba et al., *"Layer Normalization"* ([arXiv:1607.06450](https://arxiv.org/abs/1607.06450))

## 🎓 Course Info
Assignment 2 — Advanced Topics in Deep Learning
Chair of Multimedia Communications and Signal Processing, FAU Erlangen-Nürnberg
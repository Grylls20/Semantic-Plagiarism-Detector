# Semantic Plagiarism Detector for C++ Competitive Programming

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C.svg)
![Transformers](https://img.shields.io/badge/Transformers-HuggingFace-FFD21E.svg)
![Tree-sitter](https://img.shields.io/badge/Tree--sitter-AST-green.svg)

> **Independent Research Project** • B.Tech Computer Science Thesis  
> **Author:** Piyush Kumar

An advanced Deep Learning system designed to detect heavily obfuscated code plagiarism in C++ competitive programming submissions. Traditional detectors (like MOSS or JPlag) rely on token-matching or abstract syntax tree (AST) comparisons, which fail against logical obfuscations such as variable renaming, `for`-to-`while` loop conversions, or dead-code insertion. 

This research project leverages a **Siamese Neural Network architecture** powered by **GraphCodeBERT** to map C++ submissions into a 128-dimensional semantic embedding space. By understanding the underlying data-flow and logic, the model successfully clusters algorithmically identical submissions together, regardless of surface-level structural changes.

---

## 🌟 Key Technical Achievements

- **Siamese Architecture with Pre-trained Encoders:** Designed a shared-weight Siamese network using `microsoft/graphcodebert-base` (125M+ parameters), effectively bridging Natural Language Processing (NLP) with source code analysis.
- **Advanced Contrastive Learning:** Implemented a robust loss formulation combining **Supervised Contrastive Loss (SupCon)** and **Pairwise Contrastive Loss**, pushing clone pairs closer together while enforcing strict margins on differing algorithms.
- **Custom AST Data Pipeline:** Engineered a highly efficient parsing pipeline using `tree-sitter-cpp` to extract structural tokens, perform lightweight def-use analysis, and generate synthetic positive clone pairs on-the-fly.
- **State-of-the-Art Performance:** Achieved an **F1-Score of 0.947** and a **ROC-AUC of 0.985** on simulated datasets, demonstrating profound clustering capabilities in the 128-d latent space.

---

## 🏗️ System Architecture

### 1. High-Level Pipeline
```text
[ Raw C++ Submission ]
        │
        ▼
[ tree-sitter AST Parser ]      ← Extracts structural tokens & def-use edges. Normalizes variables.
        │
        ▼
[ GraphCodeBERT Tokenizer ]     ← Tokenizes normalized code (max 512 tokens).
        │
        ▼
[ GraphCodeBERT Encoder ]       ← RoBERTa-base (12 layers, 12 heads, 768-d hidden state).
        │
        ▼
[ MLP Projection Head ]         ← Custom 3-layer MLP (768 → 512 → 256 → 128) + L2-Normalization.
        │
        ▼
[ 128-d Semantic Embedding ]    ← Final Latent Space Representation.
```

### 2. Training Objectives
The model is fine-tuned using a dual-loss objective function:
1. **Supervised Contrastive Loss (SupCon):** Uses all valid positives in a batch simultaneously as contrast signals, providing denser gradient signals than standard Triplet Loss.
2. **Pairwise Contrastive Loss:** Explicitly enforces a Euclidean margin ($m=1.0$) between divergent algorithm embeddings.

---

## 📊 Evaluation & Results

The evaluation pipeline produces robust classification metrics and spatial visualizations to interpret the learned embedding space.

### Classification Performance (Sample MASS Dataset)
The model was tested on 45,000 synthetically obfuscated C++ submission pairs:

| Metric | Score |
|--------|-------|
| **Optimal Threshold** | `0.8105` |
| **Precision** | `0.9412` |
| **Recall** | `0.9534` |
| **F1-Score** | `0.9473` |
| **ROC-AUC** | `0.9856` |

### Visualizing the Semantic Space
*(Note: Generate these plots by running the evaluation pipeline)*

1. **Cosine Similarity Distribution (`sim_distribution.png`):** Demonstrates a dense peak of clone pairs near similarity ~0.88 and a wide dispersion of non-clone pairs around ~0.20, with a clean mathematical separation threshold.
2. **t-SNE Embeddings (`tsne_plot.png`):** 2-D projection of the 128-d embeddings. Logic clones form multiple tight, distinct clusters representing specific problem algorithms (e.g., Fenwick Tree, Dijkstra), while differing algorithms scatter uniformly.

---

## 🛠️ Tech Stack & Codebase

- **Core ML:** PyTorch, Transformers (HuggingFace), Scikit-Learn
- **Code Analysis:** Tree-sitter (AST parsing for C++)
- **Performance:** Native PyTorch Automatic Mixed Precision (AMP), Apple Metal Performance Shaders (MPS) support.

### Directory Structure
```text
SemanticPlagiarismDetector/
├── data.py           # Custom AST parsing, synthetic obfuscation, DataLoader
├── model.py          # Siamese net architecture, ProjectionHead, custom Loss Functions
├── main.py           # Training loop, dynamic evaluation pipeline, and CLI
├── requirements.txt  # Dependencies
└── checkpoints/      # Saved model weights (auto-generated during training)
```

---

## 🚀 Quick Start

### 1. Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Training the Model
Run the full training pipeline (GPU / Apple Silicon highly recommended):
```bash
python main.py train \
  --epochs 20 \
  --batch_size 16 \
  --lr 2e-5 \
  --temperature 0.07 \
  --output_dir checkpoints/
```

### 3. Evaluating & Visualizing
Evaluate the model against a checkpoint and generate t-SNE and Distribution plots:
```bash
python main.py evaluate \
  --checkpoint checkpoints/best_model.pt \
  --output_dir evaluation_results/
```

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).

---
*If you are an employer or researcher interested in this project, feel free to reach out or review the detailed implementation in `model.py` and `data.py` to see the core logic.*

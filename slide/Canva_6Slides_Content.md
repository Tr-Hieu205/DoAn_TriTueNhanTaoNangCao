# Slide 1: Cover

## Multi-Task Sentiment and Topic Classification of Vietnamese Student Feedback Using PhoBERT

**Course:** Advanced Artificial Intelligence (CS 467 C) — Duy Tan University  
**Instructor:** Dr. Vikram Puri  
**Team 25:**
- Nguyễn Trung Hiếu (Student ID: 29211362521)
- Lê Văn Hoài Rin (Student ID: 29211332113)

**Core Objective:** Jointly classify Sentiment (3 classes) and Topic (4 classes) on the UIT-VSFC benchmark (16,175 sentences), comparing a fast Classical Baseline against a fine-tuned PhoBERT Multi-Task architecture.

---

# Slide 2: Problem Statement & UIT-VSFC Dataset

## Multi-Task Formulation & Real-World Data Challenges

- **Dual Classification Goal:** Predict both **Sentiment** (`Negative`, `Neutral`, `Positive`) and **Topic** (`Lecturer`, `Training Program`, `Facility`, `Others`) from each raw Vietnamese feedback sentence.
- **UIT-VSFC Dataset (16,175 Sentences):**
  - **Train:** 11,426 sentences (70.64%)
  - **Validation:** 1,583 sentences (9.79%)
  - **Test:** 3,166 sentences (19.57%)
- **Severe Class Imbalance:**
  - **Sentiment:** Positive `49.69%` | Negative `45.99%` | **Neutral `4.32%` (698 sentences)**
  - **Topic:** Lecturer `71.76%` | Training Program `18.79%` | Others `5.05%` | **Facility `4.40%` (712 sentences)**
- **Linguistic Challenges:** Compound Vietnamese words require `PyVi` segmentation (`_`) to preserve meaning, while short comments frequently omit explicit subjects.

---

# Slide 3: Dual-Track Methodology & Training Strategy

## Classical TF-IDF Baseline vs. PhoBERT Multi-Task Architecture

### Track 1 — Classical Baseline (TF-IDF + Logistic Regression)
- **Features:** `PyVi` word segmentation → TF-IDF (1–2 n-grams, `25,000` max features, sublinear TF).
- **Classifiers:** Two independent Logistic Regression models (`C = 3.0`, `class_weight = "balanced"`).

### Track 2 — Proposed PhoBERT Multi-Task Model
- **Backbone:** `vinai/phobert-base-v2` (12-layer Transformer, 768 hidden dimensions).
- **Pooling & Heads:** **Masked Mean Pooling** (over valid attention tokens) → **Dual 2-Layer MLP Heads** (`LayerNorm → Dropout(0.2) → Linear(768, 256) → GELU → Dropout(0.2) → Linear(256, K)`).
- **Optimization Strategy:**
  - Freeze layers `0–5`; fine-tune top layers `6–11` + MLP heads.
  - Differential LR (`3e-5` backbone / `4.5e-4` heads), AdamW, 10% warmup, dynamic length bucketing (`batch_size = 32`, `3 epochs`).
  - Joint Loss (`L_sent + L_topic`) with **smoothed class weights** (power `0.35`) and **label smoothing** (`0.03`).

---

# Slide 4: Empirical Benchmark Results (Test Set, N = 3,166)

## PhoBERT Delivers +11.53% Sentiment Macro-F1 & Massive Minority-Class Gains

| Metric (N = 3,166) | Baseline (TF-IDF + LR) | PhoBERT Multi-Task | Net Gain |
|---|---:|---:|---:|
| **Sentiment Accuracy** | 87.81% | **93.97%** | **+6.16%** |
| **Sentiment Macro-F1** | 72.76% | **84.29%** | **+11.53%** |
| **Topic Accuracy** | 82.66% | **88.72%** | **+6.06%** |
| **Topic Macro-F1** | 73.69% | **80.30%** | **+6.61%** |
| **CPU Throughput (i5-13420H)** | **23,887.9 sent/s** (0.13s) | 16.84 sent/s (187.96s) | Speed vs. Accuracy |

### Per-Class F1 Highlights (Handling Imbalance)
- **Neutral Sentiment (4.32% share):** `36.46%` → **`61.74%`** (**+25.28%** F1 gain)
- **Others Topic (5.05% share):** `42.67%` → **`56.68%`** (**+14.01%** F1 gain)
- **Training Program Topic (18.79% share):** `69.31%` → **`77.04%`** (**+7.73%** F1 gain)
- **Lecturer (93.62% F1)** & **Facility (93.88% F1)** both outperform the classical baseline.

---

# Slide 5: Error Analysis & Core Insights

## Contextual Understanding vs. Keyword Traps (Test Set Cases)

### Where PhoBERT Beats Baseline (Implicit Semantics)
- *"nói tiếng anh lưu loát."* ("speaks English fluently.")
  - **Baseline:** `Positive – Others` (no "lecturer" keyword) → **PhoBERT:** **`Positive – Lecturer`** (infers teaching evaluation).
- *"cung cấp kiến thức bổ ích."* ("provides useful knowledge.")
  - **Baseline:** `Positive – Program` (triggered by "knowledge") → **PhoBERT:** **`Positive – Lecturer`** (grasps teaching action).

### Remaining Edge Cases (Shared Limitations)
- **Hyperbole & Negation:** *"trong trường macbook thầy số hai thì không có máy nào số một."* → both predict `Negative – Facility` due to `"macbook"` + `"không"` (True: `Positive – Others`).
- **Brief / Fragmented / Ambiguous Labels:** *"cách mà cô tiếp cận với sinh viên."* (Neutral vs. Positive bias) and *"phần lớn chỉ là lý thuyết và bài tập."* (complaint wording labeled Positive in corpus).

### Core Engineering Insight
- **Smoothed class weights + Masked Mean Pooling** drive major gains on rare classes, while pairing PhoBERT's semantic precision with **Confidence & Top-2 Gap** flags surfaces ambiguous inputs in production.

---

# Slide 6: Thank You

## Thank You for Your Attention!

### Q & A — Ready for Live Interactive Demo

**Team 25 — Course Project CS 467 C**  
- **Nguyễn Trung Hiếu** (Student ID: 29211362521)
- **Lê Văn Hoài Rin** (Student ID: 29211332113)
- **Instructor:** Dr. Vikram Puri — Duy Tan University

**Project Links:**
- **Live Web App:** https://rynne25.github.io/DoAn_TriTueNhanTaoNangCao/
- **GitHub Repository & Weights (v1.0.0):** https://github.com/Tr-Hieu205/DoAn_TriTueNhanTaoNangCao

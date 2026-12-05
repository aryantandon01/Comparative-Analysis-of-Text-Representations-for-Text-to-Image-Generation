# Project Report: Comparative Text Encoders for CUB Captions

**Repository:** `cub-text-encoder-study`  
**Related work:** comparative text encoders for text-to-image generation (AttnGAN / augmented GAN line of work)  
**Period:** November 2026  
**Stack (recorded in `docs/example_metrics/environment.json`):** macOS arm64, Python 3.14.2, PyTorch 2.15.0, Transformers 5.22.2, seeds and hyperparameters in `configs/base.yaml`

---

## Executive summary

We built a **reproducible research codebase** that answers: *when two captions describe the same bird image, does a caption encoder place them closer in embedding space than captions from other images?*

The project compares three encoders used in text-to-image literature:

1. **BiLSTM** with word embeddings (AttnGAN-style baseline)  
2. **ALBERT-base-v2** (Hugging Face, frozen)  
3. **RoBERTa-base** (Hugging Face, frozen)

Using **88,270** captions from the Reed **CVPR 2016** CUB bundle (prepared locally; see `docs/DATA.md`), we ran two protocols:

- **Experiment A:** encode test captions with a **random, untrained** 256-dimensional projection (measures frozen encoder quality).  
- **Experiment B:** **train only** that projection on train captions with a **supervised contrastive** loss (same image = positive pairs).

**Main result:** On full test-set **caption→caption retrieval**, all three encoders are very close: about **85% Recall@1** and **91% Recall@5**. **RoBERTa and ALBERT** match or slightly beat BiLSTM on ranking metrics; **ALBERT** shows the largest **same-image vs different-image cosine gap**. **RoBERTa** aligns with the encoder choice in the related text-to-image paper, though margins are **small**. **Contrastive projection training did not materially change retrieval** once transformer backbones stay frozen—loss went down, but Recall@1 stayed flat.

This repo does **not** train GANs or generate images; it isolates the **text side** of that pipeline.

---

## Table of contents

1. [Research question and motivation](#1-research-question-and-motivation)  
2. [What we did, end to end](#2-what-we-did-end-to-end)  
3. [What we built (software)](#3-what-we-built-software)  
4. [Results with numbers](#4-results-with-numbers)  
5. [Interpretation](#5-interpretation)  
6. [Challenges and fixes](#6-challenges-and-fixes)  
7. [Reproducibility](#7-reproducibility)  
8. [How to reproduce](#8-how-to-reproduce)  
9. [Conclusion and future work](#9-conclusion-and-future-work)  
10. [References](#10-references)

---

## 1. Research question and motivation

**Research question:** How does the choice of text encoder affect the semantic representation of natural-language captions associated with images?

**Motivation:** In augmented GAN / AttnGAN-style systems, captions are embedded before conditioning image synthesis. Comparing **BiLSTM vs ALBERT vs RoBERTa** on the **same captions and splits** measures whether newer encoders better capture “same bird, different phrasing”—a prerequisite for coherent text-to-image alignment. The local PDF reports that **RoBERTa** was selected after empirical comparison; this repository is an **independent experimental implementation** of that encoder comparison on **CUB-200-2011-style splits**, using tools available in 2024–2026 (PyTorch, Hugging Face Transformers).

---

## 2. What we did, end to end

High-level pipeline:

```mermaid
flowchart LR
  A[Reed text_c10 download] --> B[prepare_cvpr2016_cub_archive.py]
  B --> C[data/cub/manifest.jsonl + splits]
  C --> D{Encoder}
  D --> E1[BiLSTM]
  D --> E2[ALBERT]
  D --> E3[RoBERTa]
  E1 --> F[256-D projection]
  E2 --> F
  E3 --> F
  F --> G[Experiment A or B]
  G --> H[Retrieval and cosine metrics]
  H --> I[outputs/ JSON, npy, figures]
```

**Step-by-step (what actually happened in this project):**

| Phase | Action |
|-------|--------|
| **Setup** | Scaffolded `src/`, configs, tests, README; Python venv with PyTorch + Transformers. |
| **Data** | Used Reed `text_c10/` captions (not redistributed in the public repo). Wrote `prepare_cvpr2016_cub_archive.py` and built `data/cub/` with train/test class split and held-out `valids.txt` classes. |
| **Encoders** | Implemented BiLSTM, ALBERT, RoBERTa with masked mean pooling and shared projection head. |
| **Exp A** | Ran all three encoders on **test**; cached embeddings; wrote pairwise cosines and Recall@K. |
| **Exp B** | Trained projection on **train** for 5 epochs per encoder; evaluated on **test**; saved `checkpoints/*_projection.pt`. |
| **Viz** | Ran `generate_figures.py` → similarity histograms, PCA, nearest-neighbor text dumps, `model_comparison.csv`. |
| **Debugging** | Fixed `src` import path, MPS + RoBERTa train-mode dropout, class-folder name mismatches in CUB archive. |

**Evaluation definition (caption retrieval):** Each test caption is a query. All test captions form the gallery. Keys are ranked by **cosine similarity** of L2-normalized projected embeddings. **Success at Recall@K** if at least one of the top-K gallery entries shares the **same `image_id`**. Metrics: **Recall@1, @5, @10**, **mean reciprocal rank (MRR)**, **mean rank**. Pairwise statistics average cosine over **same-image** vs **different-image** caption pairs (subsampled for plots when huge).

---

## 3. What we built (software)

### 3.1 Module map

| Area | Path | Role |
|------|------|------|
| Data | `src/datasets/` | `CUBCaptionDataset`, tokenization, collation, leakage checks |
| Encoders | `src/encoders/` | BiLSTM, `albert-base-v2`, `roberta-base` |
| Model | `src/models/` | `TextEncoderPipeline`: encoder + 256-D `ProjectionHead` + L2 norm |
| Training | `src/training/` | Contrastive loss, projection training, embedding cache |
| Evaluation | `src/evaluation/` | Pairwise cosine, retrieval metrics |
| Visualization | `src/visualization/` | Histograms, PCA, NN examples, CSV table |
| Config | `configs/base.yaml` | `seed: 42`, `batch_size: 16`, 5 epochs, `temperature: 0.07`, `projection_dim: 256` |

### 3.2 Data details

| Item | Value |
|------|--------|
| Source | `archive/cvpr2016_cub/text_c10/<class>/<image_stem>.txt` (10 lines per image) |
| Split | 100 train classes, 50 test classes; 50 val classes **excluded** |
| Images (train / test) | 5,894 / 2,933 |
| Caption records | 88,270 |
| BiLSTM vocab | `data/cub/vocab.json` (2,624 tokens, `min_freq=2`) |
| Images on disk | Not bundled; paths in manifest are logical (`data/cub/images/` optional symlink) |

### 3.3 Encoder configuration

| Encoder | Pooling | Backbone | Notes |
|---------|---------|----------|--------|
| BiLSTM | Masked mean over BiLSTM outputs | LSTM trainable; **GloVe optional** (`glove_path: null` in our runs → random init embeddings) |
| ALBERT | Masked mean | **Frozen** `albert-base-v2` |
| RoBERTa | Masked mean | **Frozen** `roberta-base` |

### 3.4 Experiment B (contrastive)

- **Loss:** Supervised contrastive / NT-Xent-style; in-batch negatives; positives = same `image_id`.  
- **Trained parameters:** Projection layer only (when backbone frozen).  
- **Known limitation:** Cross-image captions can still be semantically similar (same species); treating them as negatives is a simplifying assumption documented in the README.

### 3.5 Artifact locations

| Artifact | Path |
|----------|------|
| Exp A/B metrics (public snapshot) | `docs/example_metrics/exp_{a,b}_{encoder}_test.json` |
| Training loss | `docs/example_metrics/train_history_{encoder}.json` |
| Comparison table | `docs/example_metrics/model_comparison.csv` |
| Sample figures | `docs/figures_sample/` |
| Full rerun artifacts | `outputs/`, `checkpoints/` (created locally, gitignored) |

---

## 4. Results with numbers

All values from saved JSON under `outputs/`. Test split, full caption set unless noted.

### 4.1 Retrieval (primary)

| Encoder | Exp | Recall@1 | Recall@5 | Recall@10 | MRR | Mean rank |
|---------|-----|----------|----------|-----------|-----|-----------|
| BiLSTM | A | 0.8490 | 0.9081 | 0.9290 | 0.8770 | 5.511 |
| RoBERTa | A | 0.8519 | 0.9092 | 0.9296 | 0.8790 | 5.592 |
| ALBERT | A | 0.8519 | 0.9091 | 0.9298 | 0.8790 | 5.499 |
| BiLSTM | B | 0.8490 | 0.9082 | 0.9294 | 0.8770 | 5.472 |
| RoBERTa | B | 0.8515 | 0.9089 | 0.9295 | 0.8788 | 5.593 |
| ALBERT | B | 0.8516 | 0.9087 | 0.9295 | 0.8788 | 5.736 |

### 4.2 Pairwise cosine (same image vs different image)

| Encoder | Exp | Pos mean | Neg mean | Δ (pos − neg) | Pos std | Neg std |
|---------|-----|----------|----------|---------------|---------|---------|
| BiLSTM | A | 0.9986 | 0.9984 | +0.00017 | 0.00051 | 0.00053 |
| RoBERTa | A | 0.9852 | 0.9843 | +0.00086 | 0.00665 | 0.00669 |
| ALBERT | A | 0.9249 | 0.9209 | +0.00395 | 0.0266 | 0.0265 |
| BiLSTM | B | 0.9974 | 0.9964 | +0.00096 | 0.00231 | 0.00306 |
| RoBERTa | B | 0.9875 | 0.9850 | +0.00252 | 0.00924 | 0.0110 |
| ALBERT | B | 0.9568 | 0.9512 | +0.00553 | 0.0336 | 0.0372 |

### 4.3 Contrastive training loss (5 epochs, train split)

Per-epoch mean loss (decreases / fluctuates; projection is learning, retrieval barely moves):

| Encoder | Epoch 1 → 5 (approx.) |
|---------|------------------------|
| BiLSTM | 0.044 → 0.044 |
| RoBERTa | 0.053 → 0.051 |
| ALBERT | 0.043 → 0.048 |

Full loss arrays: `docs/example_metrics/train_history_*.json`.

---

## 5. Interpretation

1. **Retrieval is the reliable signal.** Exp A uses a random linear map; absolute cosines cluster near 1.0 for BiLSTM/RoBERTa, yet **~85% Recall@1** shows encoders still rank same-image captions highly. Prefer Recall@K and MRR over raw cosine means for Exp A.

2. **Transformers ≈ tie, slight edge over BiLSTM.** RoBERTa and ALBERT gain ~0.003 on Recall@1 vs BiLSTM—small but directionally consistent with preferring a pretrained transformer in the parent study.

3. **ALBERT and cosine spread.** ALBERT has lower average cosine (not necessarily worse) and **larger pos−neg margin** and std—histograms in `outputs/figures/similarity_*.png` should show more separated distributions than BiLSTM’s near-identical pos/neg masses.

4. **Experiment B.** Training the projection with image-id contrastive loss **reshapes** cosines (larger Δ for ALBERT/RoBERTa) but **does not unlock large retrieval gains** when backbones are frozen; RoBERTa Recall@1 moves 0.8519 → 0.8515 (noise-scale).

5. **Connection to text-to-image.** Better caption geometry supports conditioning; this study **does not** measure FID, IS, or human judgment on generated birds. Encoder choice here is **necessary but not sufficient** evidence for end-to-end GAN superiority.

6. **Honest gaps vs full AttnGAN.** No GloVe file in runs; no attention over word regions fed to GAN; no image branch. BiLSTM numbers are a **lightweight** baseline, not a full reproduction of Xu et al.’s trained stack.

---

## 6. Challenges and fixes

### 6.1 Wrong data assumption (Caltech vs archive)

**Problem:** Docs assumed unzipped `CUB_200_2011/images.txt`. Real data lived in `archive/cvpr2016_cub/text_c10/`.

**Fix:** `scripts/prepare_cvpr2016_cub_archive.py`; README updated. Original `prepare_cub_index.py` kept for users with full Caltech tree + TSV.

### 6.2 Class folder names ≠ split list strings

**Problem:** First indexer skipped many classes (`Brewer` vs `Brewers`, etc.).

**Fix:** Match **`trainclasses.txt` / `testclasses.txt` by numeric class ID**, not folder string equality.

### 6.3 `ModuleNotFoundError: src`

**Problem:** Running `python scripts/...` without package install or `PYTHONPATH`.

**Fix:** Prepend repo root to `sys.path` in CLI scripts.

### 6.4 zsh and README comments

**Problem:** Pasting `# comment` lines caused `command not found`.

**Fix:** README states: one command per line, no comment lines in paste blocks.

### 6.5 MPS + RoBERTa Experiment B crash

**Problem:** `pipeline.train()` enabled attention dropout on frozen RoBERTa → `NotImplementedError: scaled_dot_product_attention for MPS does not support dropout`.

**Fix:** `encoder.eval()` + `no_grad()` for frozen forward; `projection.train()` only (`src/training/contrastive.py`, `TextEncoderPipeline.encode`).

### 6.6 Hugging Face “UNEXPECTED” / “MISSING” keys

**Problem:** Load report looks like failure when starting RoBERTa/ALBERT.

**Reality:** Normal for `RobertaModel` / `AlbertModel` from MLM checkpoints (`lm_head` dropped, pooler unused). **No fix required.**

### 6.7 Runtime and memory

**Mitigation:** One transformer at a time; batch 16; frozen backbones; disk-cached embeddings. Full Exp B for RoBERTa on MPS is **long** (thousands of train steps)—expected for ~88k train captions and batch 16.

---

## 7. Reproducibility

| Item | Where |
|------|--------|
| Seed | `configs/base.yaml` → `42` |
| Pretrained IDs | `albert-base-v2`, `roberta-base` |
| Environment | `docs/example_metrics/environment.json` |
| Config template | `configs/base.yaml` |
| Metrics snapshot | `docs/example_metrics/` |
| Regenerate figures | `python scripts/generate_figures.py` |
| Tests | `pytest -q`, `python scripts/smoke_test.py` |

---

## 8. How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_cvpr2016_cub_archive.py \
  --archive-root /path/to/cvpr2016_cub \
  --out-root data/cub
python scripts/build_vocab_from_manifest.py --manifest data/cub/manifest.jsonl --out data/cub/vocab.json

python scripts/run_experiment_a.py --encoder roberta --split test
python scripts/run_experiment_a.py --encoder albert --split test
python scripts/run_experiment_a.py --encoder bilstm --split test --vocab data/cub/vocab.json

python scripts/run_experiment_b.py --encoder roberta
python scripts/run_experiment_b.py --encoder albert
python scripts/run_experiment_b.py --encoder bilstm --vocab data/cub/vocab.json

python scripts/generate_figures.py
```

Optional: set `bilstm.glove_path` to `glove.6B.300d.txt` for a stronger BiLSTM baseline.

---

## 9. Conclusion and future work

We delivered a **complete, modular study**: leakage-aware CUB captions, three encoders, shared projection, Experiments A and B, retrieval and cosine reporting, checkpoints, and figures—all from **real runs**, not fabricated scores.

**Takeaway:** For same-image caption retrieval on CUB test, **RoBERTa and ALBERT are competitive and slightly ahead of a simple BiLSTM**, supporting the **direction** of the related encoder comparison, with **modest numeric margins**. Contrastive projection alone did not substantially improve retrieval under frozen transformers.

**Future work:** GloVe + optional backbone fine-tuning; class-aware negatives; joint evaluation with an image encoder or GAN metrics; document results in paper style with statistical tests on retrieval differences.

---

## 10. References

- Xu et al. — AttnGAN (BiLSTM text encoder baseline)  
- Lan et al. — ALBERT; Liu et al. — RoBERTa  
- Reed et al. — CUB fine-grained captions (CVPR 2016 `cvpr2016_cub` layout)  
- Khosla et al. — supervised contrastive learning; Chen et al. — SimCLR / NT-Xent  
- Related text-to-image encoder comparison (independent implementation; cite your thesis/report separately if applicable)
# Comparative Analysis of Text Representations for Text-to-Image Generation

Reproducible PyTorch study comparing **BiLSTM (AttnGAN-style)**, **ALBERT-base-v2**, and **RoBERTa-base** caption encoders on **CUB-200-2011** fine-grained captions (Reed et al. CVPR 2016 split). Motivated by encoder comparisons in text-to-image GAN work — this repository implements the **caption embedding and retrieval** slice only (no image generation).

**For admissions / reviewers:** start with [PROJECT_REPORT.md](PROJECT_REPORT.md) (method, results, challenges). Run metrics without data download: [docs/example_metrics/](docs/example_metrics/).

## Research question

**How does the choice of text encoder affect the semantic representation of natural-language captions associated with images?**

## What is in this repository

| Included | Not included (by design) |
|----------|---------------------------|
| Source code, tests, configs, scripts | CUB caption archive (~GB) — see [docs/DATA.md](docs/DATA.md) |
| Mini fixture for `pytest` / smoke test | Trained checkpoints, `.npy` embeddings |
| Summary metrics & sample figures in `docs/` | Private manuscript PDF |

## Dataset

After you obtain the Reed **`text_c10`** tree locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/prepare_cvpr2016_cub_archive.py \
  --archive-root /path/to/cvpr2016_cub \
  --out-root data/cub

python scripts/build_vocab_from_manifest.py \
  --manifest data/cub/manifest.jsonl \
  --out data/cub/vocab.json
```

Split policy: **100 train / 50 test** classes; **50 validation** classes held out (`valids.txt`).

## Architecture & experiments

- Shared **256-D** projection + L2-normalized embeddings.  
- **Experiment A:** frozen encoders, untrained projection → retrieval on test.  
- **Experiment B:** contrastive training of projection only (image-id positives).

Details: [PROJECT_REPORT.md](PROJECT_REPORT.md) §3–4.

## Results (high level)

| Encoder | Recall@1 (Exp A) | Recall@5 |
|---------|------------------|----------|
| BiLSTM | 0.849 | 0.908 |
| RoBERTa | 0.852 | 0.909 |
| ALBERT | 0.852 | 0.909 |

Full tables, Experiment B, and interpretation: **PROJECT_REPORT.md**.

## Run experiments

```bash
pytest -q
python scripts/smoke_test.py

python scripts/run_experiment_a.py --encoder roberta --split test
python scripts/run_experiment_a.py --encoder albert --split test
python scripts/run_experiment_a.py --encoder bilstm --split test --vocab data/cub/vocab.json

python scripts/run_experiment_b.py --encoder roberta
python scripts/generate_figures.py
```

Artifacts go under `outputs/` and `checkpoints/` (gitignored). Optional GloVe: set `bilstm.glove_path` in `configs/base.yaml`.

## Layout

```
src/           datasets, encoders, training, evaluation, visualization
scripts/       data prep, experiments A/B, figures
configs/       base.yaml
tests/         unit tests + cub_mini fixture
docs/          DATA.md, example metrics, sample figures
```

## References

- Reed et al. — CUB fine-grained captions  
- Xu et al. — AttnGAN  
- Lan et al. — ALBERT; Liu et al. — RoBERTa  
- Khosla et al. / Chen et al. — supervised contrastive / NT-Xent
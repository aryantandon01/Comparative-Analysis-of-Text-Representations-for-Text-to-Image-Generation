# Dataset setup (not included in this repository)

This repo ships **code and tests only**. CUB captions and class splits are **not redistributed** here (size + licensing). To reproduce experiments:

1. Obtain **Caltech-UCSD Birds-200-2011** images/metadata if needed for paths ([CUB dataset](https://www.vision.caltech.edu/datasets/cub_200_2011/)).

2. Obtain **Reed et al. CVPR 2016** fine-grained caption bundle (`text_c10/`, class list files). Common sources in text-to-image repos (e.g. AttnGAN / StackGAN data prep scripts).

3. Place the extracted tree so it matches what `scripts/prepare_cvpr2016_cub_archive.py` expects, e.g.:
   ```text
   /path/to/cvpr2016_cub/
     text_c10/
     trainclasses.txt
     testclasses.txt
     valids.txt
   ```

4. Build the experiment index:
   ```bash
   python scripts/prepare_cvpr2016_cub_archive.py \
     --archive-root /path/to/cvpr2016_cub \
     --out-root data/cub
   python scripts/build_vocab_from_manifest.py \
     --manifest data/cub/manifest.jsonl \
     --out data/cub/vocab.json
   ```

5. Optional BiLSTM baseline: download [GloVe](https://nlp.stanford.edu/projects/glove/) `glove.6B.300d.txt` and set `bilstm.glove_path` in `configs/base.yaml`.

**Reported metrics** from our full runs are archived in `docs/example_metrics/` and summarized in [PROJECT_REPORT.md](../PROJECT_REPORT.md).
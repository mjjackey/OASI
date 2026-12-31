# Overlap-Aware Soft-InfoNCE (OASI) for Fine-Grained Emotion Classification

[![arXiv](https://img.shields.io/badge/arXiv-2612.11754-b31b1b)](https://arxiv.org/abs/2612.11754)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

[Jing Meng and Xinyu Hu, arXiv preprint (2026)](https://arxiv.org/abs/2612.11754)
| [PDF](https://arxiv.org/pdf/2612.11754)
| [DOI 10.48550/arXiv.2612.11754](https://doi.org/10.48550/arXiv.2612.11754) (registration pending per arXiv)

## Overview

A single emotion label can hide disagreement among annotators. Conventional
supervised contrastive learning treats comments with different labels as
negatives even when their annotations overlap. OASI uses the original votes
to distinguish ambiguous pairs while retaining a single prediction per comment.

## Method

A shared RoBERTa encoder represents comments and emotion descriptions.
[OASI](src/models.py) combines four components.

- **Positive reweighting.** For same-label pairs, cosine similarity between
  annotator vote distributions determines the pair weight.
- **Negative suppression.** For different-label pairs, the weight decays
  exponentially when the Jaccard overlap of raw emotion sets exceeds a threshold.
- **Group-wise normalization.** For each anchor, positive and negative weights
  are rescaled separately to preserve each group's total pair count.
- **Joint learning.** Training minimizes classification cross-entropy plus a
  weighted contrastive loss on comment representations.

## Experimental Results

[Table 2 of the preprint](https://arxiv.org/pdf/2612.11754#page=5) reports the
following GoEmotions results across five random seeds (mean ± standard deviation).

| Method | Accuracy (%) | Weighted F1 (%) | Macro-F1 (%) |
| --- | ---: | ---: | ---: |
| TACO | 65.97 ± 0.38 | 65.42 ± 0.40 | 58.23 ± 0.99 |
| AML | 66.05 ± 0.43 | 65.67 ± 0.32 | 57.19 ± 0.26 |
| **OASI** | **66.48 ± 0.18** | **65.84 ± 0.19** | **59.46 ± 0.36** |



## Repository Structure

```text
OASI/
├── configs/
│   ├── sweep_config.yaml        # Local grid search
│   └── sweep_config_hyper.yaml  # Bayesian search
├── data/goemotions/            # Annotations, splits and prepared CSVs
├── src/
│   ├── datasets.py             # Preprocessing and batching
│   ├── description.py          # Emotion label descriptions
│   ├── local_sweep.py          # Local grid runner
│   ├── main.py                 # Training and evaluation
│   ├── models.py               # Shared encoder and OASI loss
│   ├── rep_analysis.py         # Embeddings and per-class metrics
│   ├── statistics.py           # Statistical comparisons across runs
│   └── utils.py                # Arguments, seeding and early stopping
└── requirements.txt            # Python dependencies
```

## Installation

These Bash commands target Python 3.10 with Tk and an NVIDIA driver compatible
with the PyTorch CUDA 12.8 build. Dependency resolution passed a Windows Python
3.10 dry run with PyPI PyTorch 2.9.0. 

```bash
git clone https://github.com/mjjackey/OASI.git
cd OASI
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
mkdir -p output
cd src
python main.py --help
```

Run the remaining commands from `src/`. Training and evaluation require
`roberta-base` in the Hugging Face cache or network access to download it.

## Data
The original GoEmotions dataset includes [goemotions_1.csv](data/goemotions/goemotions_1.csv), [goemotions_2.csv](data/goemotions/goemotions_2.csv), and [goemotions_3.csv](data/goemotions/goemotions_3.csv). The original split includes [dev.tsv](data/goemotions/dev.tsv), [test.tsv](data/goemotions/test.tsv), and [test.tsv](data/goemotions/test.tsv).
The [prepared GoEmotions splits](data/goemotions/) contain 23,485 training,
2,956 validation and 2,984 test comments，the same as original dataset. Each example has one non-neutral target, the raw annotation labels and 27 per-emotion vote fractions. 

Verify the included CSVs without rewriting them.

```bash
python datasets.py
```

To regenerate the CSVs from the bundled ratings and TSV splits, run the
following in a fresh clone. **This overwrites the prepared files.**

```bash
python -c "from datasets import handle_dataset, handle_filter, verify_dataset; handle_dataset('goemotions'); handle_filter(); verify_dataset()"
```

## Training

**Known limitation.** The overlap calculation in [models.py](src/models.py)
combines 27 class counts with 64 sample counts at the default batch size.
The following command shows the default configuration.

```bash
python main.py --method oasi --dataset goemotions --encoder_type roberta-base \
  --seed 42 --device_id 0 --batch_size 64 --accum_iter 1 --epochs 8 \
  --lr 2e-5 --weight_decay 0.001 --patience 4 --save_dir ../output \
  --lambda_contrast 0.1 --temperature 0.07 --tau_ov 0.3 --alpha_ov 5.0
```

Training logs to Weights & Biases offline. Record the Git revision, package
versions and command for each run. Archive `../output` before repeating a run
because filenames omit settings such as learning rate.

`python local_sweep.py` runs seeds 42, 123, 777, 999, and 2025 from the
[grid configuration](configs/sweep_config.yaml). It reads only `values` lists.
The [Bayesian sweep](configs/sweep_config_hyper.yaml) is separate.

## Evaluation

Early stopping selects checkpoints by validation Macro-F1 with a minimum improvement of 0.0001 and patience of four epochs. 

To score an existing best checkpoint, use the explicit loader below. It restores `model_state_dict` and runs inference without computing the training loss.
Adjust `path` for your run. The report includes accuracy, per-class F1,
Macro-F1 and weighted F1.

```bash
python - <<'PY'
from rep_analysis import load_model, get_preds_labels
from datasets import emotion_DataSet
from utils import set_args
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
args = set_args()
tok = AutoTokenizer.from_pretrained("roberta-base")
tok.add_special_tokens({"additional_special_tokens": ["<#>"]})
path = "../output/oasi_best_seed42_lc0.1_tau0.07_tau_ov0.3_alpha_ov5.0.pt"
model = load_model(path, args, 27, tok)
test = emotion_DataSet("test", tok, args.dataset)
loader = DataLoader(test, batch_size=args.batch_size, collate_fn=test.collate)
gold, pred = get_preds_labels(model, loader, args.device)
print(classification_report(gold, pred, digits=4))
PY
```

## Citation

[Official arXiv BibTeX](https://arxiv.org/bibtex/2612.11754)

```bibtex
@misc{meng2026overlapawaresoftinfoncefinegrainedemotion,
      title={Overlap-Aware Soft-InfoNCE for Fine-Grained Emotion Classification},
      author={Jing Meng and Xinyu Hu},
      year={2026},
      eprint={2612.11754},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.11754},
}
```

## License

The code is distributed under the [Apache License 2.0](LICENSE).

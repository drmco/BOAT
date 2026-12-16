# BOAT

**BOAT** is an independently developed, decoder-only language model project focused on programming and software development.

The first milestone is a small GPT-style model whose weights are initialized randomly and trained from text data. It is not a wrapper around a hosted AI API and does not load pretrained model weights.

> **Honest scope:** the initial model is an educational/research foundation. A small model trained on a limited dataset will not match commercial coding assistants. Useful coding ability requires a large, high-quality, legally usable code corpus and substantial compute.

## Current status

- [x] Project structure and model foundation
- [x] Custom byte-level BPE tokenizer
- [x] Decoder-only Transformer with causal attention
- [x] Training loop with validation, checkpointing and gradient clipping
- [x] Text generation script
- [x] Unit tests and CI
- [ ] Curated and licensed coding corpus
- [ ] First full training run
- [ ] Benchmarking and iteration
- [ ] Hosted inference service and per-user token quotas

## Architecture

- Decoder-only GPT-style Transformer
- Learned token and position embeddings
- Pre-normalized Transformer blocks
- Causal multi-head self-attention
- GELU feed-forward layers
- Tied token embedding/output weights
- AdamW optimizer and gradient clipping
- Custom byte-level BPE tokenizer

The default configuration is deliberately small. The vocabulary size is set from the trained tokenizer when training begins.

## Repository layout

```text
boat/
├── boat/
│   ├── __init__.py
│   ├── config.py
│   ├── tokenizer.py
│   ├── model.py
│   └── train.py
├── scripts/
│   ├── train_tokenizer.py
│   └── generate.py
├── tests/
│   ├── test_model.py
│   └── test_tokenizer.py
├── data/
│   └── README.md
├── artifacts/
├── checkpoints/
├── .github/workflows/tests.yml
├── pyproject.toml
└── requirements.txt
```

## Google Colab training

Open [`notebooks/BOAT_Colab_Training.ipynb`](notebooks/BOAT_Colab_Training.ipynb) in GitHub and choose **Open in Colab** (or upload the notebook to Colab). Select a GPU runtime, upload one UTF-8 `.txt` coding corpus that you are permitted to use for model training, and record its source and license when prompted. The notebook trains from random initialization and exports `boat-training-output.zip` containing the checkpoint, tokenizer, and dataset provenance note.

The notebook's first run is a conservative baseline (256-byte vocabulary, 256-token context, 2,000 steps). It is not sufficient evidence of strong coding ability. Do not upload confidential code or secrets. The notebook does not automatically resume an interrupted run, and the starter trainer does not yet implement distributed training or a token-based benchmark suite.

## Requirements

- Python 3.10+
- PyTorch 2.2+
- A CUDA GPU is strongly recommended for training beyond tiny experiments.
- CPU is supported for tests and small smoke runs.

Install:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

## Prepare training data

Place a plain-text corpus at `data/train.txt`. Use only data you have permission to use. For coding data, preserve useful source code structure and include a mixture of languages, documentation, tests and explanations. Remove secrets, credentials, private user data and unwanted generated/vendor files.

The corpus is not included in this repository.

## Train the tokenizer

```bash
python scripts/train_tokenizer.py --input data/train.txt --vocab-size 4096
```

This writes `artifacts/tokenizer.json`.

The tokenizer starts with all 256 possible byte values and learns byte-pair merges from the supplied corpus. It can encode arbitrary UTF-8 text without an unknown-token problem.

## Train BOAT from random initialization

```bash
python -m boat.train --input data/train.txt --steps 1000
```

Useful options:

```bash
python -m boat.train --help
```

Training creates checkpoints under `checkpoints/`. The default model is intentionally modest; adjust batch size and sequence length to match available memory.

## Generate text

```bash
python scripts/generate.py --checkpoint checkpoints/boat-final.pt --prompt "def fibonacci(n):"
```

Generation uses the tokenizer saved alongside the checkpoint.

## Tests

```bash
pytest
```

## Token accounting

The planned product quota is **9,000,000 tokens per user per calendar month**. This repository currently implements model training and local generation only. It does **not** yet implement user accounts, a hosted API, or quota enforcement. Those require a separate authenticated backend and a tokenizer-aware usage ledger. The quota must count both prompt and generated tokens and be enforced server-side.

## Important limitations

- Training from scratch means the model starts with random weights. It does not inherit knowledge from another LLM.
- A small test corpus proves the pipeline runs; it does not create a capable coding assistant.
- Free cloud GPU availability, runtime and usage quotas are controlled by the provider.
- No claim is made that training or inference is unlimited.
- Checkpoints and datasets are not committed to Git.

## License

No license has been selected yet. Until one is added, do not assume this repository grants broad reuse rights.

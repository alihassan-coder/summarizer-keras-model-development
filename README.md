# PubMed summarization (seq2seq)

Neural **text summarization** for biomedical article–abstract pairs (e.g. PubMed-style data). The main pipeline trains an **encoder–decoder LSTM with attention** in TensorFlow/Keras from scratch, evaluates with **ROUGE**, and includes a **Streamlit** data browser plus **matplotlib** visualizations.

This repo grew out of hands-on experiments: training a custom seq2seq model end-to-end (including on **Google Colab** with a **Tesla T4** GPU) showed that strong engineering and honest evaluation matter as much as architecture choice. The sections below spell out **what the model is**, **how it is trained in code**, and **how that relates to a larger GPU run** (more data, longer training).

A separate **T5-Small** fine-tuning stack lives under `t5model/` for transformer-based experiments and comparison. See [`t5model/README.md`](t5model/README.md).

---

## Model architecture

| Component | Detail |
|-----------|--------|
| **Task** | Map long **articles** to short **abstracts** (seq2seq summarization). |
| **Encoder** | Word embedding → **LSTM** (`LATENT_DIM`), **return sequences** so every timestep can be attended to. |
| **Decoder** | Word embedding → **LSTM** initialized from encoder state (**teacher forcing** during training). |
| **Attention** | Keras **Attention**: decoder timesteps query encoder sequence (Bahdanau-style alignment implemented via `Attention` over encoder outputs). |
| **Output** | Concatenate decoder hidden state + attention context → **Dense(`vocab_size`, softmax)** — one distribution over the vocabulary per decoder timestep. |
| **Vocabulary** | Word-level tokenizer capped at **`VOCAB_SIZE`** (default **30,000**), with `<OOV>`, `startseq`, `endseq`-style control tokens (see `model/config.py` + `model/dataset.py`). |

Implementation: [`model/main_model.py`](model/main_model.py).

### Size and sequence shapes

| Quantity | Typical value | Notes |
|----------|----------------|--------|
| **Parameters** | **~23M+** | Depends on `vocab_size`, `EMBEDDING_DIM`, `LATENT_DIM`; confirm with `model.summary()` after `build_model()`. |
| **Encoder length** | **600** tokens | `MAX_ARTICLE_LEN` — articles padded/truncated to this length. |
| **Decoder length** | **150** tokens | `MAX_SUMMARY_LEN` — abstract side (decoder input/target). |
| **Embedding dim** | **128** | `EMBEDDING_DIM`. |
| **LSTM hidden** | **256** | `LATENT_DIM` (encoder and decoder). |

### Training objective (this repository)

| Setting | Value |
|---------|--------|
| **Optimizer** | **Adam** |
| **Loss** | **Sparse categorical crossentropy** (token-level classification at each decoder step). |
| **Metrics** | Accuracy (sparse). |
| **Callbacks** | **EarlyStopping** on `val_loss` (with validation data), **`ModelCheckpoint`** → `results/best_model.keras` (best weights). |

Defined in [`train.py`](train.py). The codebase does **not** currently register **ReduceLROnPlateau**; that callback is something you can add if you want learning-rate decay when validation loss stalls (it was used in an external **Colab** run described below).

---

## Repository defaults vs. Colab GPU experiment

Values in [`model/config.py`](model/config.py) are tuned for **local/CPU-friendly** runs (shorter epochs, smaller subsets). A **full GPU experiment** (e.g. **50K training samples**, **Tesla T4** on Colab) can use the **same architecture constants** (600 / 150 lengths, **30K** vocab, embedding 128, LSTM 256) but typically:

- Uses **more training rows** (raise `MAX_TRAIN_SAMPLES` or load the full CSV).
- Runs **longer** with GPU; wall-clock drops versus CPU.
- May add **ReduceLROnPlateau** (optional) to stabilize late training.

| | **This repo (default config)** | **Example Colab-style run (from author’s experiments)** |
|--|-------------------------------|--------------------------------------------------------|
| **Hardware** | CPU / any GPU TensorFlow sees | **Google Colab**, **Tesla T4** |
| **Train samples** | `MAX_TRAIN_SAMPLES` = **10,000** (cap) | **~50,000** (full or large slice) |
| **LR schedule** | Adam default only | Optional **ReduceLROnPlateau** in addition to early stopping |
| **Outcome** | Useful for pipeline + debugging | Longer training; quality still depends on **data** and **decoding**, not only scale |

**Takeaway:** Attention helps the decoder focus on relevant encoder positions, but **summarization quality** still hinges on **data quality**, **coverage of vocabulary**, and **evaluation** (e.g. ROUGE in `evaluate.py`) — not only parameter count or hours of training.

---

## Lessons learned (why ship the “failed” run too)

Training for hours and still seeing **weak summaries** is normal when you build seq2seq from scratch. Useful lessons from that process:

- **Seq2seq behavior** is clearer when you train and inspect outputs yourself, not only from tutorials.
- **Attention** improves long-range alignment but is **not** a substitute for clean data, enough data, or a strong baseline (e.g. a pretrained **T5** in `t5model/`).
- **Scaling training** does not automatically mean **production-ready** text; metrics and qualitative checks matter.
- **Debugging** training curves, shapes, and decoding (`evaluate.py`) is a core skill — the repo is structured so you can repeat that loop locally or on Colab.

**Next step in this repo:** fine-tune **T5** and **compare** ROUGE and qualitative samples side by side with the LSTM model — see [`t5model/README.md`](t5model/README.md).

---

## Features

- **Custom seq2seq**: Word-level tokenizer, teacher forcing, greedy decoding, Bahdanau-style attention (`model/main_model.py`).
- **Training & evaluation**: Saves `best_model.keras`, `tokenizer.pkl`, and `training_history.json`; ROUGE-1/2/L on test or validation data.
- **Data viewer**: Browse train/validation/test CSVs in the browser.
- **Figures**: Model diagram, training curves, config summary, length histograms (`results/figures/`).
- **Optional T5 path**: Hugging Face Transformers + PyTorch in `t5model/`.

---

## Requirements

- **Python** 3.10–3.12 (see `.python-version` / `pyproject.toml`)
- **[uv](https://docs.astral.sh/uv/)** (recommended) or another environment that can install dependencies from `pyproject.toml`
- **TensorFlow** 2.15–2.16 (on Windows, `tensorflow-intel` is pulled in automatically)

---

## Installation

From the repository root:

```bash
uv sync
```

Or install dependencies with your preferred tool using `pyproject.toml`.

Place your CSVs under `data/`:

- `data/train.csv`
- `data/validation.csv`
- `data/test.csv`

(Expected columns and usage are described in [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md).)

---

## Quick reference

| Command | Purpose |
|--------|---------|
| `uv run python main.py` | Print all common commands |
| `uv run python train.py` | Train; writes `results/best_model.keras`, `results/tokenizer.pkl`, `results/training_history.json` |
| `uv run python evaluate.py` | Load checkpoint, generate summaries, report ROUGE |
| `uv run streamlit run data_view/data_view.py` | Streamlit UI to inspect CSVs |
| `uv run python -m visualize.run_visualizations` | Save plots under `results/figures/` |
| `uv run python -m utils.training_time` | Estimate training duration from config |

---

## Project structure

```
seq2seq-model/
├── main.py                 # Entry point; prints commands
├── train.py                # Train the Keras seq2seq model
├── evaluate.py             # ROUGE evaluation on test/val
├── index.py                # Interactive CLI (see code for options)
├── pyproject.toml          # Dependencies (uv / PEP 621)
├── LICENSE                 # MIT License
├── README.md               # This file
├── PROJECT_GUIDE.md        # Detailed file-by-file and command reference
│
├── data/                   # train.csv, validation.csv, test.csv (you provide)
├── data_view/
│   └── data_view.py        # Streamlit data browser
│
├── model/
│   ├── config.py           # Paths, sequence lengths, batch size, epochs, …
│   ├── dataset.py          # Load CSVs, tokenizer, padded sequences
│   └── main_model.py       # build_model() — encoder–decoder + attention
│
├── visualize/
│   └── run_visualizations.py   # Figures → results/figures/
├── utils/
│   └── training_time.py    # Training time estimate from config
│
├── t5model/                # Optional: T5-Small fine-tuning (separate README)
│   └── README.md
│
└── results/                # Created by training / evaluation / visualize
    ├── best_model.keras
    ├── tokenizer.pkl
    ├── training_history.json
    └── figures/
        ├── 01_model_architecture.png
        ├── 02_training_history.png
        ├── 03_config_summary.png
        └── 04_data_lengths.png
```

For a step-by-step explanation of what each script does, see **[`PROJECT_GUIDE.md`](PROJECT_GUIDE.md)**.

---

## Suggested workflow

1. Inspect data: `uv run streamlit run data_view/data_view.py`
2. Train: `uv run python train.py`
3. Visualize: `uv run python -m visualize.run_visualizations`
4. Evaluate: `uv run python evaluate.py`

---

## Contributing

Contributions are welcome.

1. **Fork** the repository and create a **branch** for your change (`feature/…`, `fix/…`).
2. **Keep changes focused** — one logical fix or feature per pull request when possible.
3. **Match existing style** — naming, imports, and logging consistent with nearby code.
4. **Test** your changes: run training/evaluation on a small subset if config allows, or smoke-test scripts you touch.
5. **Describe** what you changed and why in the PR description.

Please open an **issue** first for large or API-changing work so direction can be agreed on.

---

## License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for the full text.

---

## Acknowledgments

- Built with **TensorFlow/Keras**, **Streamlit**, **rouge-score**, and **matplotlib**.
- Optional **T5** path uses **PyTorch** and **Hugging Face Transformers** (`t5model/`).

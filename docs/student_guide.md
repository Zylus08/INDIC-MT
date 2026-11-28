# INDIC-MT Student Guide: BPE-Dropout Robustness in English-to-Indic NMT

This guide walks you through configuring, running, visualizing, and interpreting the **INDIC-MT** benchmark, which investigates how **subword regularization (BPE-dropout)** affects translation quality and segmentation robustness for English-to-Indic neural machine translation across **Hindi (`hi`)**, **Tamil (`ta`)**, and **Bengali (`bn`)**.

---

## 1. Experimental Design (2×2 Condition Matrix)

For each language (`hi`, `ta`, `bn`) and shared BPE vocabulary size (`8000`, `16000`), INDIC-MT evaluates four conditions (`A`–`D`) defined in `src/utils/config.py`:

| Condition | Training Tokenization | Inference Tokenization | Purpose |
| :---: | --- | --- | --- |
| **A** | `canonical` (deterministic BPE) | `canonical` | Standard NMT baseline |
| **B** | `bpe_dropout` (`dropout_p = 0.1`) | `canonical` | Effect of BPE-dropout training on clean inference |
| **C** | `canonical` (deterministic BPE) | `perturbed` (`dropout_p = 0.1`) | Sensitivity of canonical model to noisy segmentation |
| **D** | `bpe_dropout` (`dropout_p = 0.1`) | `perturbed` (`dropout_p = 0.1`) | Robustness of BPE-dropout model to noisy segmentation |

Because conditions **A/C** share the `canonical` checkpoint and **B/D** share the `bpe_dropout` checkpoint, the full matrix requires **12 training runs** and **24 evaluation runs** (see `src/utils/manifest.py`).

---

## 2. Configuring Experiments (`configs/pilot.yaml` vs `configs/full.yaml`)

Experiment settings are defined in YAML and loaded into `ExperimentConfig` (`src/utils/config.py`) via `load_config(path)`.

- **`configs/pilot.yaml`** (fast iteration & pipeline verification):
  - `data.sample_size`: `20000` sentence pairs per language
  - `training.max_steps`: `2000`, `batch_tokens`: `2048`, `eval_every_steps`: `250`
- **`configs/full.yaml`** (full-scale benchmark):
  - `data.sample_size`: `100000` sentence pairs per language
  - `training.max_steps`: `20000`, `batch_tokens`: `4096`, `eval_every_steps`: `1000`

Both configs share:
- **Languages**: `["hi", "ta", "bn"]` (`hin_Deva`, `tam_Taml`, `ben_Beng` in FLORES-200)
- **Vocab sizes**: `[8000, 16000]` with `shared_vocab: true` and `special_tokens: ["<pad>", "<bos>", "<eos>", "<unk>"]`
- **Transformer architecture**: `d_model: 256`, `nhead: 4`, `num_encoder_layers: 3`, `num_decoder_layers: 3`, `dim_feedforward: 1024`, `max_seq_len: 128`, tied embeddings and output projection
- **Reproducibility**: `seed: 42` for data, training, and `perturbation_seed: 42`

To inspect the generated run manifest programmatically:

```python
from src.utils.config import load_config
from src.utils.manifest import save_experiment_manifest

cfg = load_config("configs/pilot.yaml")
manifest_path = save_experiment_manifest(cfg)
print(f"Manifest saved to: {manifest_path}")
```

---

## 3. Acquiring & Preprocessing Samanantar and FLORES-200

1. **Training data (Samanantar)**: Parallel English–Indic pairs for `hi`, `ta`, and `bn` are streamed to `data/raw/samanantar/`. Specifically, the `100k` (`full`) and `20k` (`pilot`) subsets were sampled (`seed=42`) from the **first `150,000` streamed rows** per language (pinned locally by verified SHA-256 checksums in `artifacts/manifests/data_acquisition_summary.json`), **not** uniformly from all ~49.7M Samanantar rows.
2. **Validation & test data (FLORES-200)**: Downloaded from `data.flores_url` (`dev` and `devtest` splits mapped via `LANGUAGE_METADATA` codes `hin_Deva`, `tam_Taml`, `ben_Beng`).
3. **Preprocessing & filtering**:
   - All text is normalized to **Unicode NFC** (`data.normalization: NFC`) so Indic combining characters (matras, virama/halant, nukta) have a single canonical representation.
   - Sentence pairs are filtered by character length (`3`–`512`), word count (`1`–`100`), and source/target length ratio (`<= 3.0`), then deduplicated and decontaminated against FLORES-200 before deterministic sampling (`seed: 42`).
   - Processed splits are written to `data/processed/<experiment_name>/<lang>/`.

---

## 4. Training Shared BPE Tokenizers

For each `(language, vocab_size)` pair:
- A shared English + Indic BPE tokenizer is trained on the processed training split with `min_frequency: 2` and saved under `artifacts/tokenizers/<experiment_name>/<lang>/v<vocab_size>/`.
- **Canonical mode** (`dropout_p = 0.0`): Always applies deterministic BPE merges.
- **BPE-dropout mode** (`dropout_p = 0.1`): Randomly drops merges with probability `0.1` during encoding, producing varied subword segmentations of the same surface word.
- **Perturbed inference**: Uses `perturbation_seed: 42` so Condition **C** and Condition **D** experience the exact same deterministic subword perturbations at evaluation time.
- **Cryptographic Fingerprint Binding & Quarantine**: Every trained checkpoint is cryptographically bound to `SubwordTokenizer.fingerprint` (SHA-256 over `vocab.json`, `merges.txt`, and normalized `meta.json` settings). Resuming training or running evaluation enforces fingerprint verification. The legacy pre-M1.2 checkpoint `artifacts/checkpoints/pilot_qual_hi_v8000` is **quarantined** and incompatible with post-M1.2 UTF-8 byte-fallback tokenizers (`byte_fallback=True`, `prepend_scheme="never"`).

---

## 5. Running Pilot and Full Training

- Start with `configs/pilot.yaml` to verify data loading, tokenization, checkpointing, and evaluation end-to-end before launching `configs/full.yaml`.
- Each training run writes checkpoints (`best.pt`, `last.pt`) and training/validation loss logs into `artifacts/checkpoints/<run_id>/`.
- Training uses AdamW (`lr: 5e-4`, `betas: [0.9, 0.98]`, `weight_decay: 0.01`), linear warmup (`warmup_steps`), label smoothing (`0.1`), gradient clipping (`1.0`), and `fp16` mixed precision when CUDA is available.
- **Scheduler CLI (`scripts/run_scheduler.py`)**: Use the resource-aware scheduler to inspect status/ETAs (dry-run by default) or execute pending runs:
  ```powershell
  python scripts/run_scheduler.py --config configs/pilot.yaml --order train-first --languages hi ta bn --vocab-sizes 8000 16000 --execute
  ```
  Supported flags: `--config`, `--execute`, `--eval-only`, `--order {train-first,eval-first}`, `--allow-cpu` (for tiny CPU smoke runs when CUDA is unavailable), `--languages`, and `--vocab-sizes`.

---

## 6. Evaluating Conditions A–D

Each of the 24 evaluation runs:
1. Loads the trained checkpoint (`best.pt`) for its `train_run_id`.
2. Decodes FLORES-200 `devtest` using beam search (`beam_width: 4`, `length_penalty: 0.6`, `max_decode_len: 128`).
3. Saves per-sentence JSONL predictions to `artifacts/predictions/<eval_id>.jsonl`.
4. Computes **BLEU** and **chrF++** (via `sacrebleu`) and writes metrics JSON to `artifacts/metrics/<eval_id>.json`.

---

## 7. Inspecting Logs, Plots, and Summaries

Use `src/analysis/visualize.py` (configured with Matplotlib's headless `Agg` backend) to generate publication-ready figures and Markdown reports:

- `plot_loss_curves(train_logs_by_label, output_path)` — Overlays training and validation loss curves across runs.
- `plot_metric_comparison(results_df, metric_col, output_path)` — Grouped bar charts of `bleu` or `chrfpp` across Conditions **A–D**, faceted by `vocab_size` and grouped by `language`.
- `plot_fertility_comparison(fertility_df, output_path)` — Compares average tokens per word (**fertility**) under `canonical`, `bpe_dropout`, and `perturbed` tokenization.
- `plot_robustness_comparison(robustness_df, output_path)` — Two-panel view of **Robustness Loss** (`A - C` vs `B - D`) and **Robustness Gain** (`D - C`).
- `generate_translation_examples_table(predictions_by_cond, indices, output_path)` — Side-by-side Markdown table of English source, Indic reference, and outputs from Conditions A–D.
- `generate_experiment_summary(manifest, metrics_dir, output_path)` — Summarizes completed vs. pending runs directly from `artifacts/metrics/`.

---

## 8. Interpreting Statistical Results Without Fabricating Findings

Follow these scientific reporting rules when analyzing your outputs:

1. **Never fabricate or extrapolate missing runs**: If a run has not completed, `generate_experiment_summary` records `pending` and `—`. Never fill in placeholder numbers or cite pilot trends as full-run results.
2. **Distinguish clean quality from perturbation robustness**:
   - **Clean effect (`B - A`)**: Does BPE-dropout training help or hurt when inference is canonical?
   - **Robustness loss (`A - C` vs `B - D`)**: How much BLEU/chrF++ does each model lose when inference segmentation is perturbed? Smaller loss indicates higher robustness.
   - **Robustness gain (`D - C`)**: Under perturbed inference, how much does BPE-dropout training improve over canonical training?
3. **Check chrF++ alongside BLEU**: Morphologically rich Indic languages (especially Tamil and Bengali) are sensitive to subword and suffix variations; character n-gram **chrF++** often captures partial morphological adequacy better than word-level BLEU.
4. **Verify statistical significance**: Report paired bootstrap resampling confidence intervals or p-values before claiming that one condition outperforms another.

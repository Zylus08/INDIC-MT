"""Visualization and reporting utilities for INDIC-MT experiments.

Uses Matplotlib's non-interactive ``Agg`` backend so all plotting functions
work cleanly in headless and CI environments.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.analysis.stats import _extract_numeric_score

CONDITION_ORDER: list[str] = ["A", "B", "C", "D"]
CONDITION_PALETTE: dict[str, str] = {
    "A": "#4C72B0",
    "B": "#55A868",
    "C": "#C44E52",
    "D": "#8172B3",
}


def _ensure_parent_dir(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_and_close(fig: plt.Figure, output_path: str | Path, dpi: int = 150) -> Path:
    path = _ensure_parent_dir(output_path)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _resolve_column(df: pd.DataFrame, candidates: Sequence[str], label: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Missing required {label} column; expected one of {list(candidates)}, "
        f"got {list(df.columns)}"
    )


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""
    cleaned = unicodedata.normalize("NFC", str(text))
    return cleaned.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()


def _to_loss_dataframe(records: pd.DataFrame | Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return records.copy()
    return pd.DataFrame(list(records))


def plot_loss_curves(
    train_logs_by_label: Mapping[str, pd.DataFrame | Sequence[Mapping[str, Any]]],
    output_path: str | Path,
) -> Path:
    """Plot training and validation loss curves for one or more runs.

    Args:
        train_logs_by_label: Mapping from run label to a DataFrame or sequence
            of log dicts containing ``step`` (optional) and ``train_loss``
            (or ``loss``), plus optional ``val_loss``.
        output_path: Destination PNG file path.

    Returns:
        Path to the saved PNG figure.
    """
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))

    colors = sns.color_palette("tab10", n_colors=max(len(train_logs_by_label), 1))
    has_data = False

    for idx, (label, raw_log) in enumerate(train_logs_by_label.items()):
        df = _to_loss_dataframe(raw_log)
        if df.empty:
            continue

        step_col = "step" if "step" in df.columns else None
        steps = df[step_col] if step_col else pd.Series(range(1, len(df) + 1))

        train_col = next((c for c in ("train_loss", "loss") if c in df.columns), None)
        if train_col is not None:
            train_series = pd.to_numeric(df[train_col], errors="coerce")
            valid_mask = train_series.notna()
            if valid_mask.any():
                ax.plot(
                    steps[valid_mask],
                    train_series[valid_mask],
                    color=colors[idx],
                    linestyle="-",
                    linewidth=1.8,
                    label=f"{label} (train)",
                )
                has_data = True

        if "val_loss" in df.columns:
            val_series = pd.to_numeric(df["val_loss"], errors="coerce")
            val_mask = val_series.notna()
            if val_mask.any():
                ax.plot(
                    steps[val_mask],
                    val_series[val_mask],
                    color=colors[idx],
                    linestyle="--",
                    marker="o",
                    markersize=4,
                    linewidth=1.8,
                    label=f"{label} (val)",
                )
                has_data = True

    ax.set_title("Training and Validation Loss Curves")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    if has_data:
        ax.legend(frameon=True, fontsize=8, ncol=2)
    else:
        ax.text(
            0.5,
            0.5,
            "No loss records available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    return _save_and_close(fig, output_path)


def plot_metric_comparison(
    results_df: pd.DataFrame,
    metric_col: str,
    output_path: str | Path,
) -> Path:
    """Plot grouped bar charts of an evaluation metric across conditions A-D.

    Args:
        results_df: DataFrame with columns ``language``, ``condition``,
            ``metric_col``, and optionally ``vocab_size``.
        metric_col: Name of the metric column to plot (e.g., ``bleu``, ``chrfpp``).
        output_path: Destination PNG file path.

    Returns:
        Path to the saved PNG figure.
    """
    if results_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"No data for {metric_col}", ha="center", va="center")
        ax.set_axis_off()
        return _save_and_close(fig, output_path)

    df = results_df.copy()
    lang_col = _resolve_column(df, ("language", "lang"), "language")
    cond_col = _resolve_column(df, ("condition", "cond"), "condition")
    if metric_col not in df.columns:
        raise ValueError(f"Metric column '{metric_col}' not found in DataFrame.")

    df[cond_col] = pd.Categorical(df[cond_col], categories=CONDITION_ORDER, ordered=True)
    vocab_col = "vocab_size" if "vocab_size" in df.columns else None
    vocab_values = sorted(df[vocab_col].dropna().unique()) if vocab_col else [None]

    sns.set_theme(style="whitegrid")
    n_panels = max(len(vocab_values), 1)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.8), squeeze=False, sharey=True)

    for idx, vocab in enumerate(vocab_values):
        ax = axes[0, idx]
        sub_df = df[df[vocab_col] == vocab] if vocab is not None else df
        sns.barplot(
            data=sub_df,
            x=lang_col,
            y=metric_col,
            hue=cond_col,
            hue_order=CONDITION_ORDER,
            palette=CONDITION_PALETTE,
            ax=ax,
        )
        title = f"Vocab {vocab}" if vocab is not None else "All Vocab Sizes"
        ax.set_title(title)
        ax.set_xlabel("Language")
        ax.set_ylabel(metric_col.upper() if idx == 0 else "")
        if idx < n_panels - 1 and ax.get_legend() is not None:
            ax.get_legend().remove()
        elif ax.get_legend() is not None:
            ax.legend(title="Condition", frameon=True)

    fig.suptitle(f"{metric_col.upper()} Comparison Across Conditions A-D", y=1.02)
    return _save_and_close(fig, output_path)


def plot_fertility_comparison(
    fertility_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot token fertility comparison across canonical, BPE-dropout, and perturbed modes.

    Supports both tidy/long DataFrames (with ``mode`` and ``fertility`` columns)
    and wide DataFrames (with ``canonical``, ``bpe_dropout``, ``perturbed`` columns).

    Args:
        fertility_df: Input DataFrame with fertility statistics.
        output_path: Destination PNG file path.

    Returns:
        Path to the saved PNG figure.
    """
    if fertility_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No fertility data available", ha="center", va="center")
        ax.set_axis_off()
        return _save_and_close(fig, output_path)

    df = fertility_df.copy()
    lang_col = _resolve_column(df, ("language", "lang"), "language")
    wide_modes = [c for c in ("canonical", "bpe_dropout", "perturbed") if c in df.columns]

    if wide_modes and "fertility" not in df.columns:
        id_vars = [c for c in df.columns if c not in wide_modes]
        df = df.melt(id_vars=id_vars, value_vars=wide_modes, var_name="mode", value_name="fertility")
        mode_col = "mode"
        fert_col = "fertility"
    else:
        mode_col = _resolve_column(df, ("mode", "tokenization_mode", "infer_mode"), "mode")
        fert_col = _resolve_column(df, ("fertility", "mean_fertility", "tokens_per_word"), "fertility")

    vocab_col = "vocab_size" if "vocab_size" in df.columns else None
    vocab_values = sorted(df[vocab_col].dropna().unique()) if vocab_col else [None]

    sns.set_theme(style="whitegrid")
    n_panels = max(len(vocab_values), 1)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.8), squeeze=False, sharey=True)

    for idx, vocab in enumerate(vocab_values):
        ax = axes[0, idx]
        sub_df = df[df[vocab_col] == vocab] if vocab is not None else df
        sns.barplot(
            data=sub_df,
            x=lang_col,
            y=fert_col,
            hue=mode_col,
            ax=ax,
        )
        title = f"Vocab {vocab}" if vocab is not None else "Token Fertility"
        ax.set_title(title)
        ax.set_xlabel("Language")
        ax.set_ylabel("Tokens / Word (Fertility)" if idx == 0 else "")
        if idx < n_panels - 1 and ax.get_legend() is not None:
            ax.get_legend().remove()
        elif ax.get_legend() is not None:
            ax.legend(title="Mode", frameon=True)

    fig.suptitle("Token Fertility: Canonical vs BPE-Dropout vs Perturbed", y=1.02)
    return _save_and_close(fig, output_path)


def plot_robustness_comparison(
    robustness_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot robustness loss (A-C vs B-D) and robustness gain ((A-C) - (B-D)).

    Args:
        robustness_df: DataFrame containing ``language``, optional ``vocab_size``,
            and robustness loss columns:
            - Loss under perturbation: ``loss_ac`` (or ``ac_loss``, ``A_minus_C``)
              and ``loss_bd`` (or ``bd_loss``, ``B_minus_D``).
            - Robustness gain is computed as ``(A - C) - (B - D)``
              (i.e., ``loss_ac - loss_bd``), matching ``src.analysis.stats``.
        output_path: Destination PNG file path.

    Returns:
        Path to the saved PNG figure.
    """
    if robustness_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No robustness data available", ha="center", va="center")
        ax.set_axis_off()
        return _save_and_close(fig, output_path)

    df = robustness_df.copy()
    lang_col = _resolve_column(df, ("language", "lang"), "language")
    loss_ac_col = _resolve_column(df, ("loss_ac", "ac_loss", "A_minus_C"), "A-C robustness loss")
    loss_bd_col = _resolve_column(df, ("loss_bd", "bd_loss", "B_minus_D"), "B-D robustness loss")
    gain_col = "_robustness_gain"
    df[gain_col] = df[loss_ac_col].astype(float) - df[loss_bd_col].astype(float)

    if "vocab_size" in df.columns:
        df["group"] = df[lang_col].astype(str) + " (v" + df["vocab_size"].astype(str) + ")"
    else:
        df["group"] = df[lang_col].astype(str)

    loss_melted = df.melt(
        id_vars=["group"],
        value_vars=[loss_ac_col, loss_bd_col],
        var_name="comparison",
        value_name="loss",
    )
    loss_melted["comparison"] = loss_melted["comparison"].replace(
        {loss_ac_col: "A - C (Canonical)", loss_bd_col: "B - D (BPE-Dropout)"}
    )

    sns.set_theme(style="whitegrid")
    fig, (ax_loss, ax_gain) = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.barplot(
        data=loss_melted,
        x="group",
        y="loss",
        hue="comparison",
        palette={"A - C (Canonical)": "#C44E52", "B - D (BPE-Dropout)": "#55A868"},
        ax=ax_loss,
    )
    ax_loss.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax_loss.set_title("Robustness Loss Under Perturbation (Lower is Better)")
    ax_loss.set_xlabel("Language / Vocab")
    ax_loss.set_ylabel("Score Drop")
    ax_loss.tick_params(axis="x", rotation=20)
    ax_loss.legend(title="Comparison", frameon=True)

    sns.barplot(
        data=df,
        x="group",
        y=gain_col,
        color="#8172B3",
        ax=ax_gain,
    )
    ax_gain.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax_gain.set_title("Robustness Gain ((A - C) - (B - D), Higher is Better)")
    ax_gain.set_xlabel("Language / Vocab")
    ax_gain.set_ylabel("Score Gain")
    ax_gain.tick_params(axis="x", rotation=20)

    fig.suptitle("Segmentation Perturbation Robustness Analysis", y=1.02)
    return _save_and_close(fig, output_path)


def generate_translation_examples_table(
    predictions_by_cond: Mapping[str, Sequence[Mapping[str, Any]]],
    indices: Sequence[int] | None,
    output_path: str | Path,
) -> Path:
    """Generate a Markdown table of source, reference, and A-D translation outputs.

    Args:
        predictions_by_cond: Mapping from condition code (``A``, ``B``, ``C``, ``D``)
            to sequences of prediction dicts (containing ``source``/``src``,
            ``reference``/``ref``, and ``prediction``/``hyp``/``pred``).
        indices: Sample indices to include. If ``None``, defaults to the first 5.
        output_path: Destination Markdown file path.

    Returns:
        Path to the written Markdown file.
    """
    available_lists = [list(v) for v in predictions_by_cond.values() if v]
    max_len = min((len(lst) for lst in available_lists), default=0)

    if indices is None:
        selected_indices = list(range(min(5, max_len)))
    else:
        selected_indices = [i for i in indices if 0 <= i < max_len]

    lines = [
        "# Translation Examples (Conditions A–D)",
        "",
        "| Index | Source (EN) | Reference | Cond A | Cond B | Cond C | Cond D |",
        "| ---: | --- | --- | --- | --- | --- | --- |",
    ]

    def _pick_field(record: Mapping[str, Any], keys: Sequence[str]) -> str:
        for k in keys:
            if k in record and record[k] is not None:
                return _normalize_text(record[k])
        return "—"

    first_cond = next((c for c in CONDITION_ORDER if predictions_by_cond.get(c)), None)

    for idx in selected_indices:
        base_rec = predictions_by_cond[first_cond][idx] if first_cond else {}
        src = _pick_field(base_rec, ("source", "src", "en"))
        ref = _pick_field(base_rec, ("reference", "ref", "target"))

        cond_outputs: list[str] = []
        for cond in CONDITION_ORDER:
            records = predictions_by_cond.get(cond)
            if records and idx < len(records):
                cond_outputs.append(
                    _pick_field(records[idx], ("prediction", "hyp", "pred", "translation"))
                )
            else:
                cond_outputs.append("—")

        row = (
            f"| {idx} | {src} | {ref} | "
            f"{cond_outputs[0]} | {cond_outputs[1]} | {cond_outputs[2]} | {cond_outputs[3]} |"
        )
        lines.append(row)

    if not selected_indices:
        lines.append("| — | No examples available | — | — | — | — | — |")

    path = _ensure_parent_dir(output_path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _load_manifest(manifest: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(manifest, (str, Path)):
        with open(manifest, "r", encoding="utf-8") as f:
            return json.load(f)
    return manifest


def _find_metrics_file(eval_spec: Mapping[str, Any], metrics_dir: Path) -> Path | None:
    eval_id = eval_spec.get("eval_id", "")
    candidates = [metrics_dir / f"{eval_id}.json"]
    if "metrics_path" in eval_spec:
        candidates.append(Path(eval_spec["metrics_path"]))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def generate_experiment_summary(
    manifest: Mapping[str, Any] | str | Path,
    metrics_dir: str | Path,
    output_path: str | Path,
) -> Path:
    """Generate a concise Markdown summary of completed vs pending runs.

    Reads only existing metric files from ``metrics_dir`` (or the manifest's
    ``metrics_path``) and never fabricates missing scores.

    Args:
        manifest: Experiment manifest dict or path to manifest JSON.
        metrics_dir: Directory containing evaluation metric JSON files.
        output_path: Destination Markdown file path.

    Returns:
        Path to the written Markdown file.
    """
    manifest_data = _load_manifest(manifest)
    metrics_root = Path(metrics_dir)
    exp_name = manifest_data.get("experiment_name", "experiment")

    train_runs = manifest_data.get("training_runs", [])
    eval_runs = manifest_data.get("evaluation_runs", [])

    train_completed = 0
    for tr in train_runs:
        ckpt_dir = Path(tr.get("checkpoint_dir", ""))
        if (ckpt_dir / "best.pt").is_file() or (ckpt_dir / "last.pt").is_file():
            train_completed += 1

    eval_rows: list[str] = []
    eval_completed = 0

    for ev in eval_runs:
        eval_id = ev.get("eval_id", "unknown")
        lang = ev.get("language", "—")
        vocab = ev.get("vocab_size", "—")
        cond = ev.get("condition", "—")
        metrics_file = _find_metrics_file(ev, metrics_root)

        if metrics_file is not None:
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            bleu_val = _extract_numeric_score(data.get("bleu", data.get("sacrebleu")))
            chrf_val = _extract_numeric_score(
                data.get("chrfpp", data.get("chrf++", data.get("chrf")))
            )
            bleu_str = f"{bleu_val:.2f}" if bleu_val is not None else "—"
            chrf_str = f"{chrf_val:.2f}" if chrf_val is not None else "—"
            status = "completed"
            eval_completed += 1
        else:
            bleu_str = "—"
            chrf_str = "—"
            status = "pending"

        eval_rows.append(
            f"| {eval_id} | {lang} | {vocab} | {cond} | {status} | {bleu_str} | {chrf_str} |"
        )

    lines = [
        f"# Experiment Summary: {exp_name}",
        "",
        f"- **Training runs**: {train_completed} / {len(train_runs)} completed",
        f"- **Evaluation runs**: {eval_completed} / {len(eval_runs)} completed",
        "",
        "## Evaluation Matrix (Conditions A–D)",
        "",
        "| Eval ID | Lang | Vocab | Cond | Status | BLEU | chrF++ |",
        "| --- | --- | ---: | :---: | --- | ---: | ---: |",
    ]
    if eval_rows:
        lines.extend(eval_rows)
    else:
        lines.append("| — | — | — | — | pending | — | — |")

    path = _ensure_parent_dir(output_path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

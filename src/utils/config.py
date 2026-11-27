"""Shared configuration schemas and YAML loaders for INDIC-MT experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import yaml

LanguageCode = Literal["hi", "ta", "bn"]
TrainMode = Literal["canonical", "bpe_dropout"]
InferMode = Literal["canonical", "perturbed"]
ConditionCode = Literal["A", "B", "C", "D"]

LANGUAGE_METADATA: dict[str, dict[str, str]] = {
    "hi": {
        "name": "Hindi",
        "samanantar_config": "hi",
        "flores_code": "hin_Deva",
    },
    "ta": {
        "name": "Tamil",
        "samanantar_config": "ta",
        "flores_code": "tam_Taml",
    },
    "bn": {
        "name": "Bengali",
        "samanantar_config": "bn",
        "flores_code": "ben_Beng",
    },
}

CONDITION_MATRIX: dict[ConditionCode, tuple[TrainMode, InferMode]] = {
    "A": ("canonical", "canonical"),
    "B": ("bpe_dropout", "canonical"),
    "C": ("canonical", "perturbed"),
    "D": ("bpe_dropout", "perturbed"),
}


@dataclass
class DataConfig:
    languages: list[str] = field(default_factory=lambda: ["hi", "ta", "bn"])
    sample_size: int = 100_000
    seed: int = 42
    normalization: str = "NFC"
    min_chars: int = 3
    max_chars: int = 512
    min_words: int = 1
    max_words: int = 100
    max_length_ratio: float = 3.0
    deduplicate: bool = True
    sample_after_filter: bool = True
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    samanantar_revision: str = "main"
    flores_url: str = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"


@dataclass
class TokenizerConfig:
    vocab_sizes: list[int] = field(default_factory=lambda: [8000, 16000])
    dropout_p: float = 0.1
    perturbation_seed: int = 42
    min_frequency: int = 2
    special_tokens: list[str] = field(
        default_factory=lambda: ["<pad>", "<bos>", "<eos>", "<unk>"]
    )
    shared_vocab: bool = True
    output_dir: str = "artifacts/tokenizers"


@dataclass
class ModelConfig:
    d_model: int = 256
    nhead: int = 4
    num_encoder_layers: int = 3
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.1
    max_seq_len: int = 128
    tie_embeddings: bool = True
    tie_output_projection: bool = True


@dataclass
class TrainingConfig:
    seed: int = 42
    max_steps: int = 20_000
    batch_tokens: int = 4096
    max_batch_sentences: int = 64
    lr: float = 5e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    mixed_precision: str = "fp16"
    eval_every_steps: int = 500
    save_every_steps: int = 1000
    log_every_steps: int = 50
    num_workers: int = 2
    checkpoint_dir: str = "artifacts/checkpoints"


@dataclass
class EvaluationConfig:
    beam_width: int = 4
    length_penalty: float = 0.6
    max_decode_len: int = 128
    batch_size: int = 32
    predictions_dir: str = "artifacts/predictions"
    metrics_dir: str = "artifacts/metrics"


@dataclass
class ExperimentConfig:
    name: str = "full"
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    manifests_dir: str = "artifacts/manifests"
    figures_dir: str = "artifacts/figures"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type, values: dict[str, Any] | None) -> Any:
    if not values:
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in values.items() if k in valid_keys}
    if "betas" in filtered and isinstance(filtered["betas"], list):
        filtered["betas"] = tuple(filtered["betas"])
    return cls(**filtered)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return ExperimentConfig(
        name=raw.get("name", Path(path).stem),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        tokenizer=_merge_dataclass(TokenizerConfig, raw.get("tokenizer")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
        manifests_dir=raw.get("manifests_dir", "artifacts/manifests"),
        figures_dir=raw.get("figures_dir", "artifacts/figures"),
    )


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Save an ExperimentConfig to a YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = cfg.to_dict()
    if "training" in data and "betas" in data["training"]:
        data["training"]["betas"] = list(data["training"]["betas"])
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

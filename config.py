# config.py
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import torch


@dataclass
class PathConfig:
    train_json: str = "./data/train.json"
    valid_json: str = "./data/valid.json"
    test_json: str = "./data/test.json"
    labels_json: str = "./artifacts/labels.json"
    output_dir: str = "./outputs/qwen3_intent_lora"
    best_dir: str = "./outputs/qwen3_intent_lora/best"


@dataclass
class DataConfig:
    num_labels: int = 77
    max_length: int = 128
    strict_check: bool = True
    expected_train_size: int = 8622
    expected_valid_size: int = 1540
    expected_test_size: int = 3080


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen3-0.6B"
    trust_remote_code: bool = True
    use_fp16: bool = True
    use_bf16: bool = False

    @property
    def torch_dtype(self):
        if self.use_bf16:
            return torch.bfloat16
        if self.use_fp16:
            return torch.float16
        return torch.float32


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "SEQ_CLS"
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class TrainConfig:
    seed: int = 42
    num_train_epochs: int = 5
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"

    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0

    logging_steps: int = 20
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "macro_f1"
    greater_is_better: bool = True

    gradient_checkpointing: bool = True
    report_to: str = "none"  # 保持为 "none"，SwanLab 通过自定义 callback 接入
    dataloader_num_workers: int = 2


@dataclass
class SwanLabConfig:
    enable: bool = True
    project: str = "qwen3-intent-cls"
    experiment_name: str = "qwen3-0.6b-lora-seqcls"
    workspace: Optional[str] = None


@dataclass
class AppConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    swanlab: SwanLabConfig = field(default_factory=SwanLabConfig)


def ensure_dirs(cfg: AppConfig) -> None:
    Path(cfg.paths.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.paths.best_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.paths.labels_json).parent.mkdir(parents=True, exist_ok=True)


def build_label_maps(num_labels: int) -> Dict[str, Dict]:
    """
    仅在你没有真实 intent 名称时使用。
    生成默认映射: intent_0 ... intent_76
    """
    id2label = {i: f"intent_{i}" for i in range(num_labels)}
    label2id = {v: k for k, v in id2label.items()}
    return {"label2id": label2id, "id2label": id2label}

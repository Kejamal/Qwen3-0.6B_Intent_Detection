import json
import inspect
import math
import os
import random
from typing import Dict, Optional

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainerCallback,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from config import AppConfig, ensure_dirs
from dataset import build_dataset, save_label_maps, tokenize_function


class SafeSwanLabCallback(TrainerCallback):
    """Guard SwanLab errors so training does not crash due to logging failures.

    Keep trying after transient failures so we do not lose all later metrics.
    """

    def __init__(self, inner_callback: TrainerCallback):
        self.inner_callback = inner_callback
        self.failure_count = 0
        self.max_failures = 50
        self.disabled = False

    @staticmethod
    def _sanitize_payload(payload):
        if payload is None:
            return None
        cleaned = {}
        for key, value in payload.items():
            if isinstance(value, (np.floating, float)):
                value = float(value)
                if math.isnan(value) or math.isinf(value):
                    continue
                cleaned[key] = value
                continue
            if isinstance(value, (np.integer, int)):
                cleaned[key] = int(value)
                continue
            if isinstance(value, (bool, str)):
                cleaned[key] = value
        return cleaned

    def _call(self, method_name: str, *args, **kwargs):
        if self.disabled:
            return None
        callback_method = getattr(self.inner_callback, method_name, None)
        if callback_method is None:
            return None
        try:
            if method_name == "on_log" and "logs" in kwargs:
                kwargs["logs"] = self._sanitize_payload(kwargs.get("logs"))
            if method_name == "on_evaluate" and "metrics" in kwargs:
                kwargs["metrics"] = self._sanitize_payload(kwargs.get("metrics"))
            result = callback_method(*args, **kwargs)
            self.failure_count = 0
            return result
        except Exception as e:
            self.failure_count += 1
            print(
                f"[WARN] SwanLab callback failed on {method_name} "
                f"(attempt {self.failure_count}/{self.max_failures}). "
                f"Training continues. Error: {e}"
            )
            if self.failure_count >= self.max_failures:
                self.disabled = True
                print(
                    "[WARN] SwanLab callback exceeded maximum failures and is now disabled."
                )
            return None

    def on_train_begin(self, args, state, control, **kwargs):
        return self._call("on_train_begin", args, state, control, **kwargs)

    def on_log(self, args, state, control, logs=None, **kwargs):
        return self._call("on_log", args, state, control, logs=logs, **kwargs)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        return self._call("on_evaluate", args, state, control, metrics=metrics, **kwargs)

    def on_save(self, args, state, control, **kwargs):
        return self._call("on_save", args, state, control, **kwargs)

    def on_train_end(self, args, state, control, **kwargs):
        return self._call("on_train_end", args, state, control, **kwargs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_path(cfg: AppConfig) -> str:
    local_model_path = "./Qwen/Qwen3-0.6B"
    if os.path.isdir(local_model_path):
        return local_model_path
    return cfg.model.model_name


def build_tokenizer(model_path: str, cfg: AppConfig):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=cfg.model.trust_remote_code,
        local_files_only=os.path.isdir(model_path),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_model(model_path: str, cfg: AppConfig, id2label: Dict[int, str], num_labels: int):
    label2id = {v: k for k, v in id2label.items()}
    hf_id2label = {int(k): v for k, v in id2label.items()}

    # When AMP is enabled in Trainer, keep model weights in fp32 at load time.
    # Trainer/autocast will handle mixed precision during forward/backward.
    use_amp = torch.cuda.is_available() and (cfg.model.use_fp16 or cfg.model.use_bf16)
    load_dtype = torch.float32 if use_amp else cfg.model.torch_dtype

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels,
        id2label=hf_id2label,
        label2id=label2id,
        torch_dtype=load_dtype,
        trust_remote_code=cfg.model.trust_remote_code,
        local_files_only=os.path.isdir(model_path),
    )
    return model


def build_lora_model(model, cfg: AppConfig):
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        target_modules=list(cfg.lora.target_modules),
        bias=cfg.lora.bias,
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def build_training_arguments(cfg: AppConfig):
    training_args_kwargs = {
        "output_dir": cfg.paths.output_dir,
        "seed": cfg.train.seed,
        "num_train_epochs": cfg.train.num_train_epochs,
        "learning_rate": cfg.train.learning_rate,
        "weight_decay": cfg.train.weight_decay,
        "warmup_ratio": cfg.train.warmup_ratio,
        "lr_scheduler_type": cfg.train.lr_scheduler_type,
        "per_device_train_batch_size": cfg.train.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.train.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.train.gradient_accumulation_steps,
        "max_grad_norm": cfg.train.max_grad_norm,
        "logging_steps": cfg.train.logging_steps,
        "eval_strategy": cfg.train.eval_strategy,
        "save_strategy": cfg.train.save_strategy,
        "save_total_limit": cfg.train.save_total_limit,
        "load_best_model_at_end": cfg.train.load_best_model_at_end,
        "metric_for_best_model": cfg.train.metric_for_best_model,
        "greater_is_better": cfg.train.greater_is_better,
        "dataloader_num_workers": cfg.train.dataloader_num_workers,
        "report_to": cfg.train.report_to,
        "fp16": cfg.model.use_fp16 and torch.cuda.is_available(),
        "bf16": cfg.model.use_bf16 and torch.cuda.is_available(),
        "remove_unused_columns": False,
    }

    # Keep compatibility across transformers versions and avoid accidental CPU-only mode.
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if torch.cuda.is_available():
        if "use_cpu" in ta_params:
            training_args_kwargs["use_cpu"] = False
        if "no_cuda" in ta_params:
            training_args_kwargs["no_cuda"] = False

    return TrainingArguments(**training_args_kwargs)


def build_swanlab_callback(cfg: AppConfig, num_labels: int) -> Optional[TrainerCallback]:
    if not cfg.swanlab.enable:
        return None

    try:
        from swanlab.integration.huggingface import SwanLabCallback
    except ImportError as e:
        raise ImportError(
            "SwanLab is enabled but not available. Install it with `pip install swanlab`."
        ) from e

    run_config = {
        "model_name": cfg.model.model_name,
        "num_labels": num_labels,
        "max_length": cfg.data.max_length,
        "epochs": cfg.train.num_train_epochs,
        "learning_rate": cfg.train.learning_rate,
        "train_batch_size": cfg.train.per_device_train_batch_size,
        "eval_batch_size": cfg.train.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.train.gradient_accumulation_steps,
        "lora_r": cfg.lora.r,
        "lora_alpha": cfg.lora.lora_alpha,
        "lora_dropout": cfg.lora.lora_dropout,
    }

    callback_kwargs = {
        "project": cfg.swanlab.project,
        "experiment_name": cfg.swanlab.experiment_name,
        "config": run_config,
    }
    if cfg.swanlab.workspace:
        callback_kwargs["workspace"] = cfg.swanlab.workspace

    swanlab_callback = SwanLabCallback(**callback_kwargs)
    return SafeSwanLabCallback(swanlab_callback)


def main():
    cfg = AppConfig()
    ensure_dirs(cfg)
    set_seed(cfg.train.seed)

    artifacts = build_dataset(
        train_path=cfg.paths.train_json,
        valid_path=cfg.paths.valid_json,
        test_path=cfg.paths.test_json,
        strict=cfg.data.strict_check,
        expected_split_sizes={
            "train": cfg.data.expected_train_size,
            "valid": cfg.data.expected_valid_size,
            "test": cfg.data.expected_test_size,
        },
        expected_num_labels=cfg.data.num_labels,
    )
    save_label_maps(artifacts.label2id, artifacts.id2label, cfg.paths.labels_json)
    resolved_num_labels = len(artifacts.id2label)

    model_path = resolve_model_path(cfg)
    print(f"Loading model from: {model_path}")

    tokenizer = build_tokenizer(model_path, cfg)
    model = build_model(model_path, cfg, artifacts.id2label, num_labels=resolved_num_labels)
    model.config.pad_token_id = tokenizer.pad_token_id

    if cfg.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model = build_lora_model(model, cfg)

    tokenized_train = artifacts.dataset_dict["train"].map(
        lambda x: tokenize_function(x, tokenizer, max_length=cfg.data.max_length),
        batched=True,
        remove_columns=artifacts.dataset_dict["train"].column_names,
    )
    tokenized_valid = artifacts.dataset_dict["valid"].map(
        lambda x: tokenize_function(x, tokenizer, max_length=cfg.data.max_length),
        batched=True,
        remove_columns=artifacts.dataset_dict["valid"].column_names,
    )
    tokenized_test = artifacts.dataset_dict["test"].map(
        lambda x: tokenize_function(x, tokenizer, max_length=cfg.data.max_length),
        batched=True,
        remove_columns=artifacts.dataset_dict["test"].column_names,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = build_training_arguments(cfg)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_train,
        "eval_dataset": tokenized_valid,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }

    swanlab_callback = build_swanlab_callback(cfg, resolved_num_labels)
    if swanlab_callback is not None:
        trainer_kwargs["callbacks"] = [swanlab_callback]

    trainer_init_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_init_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_init_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
    print(f"torch.cuda.device_count: {torch.cuda.device_count()}")
    print(f"trainer device: {trainer.args.device}, n_gpu: {trainer.args.n_gpu}")
    print(f"model first param device: {next(trainer.model.parameters()).device}")

    if torch.cuda.is_available() and str(trainer.args.device).startswith("cpu"):
        raise RuntimeError(
            "CUDA is available but Trainer is running on CPU. Check env vars: "
            "ACCELERATE_USE_CPU and CUDA_VISIBLE_DEVICES."
        )

    trainer.train()

    val_metrics = trainer.evaluate(eval_dataset=tokenized_valid)
    test_metrics = trainer.evaluate(eval_dataset=tokenized_test)
    print("Validation metrics:", val_metrics)
    print("Test metrics:", test_metrics)

    trainer.save_model(cfg.paths.best_dir)
    tokenizer.save_pretrained(cfg.paths.best_dir)

    metrics_out = {
        "validation": val_metrics,
        "test": test_metrics,
        "model_path": model_path,
    }
    with open(os.path.join(cfg.paths.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)

    print(f"Training complete. Best checkpoint saved to: {cfg.paths.best_dir}")


if __name__ == "__main__":
    main()
